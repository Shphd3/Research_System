"""Only the visible source passages determine the label-free masks."""
from local_native import *
from tokenizers import Tokenizer
from scipy.special import expit
def data_for(e):
    tok=Tokenizer.from_file(str(Path(CONFIG['tokenizer'])/'tokenizer.json'))
    d=read_raw()
    for r in e:
        prompt=r['prompt'];before=prompt.split('\n\nQuestion: ')[0]
        parts=before.split('\n');assert len(parts)==3
        t=tok.encode(prompt,add_special_tokens=False)
        assert t.ids==r['ids']
        groups=[];truepos=[]
        for n in (1,2):
            begin=sum(len(s)+1 for s in parts[:n])
            end=begin+len(parts[n])
            keep=[i for i,(a,b) in enumerate(t.offsets) if b>begin and a<end and any(v.isalnum() for v in prompt[max(a,begin):min(b,end)])]
            assert keep;groups.append(keep)
        r['groups']=groups
        # Targets are attached after mask candidates have been computed. Use known character spans only for the oracle.
        orig=d[r['line']-1];a,b=orig['target'],orig['competitor']
        first=orig['evidence'][0]<orig['distractor'][0]
        for i,v in enumerate((a,b)):
            n=(i+1 if first else 2-i)
            begin=sum(len(s)+1 for s in parts[:n])
            lo,hi=v['span']
            value=([b,a] if r['changed'] else [a,b])[i]['answer']
            assert parts[n][lo:lo+len(value)]==value
            address=next(j for j,(st,en) in enumerate(t.offsets) if st<=lo+begin<en)
            truepos.append(address)
        if not r['changed']:assert truepos==[orig['evidence'][0],orig['distractor'][0]]
        r['gold']=truepos
        r['target_id'],r['distractor_id']=(orig['distractor_id'],orig['target_id']) if r['changed'] else (orig['target_id'],orig['distractor_id'])
def read_raw():return [json.loads(s) for s in (OLD/'panel/panel.jsonl').read_text().splitlines()]
class Mask:
    def __init__(self,rows,mode):self.rows=rows;self.mode=mode
    def apply(self,q,k,v,native,scale):
        n,h,w,_=q.shape
        a=torch.arange(n,device='cuda')
        t=torch.tensor([z['query'] for z in self.rows],device='cuda')
        k=k.repeat_interleave(h//k.size(1),1)
        v=v.repeat_interleave(h//v.size(1),1)
        raw=(q[a,:,t].float()[:,:,None]*k.float()).sum(-1)*scale
        send=torch.ones((n,1,w),device='cuda',dtype=torch.bool)
        gold=torch.as_tensor([x['gold'] for x in self.rows],device='cuda')
        chosen=None
        if self.mode=='gold':
            chosen=gold[:,None,:].expand(-1,h,-1)
        elif self.mode in ('each','pooled'):
            valid=torch.zeros((n,2,w),device='cuda',dtype=torch.bool)
            for j,x in enumerate(self.rows):
                for ll,ids in enumerate(x['groups']):valid[j,ll,ids]=True
            rank=raw if self.mode=='each' else raw.mean(1,keepdim=True)
            chosen=rank[:,:,None].masked_fill(~valid[:,None],-torch.inf).argmax(-1).expand(-1,h,-1)
        elif self.mode.startswith('random'):
            ids=[]
            for x in self.rows:
                rnd=np.random.default_rng(72400+x['line']+int(self.mode[-1])*2000)
                ids.append([rnd.choice(z) for z in x['groups']])
            chosen=torch.as_tensor(ids,device='cuda')[:,None,:].expand(-1,h,-1)
        if chosen is None:
            valid=torch.arange(w,device='cuda')[None,:]<=t[:,None]
            send=valid[:,None,:]
            if self.mode in ('up','down'):
                v0=.05 if self.mode=='up' else -.05
                raw[a,:,gold[:,0]]+=v0/2;raw[a,:,gold[:,1]]-=v0/2
            self.hits=torch.zeros(n,2,device='cuda')
        else:
            send=torch.zeros_like(raw,dtype=torch.bool).scatter_(2,chosen,True)
            self.hits=(chosen.sort(2).values==gold.sort(1).values[:,None,:]).all(2).float().mean(1)
        out=raw.masked_fill(~send,-torch.inf).softmax(-1)
        r=native.transpose(1,2).clone()
        r[a,t]=(out[:,:,None]@v.float()).squeeze(-2).to(r.dtype)
        return r.transpose(1,2).contiguous()
@torch.no_grad()
def run(name,d):
    seed()
    bank,idx,test=flowset(name,False)
    active=[dict(test['qa',bank[i]['line'],z]) for i in idx['test'] for z in (False,True)]
    data_for(active)
    model=FrozenLM(CONFIG,CONFIG['checkpoints'][name])
    for k in CONFIG['checkpoints'][name]['layers']:
        dest=WORK/d/name/f'L{k}';dest.mkdir(parents=True)
        e=Native(name,k,active,model)
        values=[];t0=time.time()
        for jj in parts(np.arange(len(active)),12 if name=='qwen8' else 32):
            rows=[active[i] for i in jj]
            outputs=[dict(model=name,layer=k,line=r['line'],fact=r['fact'],order=r['order'],group=r['group'],relation=r['stratum'],literal=r['literal'],both_literal=r['both_literal'],swap=r['changed']) for r in rows]
            for mode in ('native','gold','each','pooled','random0','random1','random2','up','down'):
                m=Mask(rows,mode)
                with e.ref.attention(k,m):
                    loss,gap,acc=e.forward(jj,e.empty())
                data=torch.stack((loss[0],gap[0],acc[0].float()),1).cpu().numpy()
                hit=m.hits.float().cpu().numpy()
                for i,(l,g,c) in enumerate(data):
                    outputs[i].update({mode+'_nll':l,mode+'_gap':g,mode+'_top':c,mode+'_pair_nll':l-np.logaddexp(0.,-float(g)),mode+'_both':float(hit[i]) if hit.ndim==1 else ''})
            values.extend(outputs)
        fcsv(dest/'mask.csv',values)
        dump(dest/'complete.json',dict(rows=len(values),device=torch.cuda.get_device_name(),time=time.time()-t0,code=sha(Path(__file__))))
        note(name,k,'done',len(values),time.time()-t0)
        del e;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
