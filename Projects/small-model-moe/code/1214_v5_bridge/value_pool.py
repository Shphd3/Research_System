"""E05 same frozen E01 prompts, last query, unchanged key scores."""
import csv
from visible_masks import *
from local_stats import resample,ci,vec
def geo(x,k,v):
    a,b=x['groups'];ids=np.array(a+b);word=np.asarray(x['ids'])[ids]
    i,j=np.triu_indices(len(ids),1)
    valid=word[i]!=word[j];i,j=i[valid],j[valid]
    dist=ids[j]-ids[i];within=(i<len(a))==(j<len(a))
    pos=np.bincount(dist[within],minlength=max(dist)+1)
    neg=np.bincount(dist[~within],minlength=max(dist)+1)
    count=np.minimum(pos,neg)
    assert count.sum()>0
    den=np.column_stack((np.ones(len(i)),np.ones(len(i))))
    wt=np.stack([flag*count[dist]/np.maximum(1,num[dist])/count.sum() for flag,num in [(within,pos),(~within,neg)]],1)
    assert np.allclose(wt.sum(0),1)
    result=dict(weights=int(count.sum()),distances=int((count>0).sum()))
    for key,t in zip('KV',[k,v]):
        z=t[:,ids]
        for c in ('raw','center'):
            h=z if c=='raw' else z-z.mean(1,keepdims=True)
            u=h/np.maximum(np.linalg.norm(h,axis=-1,keepdims=True),1e-10)
            scores=(u@u.swapaxes(-1,-2)).mean(0)[i,j]@wt
            for name,r in zip(('same','cross','diff'),[*scores,scores[0]-scores[1]]):result[key+'_'+c+'_'+name]=r
    return result
class Pool:
    def __init__(self,rows,mode):
        self.rows=rows;self.mode=mode
    def apply(self,q,k,v,native,scale):
        n,h,w,_=q.shape;a=torch.arange(n,device='cuda')
        t=torch.as_tensor([r['query'] for r in self.rows],device='cuda')
        if self.mode=='native':
            k1=k.float().cpu().numpy();v1=v.float().cpu().numpy()
            self.side=[geo(x,k1[i],v1[i]) if not x['changed'] else {} for i,x in enumerate(self.rows)]
            return native
        vv=v.float().clone()
        if self.mode!='full':
            for j,x in enumerate(self.rows):
                ga,gb=x['groups'];assert len(set(ga+gb))==len(ga)+len(gb)
                if self.mode=='shift':
                    groups=np.roll(ga+gb,min(len(ga),len(gb))//2)
                    ga,gb=groups[:len(ga)].tolist(),groups[len(ga):].tolist()
                for g in (ga,gb):vv[j,:,g]=vv[j,:,g].mean(1,keepdim=True)
        kk=k.repeat_interleave(h//k.size(1),1)
        vv=vv.repeat_interleave(h//v.size(1),1)
        raw=(q[a,:,t].float()[:,:,None]*kk.float()).sum(-1)*scale
        prob=raw.masked_fill(torch.arange(w,device='cuda')[None,None,:]>t[:,None,None],-torch.inf).softmax(-1)
        out=native.transpose(1,2).clone()
        out[a,t]=(prob[:,:,None]@vv).squeeze(2).to(out.dtype)
        return out.transpose(1,2).contiguous()
@torch.no_grad()
def collect_pool(name,tag):
    seed()
    bank,idx,test=flowset(name,False)
    active=[dict(test['qa',bank[i]['line'],z]) for i in idx['test'] for z in (False,True)]
    data_for(active)
    model=FrozenLM(CONFIG,CONFIG['checkpoints'][name])
    for k in ([3,13,19,23,27] if name=='qwen06' else [24,28]):
        dst=WORK/tag/name/f'L{k}'
        dst.mkdir(parents=True)
        e=Native(name,k,active,model)
        data=[];geom=[];started=time.time()
        for jj in parts(np.arange(len(active)),12 if name=='qwen8' else 32):
            rows=[active[i] for i in jj]
            results=[dict(model=name,layer=k,line=x['line'],swap=x['changed'],fact=x['fact'],relation=x['stratum'],group=x['group'],order=x['order']) for x in rows]
            for mode in ['native','full','pool','shift']:
                s=Pool(rows,mode)
                with e.ref.attention(k,s):ce,gap,correct=e.forward(jj,e.empty())
                for j,(l,g,c) in enumerate(torch.stack((ce[0],gap[0],correct[0].float()),1).cpu().numpy()):
                    if mode=='native' and s.side[j]:geom.append({**results[j],**s.side[j]})
                    results[j].update({mode+'_nll':float(l),mode+'_gap':float(g),mode+'_correct':bool(c)})
            data.extend(results)
        assert len(geom)==160 and len(data)==320
        err=abs(vec(data,'native_nll')-vec(data,'full_nll')).mean()
        assert err<(.05 if name=='qwen8' else .0002),err
        fcsv(dst/'geometry.csv',geom);fcsv(dst/'scores.csv',data)
        dump(dst/'run.json',dict(n=320,mae=float(err),device=torch.cuda.get_device_name(),time=time.time()-started,code=sha(Path(__file__))))
        note(name,k,'pool',err,len(data))
        del e;gc.collect();torch.cuda.empty_cache()
def analyse(tag,out):
    result=[]
    for g in sorted((WORK/tag).glob('*/*/geometry.csv')):
        geom=list(csv.DictReader(open(g)));s=list(csv.DictReader(open(g.parent/'scores.csv')))
        assert len(geom)==160 and len(s)==320 and all(x['line']==y['line'] for x,y in zip(geom,s[::2]))
        boot=resample(geom)
        r=dict(model=geom[0]['model'],layer=int(geom[0]['layer']))
        for key in list(geom[0])[10:]:ci(r,key,vec(geom,key),boot)
        pref={m:(vec(s,m+'_gap')>0).reshape(80,4).all(-1) for m in ['native','full','pool','shift']}
        mat=boot.reshape(2000,80,2).sum(2)
        for m in pref:
            loss=vec(s,m+'_nll')[::2]
            r[m+'_nll']=loss.mean()
            r[m+'_top1']=sum(x[m+'_correct']=='True' for x in s[::2])
            ci(r,m+'_delta',loss-vec(s,'full_nll')[::2],boot)
            r[m+'_hits']=sum(pref[m])
            r[m+'_retained']=sum(pref[m]&pref['full'])
            r[m+'_lost']=sum(~pref[m]&pref['full'])
            r[m+'_new']=sum(pref[m]&~pref['full'])
            ci(r,m+'_loss_frac',(~pref[m]&pref['full']).astype(float),mat)
        ci(r,'pool_minus_shift_hits',pref['pool'].astype(float)-pref['shift'],mat)
        ci(r,'pool_minus_shift_loss',(vec(s,'pool_nll')-vec(s,'shift_nll'))[::2],boot)
        result.append(r)
        print(r['model'],r['layer'],*[round(r[k],4) for k in ('K_raw_diff','V_raw_diff','pool_delta','shift_delta','full_hits','pool_lost','pool_new','shift_lost')])
    fcsv(WORK/out,result)
if __name__=='__main__':
    if sys.argv[1]=='all':analyse(*sys.argv[2:])
    else:collect_pool(*sys.argv[1:])
