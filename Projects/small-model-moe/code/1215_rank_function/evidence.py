"""Existing natural language panel; re-score the entire reference answer after a single removal."""
from cases import *
import attention_inputs as native
native.hide_unavailable_extensions()
from qwen import Model,flip,qa_bank,load_doc
from tokenizers import Tokenizer
from split import DEFS
def dataset():
    tk=Tokenizer.from_file(str(native.MODEL3/'tokenizer.json'))
    mf=json.loads((ROOT/'inputs/manifest.json').read_text())
    assert sha(ROOT/'inputs/panel.jsonl')==mf['panel_sha256'] and sha(native.MODEL3/'tokenizer.json')==mf['tokenizer_sha256']
    enc=lambda t:tk.encode(t,add_special_tokens=False).ids
    ds=qa_bank(ROOT);out=[]
    for r in ds:
        if not r['split'].endswith('eval'):continue
        for switch,example in enumerate([r,flip(r)]):
            for kind in ['qa','copy']:
                p=example['prompt']
                if kind=='copy':p=p.rsplit('Question: ',1)[0]+'Question: Copy this exactly: '+r['target']['answer']+'\nAnswer:'
                tag='competitor' if kind=='qa' and switch else 'target'
                a=r[tag]['answer'];tokens=enc(p);all_tokens=enc(p+' '+a)
                assert all_tokens[:len(tokens)]==tokens and all_tokens[len(tokens)]==r['target_id' if tag=='target' else 'distractor_id']
                out.append(dict(group=r['group'],fact=r['fact'],task=kind,switch=switch,order=r['order'],split=r['split'],relation=r['stratum'],n=len(all_tokens)-len(tokens),prompt_len=len(tokens),x=all_tokens))
    assert len(out)==2144
    return sorted(out,key=lambda r:len(r['x']))
def variants(m):
    out=[('base','none',0,None,None)];checks={}
    for b in 'vqko':
        layer=getattr(m.att,b+'_proj');W=layer.weight.detach()
        path=ROOT/'rep-r2'/f'basis_{b}.pt'
        B=torch.load(path,map_location='cpu',weights_only=False)
        S=torch.as_tensor(np.load(ROOT/'rep-r2'/f'profiles_{b}.npz')['S'],device='cuda')
        checks[b]={'sha':sha(path)}
        for k in DEFS:
            u=B[k]['u'].cuda();v=B[k]['v'].cuda();idx=B[k]['indices'].cuda()
            target=S[idx]
            err=(W@v-u*target).norm()/(u*target).norm()
            assert err<.001,(b,k,err)
            checks[b][k]=[float(err),idx.tolist()]
            delta=(u*target)@v.T
            out.append((b.upper()+k,'delete',0,layer,delta))
            if b=='v'and k!='RND':
                out.extend((b.upper()+k,'rand',j,layer,delta)for j in range(8))
                out.append((b.upper()+k,'scale',0,layer,delta))
    return out,checks
@torch.no_grad()
def main():
    start=time.time();data=dataset();print('data',len(data),len(data[-1]['x']))
    m=Model()
    print('loaded',time.time()-start)
    check=m.verify(load_doc(ROOT,'fresh',2)[0])
    print('verify',check)
    tests,info=variants(m)
    (RUN/'qa_checks.json').write_text(json.dumps([check,info]))
    prepare=[]
    for j in range(0,len(data),32):
        ds=data[j:j+32]
        L=max(len(r['x']) for r in ds)-1
        xs=np.array([r['x'][:-1]+[151643]*(1+L-len(r['x']))for r in ds])
        h=m.cache(xs)
        spans=[(i,t-1,r['x'][t])for i,r in enumerate(ds)for t in range(r['prompt_len'],len(r['x']))]
        ii,tt,yy=torch.tensor(spans,device='cuda').T
        prepare.append((h,ii,tt,yy))
    print('prepared',time.time()-start)
    n=np.array([r['n']for r in data]);starts=n.cumsum()-n
    def evaluate():
        ce=[];acc=[]
        for h,ii,t,y in prepare:
            pos,rot=m.rot(h);o=m.run_layers(h,m.layers[m.i:],pos,rot)
            logits=F.linear(m.norm(o[ii,t]),m.embed)
            ce.append(F.cross_entropy(logits,y,reduction='none'));acc.append(logits.argmax(-1).eq(y))
        per=torch.cat(ce).cpu().numpy().astype(float)
        exact=np.minimum.reduceat(torch.cat(acc).cpu().numpy(),starts)
        assert np.isfinite(per).all()
        return np.column_stack([np.add.reduceat(per,starts)/n,exact,per[starts]])
    results=[];tags=[]
    for a,b,j,layer,mat in tests:
        if layer:handle=layer.register_forward_hook(hook(mat,b,121514+j))
        try:curr=evaluate()
        finally:
            if layer:handle.remove()
        results.append(curr);tags.append([a,b,j])
        print(a,b,j,round(time.time()-start,1),curr.mean(axis=0))
        if b!='rand' or j==7:
            np.savez(RUN/'qa_part.npz',values=np.array(results),tags=np.array(tags))
    assert np.array_equal(evaluate(),results[0])
    np.savez(RUN/'qa.npz',values=np.array(results),tags=np.array(tags))
    write(RUN/'qa_targets.csv',[{k:v for k,v in r.items()if k!='x'}for r in data])
    print('complete',torch.cuda.max_memory_allocated())
if __name__=='__main__':main()
