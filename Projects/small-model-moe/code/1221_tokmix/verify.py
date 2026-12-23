"""Second pass after first readout. Crossed Q sources; route vs computation."""
from replay import (Path,sys,np,torch,json,setup,start,yield_device,from_part,gpu,
                    mkpanel,npdict,merge,native_sdpa,restrict,matched,random_chord)
def query_test(p,labels):
    n=p.n
    s=p.s; x=p.z; ma=n.tok_mixer_attn; a=ma(8,s)
    z=n.tokmix_alpha_attn[8]
    def branch(h,m):
        q=p.project_q(8,n.n1[8](h+z*m))
        return p.after_read(native_sdpa(q,p.k,p.v,p.m8))
    hs={'A':p.h8,'self':branch(x,a)}
    for name,mask in [('other',1),('phrase',8)]:
        j=torch.arange(len(x),device=x.device)^mask
        hs[name+'_x']=branch(x[j],a)
        hs[name+'_mix']=branch(x,a[j])
        hs[name+'_joint']=branch(x[j],a[j])
        if mask==1:
            hs['rand_x']=branch(random_chord(x,matched(x[j],x)),a)
            hs['rand_mix']=branch(x,random_chord(a,matched(a[j],a)))
    stack=torch.stack(s,dim=-2)
    logits=stack @ ma.dirs[8]/ma.d**.5+ma.offs[8,:9]
    w=logits.softmax(-1)*9
    for name,omit in [('early',[1,2,3,4]),('short',[2,3,4]),('mid',[5,6,7])]:
        keep=[k for k in range(9) if k not in omit]
        hs[name]=branch(x,restrict(ma,s,keep,a))
        hs['zero_'+name]=branch(x,(w[...,keep,None]*stack[...,keep,:]).sum(-2))
    post=p.finish_many(hs,block=3)
    return npdict({k:p.logits(h).log_softmax(-1)[:,0,labels] for k,h in post.items()})
def ffn_test(p,y):
    n=p.n
    a,f=n.tok_mixer_attn,n.tok_mixer_ffn
    mo=n.ffn; stage=n.shared_stage_map[8]
    s=p.s
    def routeval(t):return mo.gates[8](t.flatten(0,1))
    def shval(t):return mo.sh_gate[8](t.flatten(0,1))
    def apply(inputs,route,shgate):
        rv=routeval(route);sv=shval(shgate)
        h=mo.gates[8].register_forward_hook(lambda *args:rv)
        h2=mo.sh_gate[8].register_forward_hook(lambda *args:sv)
        try:return p.d+mo(inputs,8,stage)
        finally:h.remove();h2.remove()
    def xf(m):return n.n2[8](p.d+n.tokmix_alpha_ffn[8]*m)
    def choices(t):return (routeval(t).sigmoid()+mo.expert_bias).topk(mo.k,dim=-1).indices.sort(-1).values
    x=p.xf(8,p.d,s)
    m=f(8,s)
    v=xf(restrict(f,s,[8],m))
    xn=n.n1[8](p.z+n.tokmix_alpha_attn[8]*restrict(a,s,[8],a(8,s)))
    r=native_sdpa(p.project_q(8,xn),p.k,p.v,p.m8)
    h=p.z+p.project(8,xn,r)
    changed=(choices(x)!=choices(v)).any(-1).reshape(y.shape)
    hs={'A':p.h8,'self':apply(x,x,x),'route':apply(x,v,x),'inputs':apply(v,x,x),
        'shgate':apply(x,x,v),'both_fixed_shgate':apply(v,v,x),'ffn':p.d+mo(v,8,stage),
        'att':h+p.ffn(8,h,s),'both':h+mo(n.n2[8](h+n.tokmix_alpha_ffn[8]*restrict(f,s,[8],m)),8,stage),
        'Q':p.after_read(r),'off_ffn':p.d+mo(xf(torch.zeros_like(m)),8,stage)}
    for k,keep in [('ffn_noearly',[0,5,6,7,8]),('ffn_nomid',[0,1,2,3,4,8]),('ffn_ends',[0,8])]:
        hs[k]=p.d+mo(xf(restrict(f,s,keep,m)),8,stage)
    post=p.finish_many(hs,block=3)
    out={k:-p.logits(h).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1) for k,h in post.items()}
    out['changed']=changed.float()
    return npdict(out)
@torch.inference_mode()
def main():
    o,r=map(Path,sys.argv[1:3]); assert o.resolve()!=r.resolve()
    setup(seed=122115)
    torch.cuda.set_per_process_memory_fraction(.32)
    panel=json.loads((o/'questions.json').read_text())
    labels=gpu(json.loads((o/'labels.json').read_text())['labels'])
    for case in sys.argv[3:]:
        yield_device()
        net,f=start(case)
        for kind in ['ask','web','news']:
            dest=r/f'check_{case}_{kind}.npz'
            if dest.exists():continue
            ask=kind=='ask'
            if ask:ref=np.load(r/f'{case}_ask.npz')
            else:
                data=np.load(o/f'data_test_{kind}.npz')['ids']
                ref=np.load(o/f'raw_test_{kind}_{case}.npz')
            chunks=[]
            b=128 if ask else 16
            for i in (range(0,2048,b) if ask else range(256,768,b)):
                yield_device()
                if ask:
                    p=from_part(net,f,panel[i:i+b],i==0)
                    row=query_test(p,labels)
                    for k,l in [('other_joint','wrongQ'),('early','no_early'),('mid','no_mid')]:
                        assert np.abs(row[k]-ref[l][i:i+b]).mean()<1e-4
                else:
                    p,y=mkpanel(net,f,gpu(data[i:i+b]),i==256)
                    assert np.array_equal(y.cpu().numpy(),ref['target'][i:i+b])
                    row=ffn_test(p,y)
                assert np.abs(row['self']-row['A']).mean()<1e-4
                assert np.abs(row['A']-ref['A'][i:i+b]).mean()<.001
                chunks.append(row)
                del p
            result=merge(dest,chunks)
            print(case,kind,result['A'].shape,'self MAE',np.abs(result['self']-result['A']).mean(),'peak GB',torch.cuda.max_memory_allocated()/1e9,flush=True)
        del net,f
        torch.cuda.empty_cache()
if __name__=='__main__':main()
