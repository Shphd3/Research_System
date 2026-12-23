"""U-Net diagnostic: swap direct depth sources, keep the original expert route."""
from replay import (Path,sys,torch,json,np,setup,start,yield_device,mkpanel,gpu,
                    matched,norm,merge,npdict)
from stats import weights,write
def pick(a,b,rng):
    keep=np.zeros_like(a,dtype=bool)
    same=np.zeros_like(a)
    diff=np.zeros_like(a)
    for j in range(16):
        for i,tok in enumerate(a[:,j]):
            good=np.where(b[:,j]==tok)[0]
            if len(good):
                keep[i,j]=True
                same[i,j]=rng.choice(good)
            diff[i,j]=rng.choice(np.where(b[:,j]!=tok)[0])
    return keep,same,diff
def equal_chord(x,near,far):
    v=x/norm(x)
    ortho=far-v*(far*v).sum(-1,keepdim=True)
    return (near*v).sum(-1,keepdim=True)*v+matched(ortho,near-(near*v).sum(-1,keepdim=True)*v)
def patch(p,y,banks):
    n=p.n;m=n.tok_mixer_ffn
    base=m(8,p.s)
    r=p.xf(8,p.d,p.s).flatten(0,1)
    ff=n.ffn
    routes=ff.gates[8](r);sg=ff.sh_gate[8](r)
    def fixed(mix):
        x=n.n2[8](p.d+n.tokmix_alpha_ffn[8]*mix)
        h=ff.gates[8].register_forward_hook(lambda *args:routes)
        g=ff.sh_gate[8].register_forward_hook(lambda *args:sg)
        try:return p.d+ff(x,8,n.shared_stage_map[8])
        finally:h.remove();g.remove()
    hs={'A':p.h8,'self':fixed(base)}
    extra={}
    for label,rg in [('early',range(1,5)),('mid',range(5,8))]:
        def getmix(src):
            return matched(m(8,[src[k] if k in rg else a for k,a in enumerate(p.s)]),base)
        a,b=map(getmix,banks)
        c=equal_chord(base,a,b)
        for k,v in [('same',a),('diff',b),('equal',c)]:
            hs[label+'_'+k]=fixed(v)
            extra[label+'_'+k+'_rel']=(norm(base-v)/norm(base)).squeeze(-1)
        assert (extra[label+'_equal_rel']-extra[label+'_same_rel']).abs().max()<1e-5
    post=p.finish_many(hs,block=3)
    res={k:-p.logits(h).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1) for k,h in post.items()}
    return npdict({**res,**extra})
@torch.inference_mode()
def run():
    o,r,j=map(Path,sys.argv[1:])
    assert o.resolve()!=r.resolve()
    setup()
    torch.cuda.set_per_process_memory_fraction(.32)
    case='base-15259'
    yield_device()
    net,f=start(case)
    rng=np.random.default_rng(215)
    for dom in ['web','news']:
        dest=r/f'skip_{dom}.npz'
        if dest.exists():continue
        raw=np.load(o/f'data_test_{dom}.npz')['ids']
        recv=raw[768:1152]
        donors=raw[1152:1536]
        assert len(recv)==len(donors)==384
        assert len({a[:128].tobytes() for a in raw})==1536
        keep,same,diff=pick(recv[:,-17:-1],donors[:,-17:-1],rng)
        bank=[]
        for i in range(0,384,16):
            yield_device()
            p,_=mkpanel(net,f,gpu(donors[i:i+16]),not i)
            bank.append(torch.stack(p.s,2))
        bank=torch.cat(bank)
        ref=np.load(o/f'raw_test_{dom}_{case}.npz')
        chunks=[]
        for i in range(0,384,16):
            yield_device()
            sel=slice(i,i+16)
            p,y=mkpanel(net,f,gpu(recv[sel]),not i)
            assert torch.equal(p.x[p.i,p.idx],gpu(recv[sel,-17:-1]))
            idx=torch.arange(16,device='cuda')[None]
            banks=[bank[gpu(ix[sel]),idx].unbind(2) for ix in [same,diff]]
            chunk=patch(p,y,banks)
            assert np.abs(chunk['A']-chunk['self']).mean()<1e-4
            assert np.abs(chunk['A']-ref['A'][768+i:768+i+16]).mean()<.001
            chunks.append({**chunk,'eligible':keep[sel],'donor_same':same[sel],'donor_diff':diff[sel],'token':recv[sel,-17:-1]})
        merge(dest,chunks)
        print(dom,keep.sum(),keep.any(1).sum(),len(np.unique(recv[:,-17:-1][keep])),flush=True)
        del bank
    summarize(r,j)
def summarize(r,j):
    rows=[];parts=[]
    for dom in ['web','news']:
        z=np.load(r/f'skip_{dom}.npz');keep=z['eligible']
        vals={'self':z['self']-z['A']}
        for L in ['early','mid']:
            for k in ['same','diff','equal']:
                val=L+'_'+k
                vals[val]=z[val]-z['A']
                vals[val+'_rel']=z[val+'_rel']
            for k in ['diff','equal']:
                vals[L+'_'+k+'_minus_same']=vals[L+'_'+k]-vals[L+'_same']
        sums={k:(v*keep).sum(1,dtype=float) for k,v in vals.items()}
        sums['count']=keep.sum(1)
        parts.append(sums)
    for name,groups,wt in [('web',parts[0],weights(384)),('news',parts[1],weights(384,seed=1239)),('mixed',{k:np.r_[parts[0][k],parts[1][k]] for k in parts[0]},np.column_stack([weights(384),weights(384,seed=1239)])/2)]:
        count=groups['count']
        den=wt@count
        for k,v in groups.items():
            if k=='count':continue
            lo,hi=np.quantile((wt@v)/den,[.025,.975])
            rows.append(dict(domain=name,articles=len(count),represented=(count>0).sum(),eligible=count.sum(),total=16*len(count),measure=k,est=v.sum()/count.sum(),lo=lo,hi=hi))
    write(j/'skip.csv',rows)
if __name__=='__main__':run()
