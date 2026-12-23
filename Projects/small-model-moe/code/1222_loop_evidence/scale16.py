"""Six factors of attention reweighting. Every hybrid is a probability over exactly the visible prefix."""
from bridge import *
from itertools import product
FCT='RHBGPW'
levels=[''.join(k for k,x in zip(FCT,t) if x) or 'z' for t in product([0,1],repeat=6)]
def ratios(x):
    a=x[...,:128];r=x[...,128:]
    out={'H':a.sum(-1,True),'R':r/r.sum(-1,True)}
    for key,n,g in [('B',128,32),('G',32,8),('P',8,2),('W',2,1)]:
        m=a.unflatten(-1,(128//g,g)).sum(-1)
        q=m.unflatten(-1,(128//n,n//g))
        out[key]=(q/q.sum(-1,True)).flatten(-2).repeat_interleave(g,-1)
    assert torch.isfinite(out['R']).all()
    return out
def hybrid(a,z,code):
    r,h,b,g,p,w=[z[k] if k in code else a[k] for k in FCT]
    return torch.cat([h*b*g*p*w,(1.-h)*r],-1)
def conditions(p,t):
    old=p.att[t-1];new=p.att[t]
    assert torch.equal(p.m8,p.m9)
    a=ratios(old);z=ratios(new)
    assert abs(hybrid(a,z,FCT)-new).max()<2e-6 and abs(hybrid(a,z,'z')-old).max()<2e-6
    for code in levels:
        v=hybrid(a,z,code)
        assert (v>=-1.e-6).all() and (v.sum(-1)-1).abs().max()<2.e-6 and v.masked_select(~p.m8).abs().max()<1e-6
        yield code,read(v,p.v)
def applied(p,reads,t):
    if t==8:return p.finish_many(p.swap8(reads))
    names=list(reads);L=len(reads)
    h=p.h8.repeat(L,1,1)
    prior=[v.repeat(L,1,1) for v in p.s]+[unit_rms(h)]
    z=p.an(9,h,prior)
    a=p.project(9,z,torch.cat(list(reads.values())))
    y=h+a
    return dict(zip(names,(y+p.ffn(9,y,prior)).chunk(L,0)))
def both(p):
    b=p.fo+p.ffn(8,p.fo,p.s)
    y=b+p.project(9,p.an(9,b,p.s+[unit_rms(b)]),p.r7)
    return y+p.ffn(9,y,p.s+[unit_rms(b)])
def controlled(p,t):
    r0,r1={8:(p.r7,p.r8),9:(p.r8,p.r9true)}[t]
    v={'full':r1,'reuse':r0,'reuseV0':torch.cat((r0[...,:128],r1[...,128:]),-1),
         'reuseF':torch.cat((r1[...,:128],r0[...,128:]),-1)}
    if t==9:v['use7']=p.r7
    for g in (2,8,32):
        a=p.att[t];prev=a[...,:128]
        q=prev.unflatten(-1,(128//g,g)).mean(-1).repeat_interleave(g,-1)
        w=torch.cat([q,a[...,128:]],-1)
        v['avg'+str(g)]=read(w,p.v)
        v['avgF'+str(g)]=torch.cat([r1[...,:128],v['avg'+str(g)][...,128:]],-1)
    return v
def evalp(p,t):
    a=dict(conditions(p,t));a.update(controlled(p,t))
    for it in chunks(a,6):yield applied(p,it,t)
def run(n,f,case,tag):
    file=out/f'{case}_scale_{tag}.npz'
    if file.exists():return
    data=gpu(getdata(tag));items=[];start=time.time()
    for j,x in enumerate(data.split(32)):
        p,y=panel(n,f,x,j==0)
        z=dict(target=y,A=p.ce(p.h9,y),skip8=p.ce(p.finish(p.z),y),skip9=p.ce(p.h8,y),both=p.ce(both(p),y))
        for t in (8,9):
            for group in evalp(p,t):
                for k,h in group.items():z[str(t)+k]=p.ce(h,y)
            if j==0:
                assert abs(z[str(t)+FCT]-z['A']).mean()<.001 and abs(z[str(t)+'z']-z[str(t)+'reuse']).mean()<.001
        items.append(npdict(z))
        if j%8==0:print(case,tag,j,round(time.time()-start,1),peak(),flush=True)
    z=merge(file,items)
    ref=np.load(out/f'{case}_bridge_{tag}.npz')
    for key,k in [('A','A'),('8z','B'),('skip8','E'),('8reuseV0','reuseV0'),('8reuseF','reuseF')]:
        assert abs(z[key]-ref['ce_'+k]).mean()<.001
    print('DONE',case,tag,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for tag in sys.argv[2:]:run(n,f,case,tag)

