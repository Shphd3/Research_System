"""P1. Evaluate stored-state reconstructions in F space, fixed reads, and closed-loop response."""
from fit import *
def e2(x):return x.double().square().sum(tuple(range(1,x.ndim)))
def project(x,u,r):
    w=u[...,:r]
    return (x@w)@w.transpose(-1,-2)
def variants(v,m,b,mu,d,simple=False):
    pred=v['F7']-mu-d
    zz={k:reg(z,v) for k,z in m.items() if not k.startswith('shallow')}
    assert (zz['joint']-pred).abs().max()<1.e-5
    base=zz['joint']
    zz.update(fixed=base+b['mean'],doc=base+(v['F7']-base).mean(2,keepdim=True),
              block=base+mu,shift=base+shift(mu),wrong=base+mu+wrong(d),truth=v['F7'])
    for mode in ['delta','D','gradient','random']:
        for r in ([16] if simple else [1,4,8,16,32,64,128]):
            zz[f'{mode}{r}']=base+mu+project(d,b[mode],r)
    return zz
def getreads(p,full,v0,errs):
    out={}
    for t in [7,8,9]:
        a=p.att[t]
        hist=a[...,:128]
        for key,b in errs.items():
            r=read(hist,b)
            out[f'R{t}_'+key]=e2(r)
        out[f'R{t}_ref']=e2(read(hist,full))
        out[f'R{t}_all']=e2(read(a,p.f7))
    return out
def depth(p,v,m):
    # Comparison with the same information types and masks, *own* frozen Kt, V0, native Q, three reads.
    z={}
    for t in (4,7):
        target=v[f'F{t}']
        fit=reg(m['shallow' if t==4 else 'simple'],v)
        e=target-fit
        d=center(e)
        z[f'd{t}f']=e2(target)
        z[f'd{t}e']=e2(e)
        z[f'd{t}d']=e2(d)
        for j in range(3):
            K=p.banks[t][0]
            a=att(p.qa[t+j],K,p.m9)[...,:128]
            for name,r in [('f',target),('e',e),('d',d)]:
                z[f'd{t}r{j}'+name]=e2(read(a,r))
    return z
def test(p,y,m,b,full,verify):
    v,pred,mu,d=decompose(p,m)
    zz=variants(v,m,b,mu,d,not full)
    orig=p.ce(p.h9,y)
    aout=dict(target=y,native=orig,F_ref=e2(v['F7']),slot7=p.slot[7].mean(2) if p.n.arm!='latest' else torch.ones((len(y),4,5),device='cuda')*-1)
    aout.update(depth(p,v,m))
    aout.update(getreads(p,v['F7'],v['V0'],{k:v['F7']-vv for k,vv in zz.items()}))
    ds=sum([gram(perblock(a,d)) for a in p.att.values()])
    raw_d=gram(d)
    for k,vv in zz.items():
        aout['F_'+k]=e2(vv-v['F7'])
    gD=torch.cat([cg(perblock(a,d)) for a in p.att.values()],2)
    aout['D_ref']=e2(gD)
    for mode in ('D','delta','gradient','random'):
        for r in ([1,4,8,16,32,64,128] if full else [16]):
            aout['D_'+mode+str(r)]=e2(gD-project(gD,b[mode],r))
    for group in chunks(zz,int(os.environ.get('GROUP','7'))):
        states=p.swap(group)
        for k,h in states.items():aout['ce_'+k]=p.ce(h,y)
    if verify:
        assert (aout['ce_truth']-orig).abs().mean()<.001
        assert (d.unflatten(-2,(4,32)).mean(-2)).abs().max()<1.e-5
        assert (perblock(p.att[8],d).sum(-2)-read(p.att[8][...,:128],d)).abs().max()<1.e-5
    return npdict(aout),ds,raw_d
def main(case,tag,full):
    n,f=boot(case);m,b=readmaps(case)
    data=gpu(getdata(tag))
    t=time.time();res=[];dg=0;eg=0
    for j,x in enumerate(data.split(int(os.environ.get('STORE_B','32')))):
        p,y=panel(n,f,x,j==0)
        z,g,h=test(p,y,m,b,full,j==0)
        dg=dg+g;eg=eg+h
        res.append(z)
        if j%4==0:print('P1',case,tag,len(res),peak(),round(time.time()-t,2),flush=True)
    name=f'{case}_store_{tag}'
    assert not (out/(name+'.npz')).exists()
    allv=merge(out/(name+'.npz'),res)
    save(out/(name+'_mom.npz'),npdict(dict(D=dg,delta=eg)))
    assert np.array_equal(allv['target'],data[:,-32:].cpu().numpy())
    print('DONE',name,len(res),round(time.time()-t,2),'mae',np.abs(allv['ce_truth']-allv['native']).mean(),flush=True)
if __name__=='__main__':
    with torch.no_grad():main(sys.argv[1],sys.argv[2],'short' not in sys.argv[3:])
