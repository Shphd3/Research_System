"""Conditional attention factorization of task selectivity. Hold each recipient fixed, average over two real recipients."""
from triples import *
from itertools import product
keys='HBCWOR'
combs=[''.join(k for k,j in zip(keys,v) if j) or 'z' for v in product([0,1],repeat=6)]
def distinct(a,m,n):
    u=(a*m).sum(-1,True);v=(a*n).sum(-1,True)
    return torch.stack([u/(u+v),v/(u+v)],0)
def mainbatch(p,y,order,shift):
    i=torch.arange(len(order),device=p.z.device)
    pos=torch.arange(p.k.size(2),device=p.z.device)[None,None,None,:]
    offset=pos-((97 if shift else 106)+11*order)[:,None,None,None]
    word=(offset>=2)&(offset<10);span=(offset>=0)&(offset<11)
    other=span&~word;hist=pos<128;rest=hist&~span
    def parts(a):
        h=distinct(a,hist,~hist)
        b=distinct(a,span,rest)
        mix=distinct(a,word,other)
        return [h,b,(mix,rel(a*other)),rel(a*word),rel(a*rest),rel(a*(~hist))]
    z={}
    for t in [7,8,9]:
        # switches off = animal donor. switches on = occupational donor.
        p0=parts(att(p.q[t][i|1],p.k,p.m8))
        p1=parts(att(p.q[t][i&~1],p.k,p.m8))
        d={}
        for key in combs:
            h,b,(c,n),w,o,r=[(v1 if name in key else v0) for name,v0,v1 in zip(keys,p0,p1)]
            a=h[0]*(b[0]*(c[0]*w+c[1]*n)+b[1]*o)+h[1]*r
            assert (a>=0).all() and (a.sum(-1)-1).abs().max()<3e-6
            d[str(t)+key]=read(a,p.v)
        for g in chunks(d,6):
            posts=take7(p,g) if t==7 else applied(p,g,t)
            for k,v in posts.items():z[k]=select(p,v,y)
    return npdict(z)
def run(n,f,case,tag):
    path=out/f'{case}_alloc_{tag}.npz'
    if path.exists():
        with np.load(path) as fd:verify(dict(fd),case,tag)
        return
    arr=[]
    for k,p,y,o in sets(n,f,tag):
        arr.append(mainbatch(p,y,o,'shift' in tag))
        if k%384==0:print(case,tag,k,peak(),flush=True)
    z=merge(path,arr)
    verify(z,case,tag)
def verify(z,case,tag):
    ref=np.load(out/f'{case}_triple_{tag}.npz')
    for t in '789':
        for job in [0,1]:
            other=job^1
            for key,q in [('z','other'),(keys,'own')]:
                a=ref['r'+t+'full'+t+(q if job==0 else ('own' if q=='other' else 'other'))]
                assert abs(z[t+key][job::2,:8]-a[job::2,:8]).mean()<.001
            for area,k in [('word','W'),('amt','B')]:
                nm=keys.replace(k,'') if job==0 else k
                a=ref['r'+t+area+t+'other']
                assert abs(z[t+nm][job::2,:8]-a[job::2,:8]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for tag in sys.argv[2:]:run(n,f,case,tag)

