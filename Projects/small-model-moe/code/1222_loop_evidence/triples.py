"""Actual recipients L7, L8, L9 for query donor trajectories. Recompute all later operations."""
from product16 import sets,rel
from scale16 import applied
from bridge import *
from qualify import select
def take7(p,dd):
    L=len(dd);n=p.n
    def tile(x):return torch.cat([x]*L,0)
    xn=tile(p.xn7);y=tile(p.x6)+p.project(7,xn,torch.cat(list(dd.values())))
    s=[tile(x) for x in p.s6]
    h=y+p.ffn(7,y,s)
    k=tile(p.k);v=tile(p.v)
    c=tile(p.c);sn=tile(p.sn)
    for t in (8,9):
        s=s+[unit_rms(h)];xn=p.an(t,h,s)
        q=n._proj_q(xn,c,sn,n.body_wq[2],t,2)
        r=native_sdpa(q,k,v,tile(p.m8 if t==8 else p.m9))
        y=h+p.project(t,xn,r)
        h=y+p.ffn(t,y,s)
    return dict(zip(dd,h.chunk(L,0)))
def batch(p,y,order,shift):
    i=torch.arange(len(order),device=p.z.device)
    pos=torch.arange(p.k.size(2),device=p.z.device)[None,None,None,:]
    offset=pos-((97 if shift else 106)+11*order)[:,None,None,None]
    word=(offset>=2)&(offset<10);span=(offset>=0)&(offset<11)
    hist=pos<128;rest=hist&~span
    cache={}
    for t in (7,8,9):
        for typ,q in [('own',0),('other',1),('phrase',2),('alt',3)]:
            cache[str(t)+typ]=att(p.q[t][i^q],p.k,p.m8)
    output={}
    for r in [7,8,9]:
        a=p.att[r];h=(a*hist).sum(-1,True)
        d={}
        for name,u in cache.items():
            m=(u*span).sum(-1,True)/(u*hist).sum(-1,True)
            for key,b in [('full',u),('word',a*(~word)+(a*word).sum(-1,True)*rel(u*word)),
                          ('amt',a*(~hist)+h*(m*rel(a*span)+(1-m)*rel(a*rest)))]:
                d[f'r{r}'+key+name]=read(b,p.v)
        for sub in chunks(d,6):
            z=take7(p,sub) if r==7 else applied(p,sub,r)
            for k,v in z.items():output[k]=select(p,v,y)
    return npdict(output)
def run(n,f,case,tag):
    path=out/f'{case}_triple_{tag}.npz'
    if path.exists():return
    arr=[]
    for k,p,y,o in sets(n,f,tag):
        arr.append(batch(p,y,o,'shift' in tag))
        if k%384==0:print(case,tag,k,peak(),flush=True)
    z=merge(path,arr)
    ref=np.load(out/f'{case}_native_{tag}.npz')
    for r in range(7,10):
        for k in ['word','amt','full']:
            assert abs(z[f'r{r}{k}{r}own'][:,:8]-ref['answer'][:,:8]).mean()<.001
    rf=np.load(out/f'{case}_receiver_{tag}.npz')
    for k in z:
        if k.startswith('r8') and '9' not in k:
            assert abs(z[k][:,:8]-rf['out_'+k[2:]][:,:8]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for tag in sys.argv[2:]:run(n,f,case,tag)

