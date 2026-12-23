"""Compare using progressively older readouts with controlled L9 recipients and donor paths."""
from scale16 import *
from product16 import sets
from qualify import select
def receive9(p,h):
    s=p.s+[unit_rms(h)]
    x=p.an(9,h,s);q=p.project_q(9,x)
    r=native_sdpa(q,p.k,p.v,p.m9)
    def run(u):
        a=h+p.project(9,x,u)
        return a+p.ffn(9,a,s)
    return run,r
def cases(p):
    b=p.fo+p.ffn(8,p.fo,p.s)
    a9,ra=receive9(p,p.h8)
    b9,rb=receive9(p,b)
    result={}
    for k,r in [('7',p.r7),('8',p.r8),('9a',ra),('9b',rb)]:
        result['A'+k]=a9(r);result['B'+k]=b9(r)
    def mix(tag,old,new):
        if tag=='V0':return torch.cat([old[...,:128],new[...,128:]],-1)
        if tag=='F':return torch.cat([new[...,:128],old[...,128:]],-1)
        if tag=='zero':return torch.cat([torch.zeros_like(new[...,:128]),new[...,128:]],-1)
        if tag=='zeroF':return torch.cat([new[...,:128],torch.zeros_like(new[...,128:])],-1)
        raise AssertionError(tag)
    for t in ['V0','F','zero','zeroF']:
        state=p.after_read(mix(t,p.r7,p.r8))
        get,r=receive9(p,state)
        result['twice'+t]=get(mix(t,p.r7,r))
        result['once'+t]=get(r)
    return result
def run(n,f,case,tag):
    path=out/f'{case}_distance_{tag}.npz'
    if path.exists():return
    sem=tag.startswith(('action','reserved','direct'))
    def nat():
        for k,x in enumerate(gpu(getdata(tag)).split(32)):
            p,y=panel(n,f,x,k==0)
            yield k,p,y,None
    arr=[]
    for k,p,y,o in (sets(n,f,tag) if sem else nat()):
        z=cases(p)
        if sem:r={'out_'+key:select(p,h,y) for key,h in z.items()}
        else:
            r=dict(target=y)
            for key,x in z.items():
                l=p.logits(x)
                r['ce_'+key]=nll(l,y);r['top_'+key]=l.argmax(-1).int()
        arr.append(npdict(r))
        if k%(384 if sem else 16)==0:print(case,tag,k,peak(),flush=True)
    z=merge(path,arr)
    if sem:
        ref=np.load(out/f'{case}_cross_{tag}.npz')
        for s,t in [('A9a','A'),('B9b','B')]:assert abs(ref['out_'+t][:,:8]-z['out_'+s][:,:8]).mean()<.001
    else:
        ref=np.load(out/f'{case}_scale_{tag}.npz')
        for u,v in [('A9a','A'),('B9b','8reuse'),('A7','9use7'),('A8','9reuse'),('B7','both'),('onceV0','8reuseV0')]:
            assert abs(ref[v]-z['ce_'+u]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for tag in sys.argv[2:]:run(n,f,case,tag)

