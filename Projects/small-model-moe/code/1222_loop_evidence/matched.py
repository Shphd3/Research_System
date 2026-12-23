"""Hold the receiving state fixed and exchange the internal attention distribution in intervals of equal length."""
from scale16 import *
def bounded(p,rec,area):
    dist=p.idx[:,None,:,None]-torch.arange(p.k.size(2),device=p.z.device)
    pos=torch.arange(p.k.size(2),device=p.z.device)
    mask={'near':(dist>=0)&(dist<32),'far':(dist>=96)&(dist<128),
          'recent':pos>=128,'block':pos<128,'all':dist>=0}[area]
    a=p.att[rec]
    def get(x):
        if area=='all':return x
        if area=='block':
            u=a[...,:128].unflatten(-1,(4,32))
            v=x[...,:128].unflatten(-1,(4,32))
            cond=v/v.sum(-1,True)
            return torch.cat([(cond*u.sum(-1,True)).flatten(-2),a[...,128:]],-1)
        b=x*mask
        return a*(~mask)+(a*mask).sum(-1,True)*(b/b.sum(-1,True))
    vals={}
    for k in (7,8,9):
        w=get(p.att[k])
        assert torch.isfinite(w).all() and abs(w.sum(-1)-1).max()<2.e-6
        vals[k]=read(w,p.v)
    return vals
def test(p,y):
    z={'target':y,'native':p.ce(p.h9,y)}
    for t in (8,9):
        if t==9:
            h=p.h8;s=p.s+[unit_rms(h)];xn=p.an(9,h,s)
        else:h=p.z;s=p.s;xn=p.xn
        states={}
        for area in ['near','far','recent','block','all']:
            r=bounded(p,t,area)
            moves={k:p.project(t,xn,v) for k,v in r.items()}
            mn=str(t)+area
            for k,x in moves.items():states[mn+str(k)]=h+x
            d1=moves[8]-moves[7];d2=moves[9]-moves[8]
            n1,n2=norm(d1),norm(d2)
            amp=(.5*(n1**2+n2**2)).sqrt()
            for idx,m in enumerate([d1,d2]):
                v=h+moves[7]+m*(amp/norm(m).clamp_min(1e-9))
                states[mn+'eq'+str(idx+1)]=v
                z['amp'+mn+str(idx+1)]=norm(m)[...,0]
        for g in chunks(states,6):
            u=torch.cat(list(g.values()))
            hh=u+p.ffn(t,u,[q.repeat(len(g),1,1) for q in s])
            res=dict(zip(g,hh.chunk(len(g),0)))
            if t==8:res=p.finish_many(res)
            for key,x in res.items():z['ce'+key]=p.ce(x,y)
    return npdict(z)
def run(n,f,case,tag):
    path=out/f'{case}_matched_{tag}.npz'
    if path.exists():return
    arr=[]
    for k,x in enumerate(gpu(getdata(tag)).split(32)):
        p,y=panel(n,f,x,k==0)
        arr.append(test(p,y))
        if k%16==0:print(case,tag,k,peak(),flush=True)
    z=merge(path,arr)
    for rec in [8,9]:
        for area in ['near','far','recent','block','all']:
            assert abs(z[f'ce{rec}{area}{rec}']-z['native']).mean()<.001
    path=out/f'{case}_scale_{tag}.npz'
    if path.exists():
        ref=np.load(path)
        for rec in ['8','9']:
            for span,old in [('block','RHB'),('recent','HBGPW'),('all','z')]:
                assert abs(ref[rec+old]-z['ce'+rec+span+str(int(rec)-1)]).mean()<.001
    print('DONE',case,tag,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1];n,f=boot(case)
        for tag in sys.argv[2:]:run(n,f,case,tag)

