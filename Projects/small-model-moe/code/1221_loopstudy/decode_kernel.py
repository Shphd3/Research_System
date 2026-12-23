"""One query per document. K, V0, F contiguous [B,4,T,128]. Previous and returned reads [B,8,1,256]."""
import triton
import triton.language as tl
import torch

# A single probability vector controls both value paths. Keep updated and unchanged rows in the same layout.
@triton.jit
def _read(Q,K,V0,VF,OLD,OUT,T:tl.constexpr,N:tl.constexpr,NB:tl.constexpr,
          REFRESH0:tl.constexpr,REFRESH1:tl.constexpr):
    pid=tl.program_id(0)
    d=tl.arange(0,128)
    h=pid%8
    o=pid*256+d
    if (((REFRESH0|REFRESH1)>>h)&1)!=0:
        q=tl.load(Q+pid*128+d).to(tl.float32)
        t=tl.arange(0,NB)
        mem=(pid//2*T+T-N+t[:,None])*128+d[None,:]
        k=tl.load(K+mem,t[:,None]<N,other=0.).to(tl.float32)
        z=tl.sum(k*q[None,:],1)*0.08838834764831845
        z=tl.where(t<N,z,-float("inf"))
        w=tl.exp(z-tl.max(z,0))
        w=w/tl.sum(w,0)
        if ((REFRESH0>>h)&1)!=0:
            r=tl.load(V0+mem,t[:,None]<N,other=0.).to(tl.float32)
            tl.store(OUT+o,tl.sum(w[:,None]*r,0))
        else:tl.store(OUT+o,tl.load(OLD+o))
        if ((REFRESH1>>h)&1)!=0:
            v=tl.load(VF+mem,t[:,None]<N,other=0.).to(tl.float32)
            tl.store(OUT+o+128,tl.sum(w[:,None]*v,0))
        else:tl.store(OUT+o+128,tl.load(OLD+o+128))
    else:
        tl.store(OUT+o,tl.load(OLD+o))
        tl.store(OUT+o+128,tl.load(OLD+o+128))

# GQA-paired control. Both queries see the same bank, so score them against a shared tile.
@triton.jit
def _pair(Q,K,V0,VF,OLD,OUT,T:tl.constexpr,N:tl.constexpr,NB:tl.constexpr,
          REFRESH0:tl.constexpr,REFRESH1:tl.constexpr):
    pid=tl.program_id(0)
    d=tl.arange(0,128)
    h=2*(pid%4)
    oa=pid*512+d
    ob=oa+256
    t=tl.arange(0,NB)
    mem=(pid*T+T-N+t[:,None])*128+d[None,:]
    ka=tl.load(Q+pid*256+d).to(tl.float32)
    kb=tl.load(Q+pid*256+d+128).to(tl.float32)
    key=tl.load(K+mem,t[:,None]<N,other=0.).to(tl.float32)
    za=tl.sum(key*ka[None,:],1)*0.08838834764831845
    zb=tl.sum(key*kb[None,:],1)*0.08838834764831845
    za=tl.where(t<N,za,-float("inf"));zb=tl.where(t<N,zb,-float("inf"))
    wa=tl.exp(za-tl.max(za,0));wb=tl.exp(zb-tl.max(zb,0))
    wa=wa/tl.sum(wa,0);wb=wb/tl.sum(wb,0)
    if ((REFRESH0>>h)&3)!=0:
        r=tl.load(V0+mem,t[:,None]<N,other=0.).to(tl.float32)
        if ((REFRESH0>>h)&1)!=0:tl.store(OUT+oa,tl.sum(wa[:,None]*r,0))
        else:tl.store(OUT+oa,tl.load(OLD+oa))
        if ((REFRESH0>>h)&2)!=0:tl.store(OUT+ob,tl.sum(wb[:,None]*r,0))
        else:tl.store(OUT+ob,tl.load(OLD+ob))
    else:
        tl.store(OUT+oa,tl.load(OLD+oa))
        tl.store(OUT+ob,tl.load(OLD+ob))
    if ((REFRESH1>>h)&3)!=0:
        v=tl.load(VF+mem,t[:,None]<N,other=0.).to(tl.float32)
        if ((REFRESH1>>h)&1)!=0:tl.store(OUT+oa+128,tl.sum(wa[:,None]*v,0))
        else:tl.store(OUT+oa+128,tl.load(OLD+oa+128))
        if ((REFRESH1>>h)&2)!=0:tl.store(OUT+ob+128,tl.sum(wb[:,None]*v,0))
        else:tl.store(OUT+ob+128,tl.load(OLD+ob+128))
    else:
        tl.store(OUT+oa+128,tl.load(OLD+oa+128))
        tl.store(OUT+ob+128,tl.load(OLD+ob+128))

METHODS={'full':(255,255,1.),'allF':(0,255,1.),'sixF':(0,222,1.),'four':(154,154,1.),'half':(255,255,.5),'recentF':(0,255,.75)}
assert [i for i in range(8) if 222>>i&1]==[1,2,3,4,6,7]
assert [i for i in range(8) if 154>>i&1]==[1,3,4,7]
def devread(q,k,a,b,old,mode,paired=False,warps=8):
    B,_,T,_=k.shape
    m0,m1,portion=METHODS[mode]
    count=round(T*portion)
    out=torch.empty_like(old)
    op=_pair if paired else _read
    op[(B*(4 if paired else 8),)](q,k,a,b,old,out,T,count,triton.next_power_of_2(count),m0,m1,num_warps=warps,num_stages=1)
    return out
def checkread(q,k,a,b,old,mode):
    m0,m1,portion=METHODS[mode]
    count=round(k.shape[2]*portion)
    def fmt(u):return u[:,:,-count:].expand(-1,-1,-1,-1).repeat_interleave(2,dim=1).float()
    w=(q.float()@fmt(k).mT/128**.5).softmax(-1)
    hh=torch.arange(8,device=q.device)[None,:,None,None]
    r=torch.cat([torch.where((m>>hh)&1==1,w@fmt(v),prev.float()) for m,v,prev in zip((m0,m1),(a,b),old.chunk(2,-1))],-1)
    return r
if __name__=='__main__':
    torch.manual_seed(2121)
    for t in [128,256]:
        q=torch.randn(8,8,1,128,device='cuda',dtype=torch.bfloat16)
        k,a,b=[torch.randn(8,4,t,128,device='cuda',dtype=q.dtype) for _ in range(3)]
        old=torch.randn(8,8,1,256,device='cuda',dtype=q.dtype)
        for mode in METHODS:
            ref=checkread(q,k,a,b,old,mode)
            for paired in [False,True]:
                u=devread(q,k,a,b,old,mode,paired)
                err=(ref-u.float()).norm()/ref.norm()
                print(t,mode,paired,float(err),flush=True)
                assert err<.005
