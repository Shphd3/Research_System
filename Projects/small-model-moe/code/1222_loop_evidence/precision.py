"""Diagnose brittle residual equality on actual FP32 cache independently in double arithmetic."""
from structure16 import *
def exact(p):
    v=[p.raw[t][:,:,:128].double() for t in [0,1,2,4,7]]
    b,a=p.slot[4][:,:,:128].double(),p.slot[7][:,:,:128].double()
    val4=sum(b[...,j:j+1]*u for j,u in enumerate(v[:4]))
    val7=sum(a[...,j:j+1]*u for j,u in enumerate(v))
    pred,_=fused(v[0],v[3],v[4],val4,b,a)
    c=(a[...,1]*b[...,2]-a[...,2]*b[...,1])/(b[...,1]+b[...,2])
    err=(val7-pred-c[...,None]*(v[1]-v[2])).abs().amax((-3,-2,-1))
    return err,(b[...,1]+b[...,2]).amin((1,2)),((a[...,1]+a[...,2])/(b[...,1]+b[...,2])).amax((1,2))
if __name__=='__main__':
    with torch.no_grad():
        n,f=boot('base-15259')
        for i,x in enumerate(gpu(getdata('challenge')[:192]).split(24)):
            p,y=panel(n,f,x,i==0)
            _,d,z,c=oracle(p)
            err,minb,gmax=exact(p)
            print(i,'actual FP32 max',float(z.max()),'mean',float(z.mean()),'double max',float(err.max()),'min beta',float(minb.min()),'max amp',float(gmax.max()),flush=True)
