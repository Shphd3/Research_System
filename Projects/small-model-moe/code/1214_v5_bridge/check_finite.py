"""Independent coordinate-level audit of the C++ effective-parameter update."""
import numpy as np,csv,json,sys
from scipy.special import expit
from natural_stream import WORK,dump
p=WORK/sys.argv[1]
trace=np.dtype([('loss','f8'),('public','f8'),('id','i4'),('clips','i4')])
n=90;B=8192;eta=0.5*np.sum(1./np.arange(1,n+1))
q=expit(1+.4*((37*np.arange(1,n+1)+45)%90-45)/45.)
H=-(q*np.log(q)+(1-q)*np.log(1-q))
def snap(i):return np.fromfile(p/(prefix+str(i)+'.state'),float).reshape(3,5,90)
error=[]
s='121301_'
for z in csv.DictReader(open(p/'arms.csv')):
    prefix=s+z['arm']+'_'
    curve=np.fromfile(p/(s+z['arm']+'.trace'),trace)
    az=float(z['A'])
    k=np.array([z['kq'],z['kq'],z['kk'],z['kk'],z['kv']],float)[:,None]
    scale=np.array([337.5]*4+[1])[:,None]
    rho=np.zeros((5,1));rho[-1]=.1
    vg=10 if int(z['vgroup']) else 90
    qg=10 if int(z['qgroup']) else 90
    idx=np.arange(n)
    qlr=eta*float(z['aq'])*(1+(idx//qg)*qg*int(z['boost']))
    vlr=eta*float(z['av'])*(1+(idx//vg)*vg*int(z['boost']))
    lrs=np.stack([qlr]*4+[vlr])
    for t in (1,2,3,101):
        counts=np.fromfile(p/(s+str(t)+'.batch'),np.int32).reshape(19,90)
        pos,neg,y=counts[:15].reshape(3,5,90)
        same,opp,h1,h2=counts[15:]
        assert (pos+neg).sum()+(same+opp).sum()==8192
        if t==1:
            old=np.zeros((5,n));old[[0,3,4]]=1.
            x=np.zeros((5,n))
        else:old,x,_=snap(t-1)
        W=old[:2];K=old[2:4];v=old[-1]
        a=expit(np.sum(W*K,axis=0)/100-az)
        d=2*a-1
        g1=(same*expit(v)-h1)/B
        g2=(opp*expit(d*v)-h2)/B
        gv=g1+g2*d
        gm=g2*v*2*a*(1-a)
        div=np.maximum(1.,np.abs(qlr*337.5*gm/100).reshape(-1,qg).max(1)/.1)
        gm/=div.repeat(qg)
        grads=np.vstack((gm*K/100,gm*W/100,gv))
        gc=np.sqrt(450)*(pos*expit(x+np.log(99))+neg*expit(x-np.log(99))-y)/B
        du=-eta*gc-lrs*np.sqrt(scale*k)*grads
        df=-lrs*np.sqrt(scale*(1.-k-rho))*grads
        db=-vlr*np.sqrt(.1)*gv.reshape(-1,vg).sum(1).repeat(vg)
        real=old+np.sqrt(scale)*(np.sqrt(k)*du+np.sqrt(1.-k-rho)*df+np.sqrt(rho)*db)
        xn=x+np.sqrt(450)*du
        truth=snap(t)
        r=expit((real[:2]*real[2:4]).sum(0)/100-az)
        scores=np.stack([real[4],(2*r-1)*real[4]])
        kl=(np.logaddexp(0,scores)-q*scores-H).mean(0)
        rc=.5*np.log1p(.0099*(np.exp(xn)+np.exp(-xn)-2)).mean()
        diff=max(np.abs(real-truth[0]).max(),np.abs(xn-truth[1]).max(),np.abs(np.exp(xn)-truth[2]).max(),
           abs(kl.max()-curve['loss'][t-1]),abs(rc-curve['public'][t-1]))
        assert diff<1e-9,(z['arm'],t,diff)
        error.append(float(diff))
print('verified',len(error),'snapshots; max',max(error))
dump(p/'numpy_check.json',dict(steps=[1,2,3,101],max_error=max(error),n=len(error)))
