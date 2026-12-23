"""S8. Two fixed label score offsets from independent fitting families, no refit on test."""
from meetdata import *
from interpret21 import inputs
from decompose21 import bdetail

def counterfactual(s,mode,test):
    tr=inputs(s,'fit',mode);te=inputs(s,test,mode)
    train=np.stack([tr[j][...,2] for j in ['old','new']])
    x=np.stack([te[j][...,2] for j in ['old','new']])
    n=x.shape[2]; units=8*n
    orientation=signed(2).reshape(1,8,1,1)
    u=(train*orientation).mean(-1).reshape(2,4,64)
    mu=u.mean(-1)
    for k,keyname in enumerate(['old','new']):
        for i in range(4):
            mu0=num(row('cal_params',step=s,mode=mode,level=3,node=i,source=keyname),'offset')
            np.testing.assert_allclose(mu[k,i],mu0,atol=1.e-12)
    w=bootw(8,n)
    rng=np.random.default_rng(122302)
    z=rng.multinomial(32,np.full(32,1./32),size=(len(w),8)).reshape(len(w),4,64)/64
    delta=np.concatenate([(mu[1]-mu[0])[None,:],np.einsum('ijl,jl->ij',z,u[1]-u[0])])
    one=orientation[0,...]*delta[0].repeat(2)[:,None,None]
    cond=np.stack((x[0],x[0]+one,x[1]-one,x[1]))
    np.testing.assert_allclose(cond[1:3].mean((1,2,3)),x.mean((1,2,3)),atol=1.e-12)
    y=hit(cond).mean(-1).reshape(4,-1)
    baseres=y.mean(-1)
    for i,k in enumerate(['before','after']):
        np.testing.assert_allclose(baseres[i*3],num(rankrow(s,'correct',test,mode),k))
    arr=np.column_stack([y.mean(-1),y@w.T])
    rr={'hold_fit':arr}
    # Do not edit scores beyond the two mixed combinations. Conditional-on-fit endpoints are unchanged.
    b=arr.copy()
    for t in range(0,len(w),100):
        k=slice(t+1,min(len(w),t+100)+1)
        val=delta[k].repeat(2,1)[:,:,None,None]*orientation
        for idx,score in [(1,x[0]+val),(2,x[1]-val)]:
            p=hit(score).mean(-1).reshape(len(score),-1)
            b[idx,k]=np.sum(w[t:t+len(score)]*p,1)
    rr['resample_fit']=b
    ret={}
    for method,allfour in rr.items():
        o,ox,xo,v=allfour
        dc=((ox-o)+(v-xo))/2
        du=((xo-o)+(v-ox))/2
        np.testing.assert_allclose(v-o,dc+du,atol=1e-12)
        for j,k in enumerate(('old','update_offset_only','update_centered_only','new')):
            ret[(method,k)]=allfour[j]
        ret[(method,'total')]=v-o
        ret[(method,'offset')]=dc
        ret[(method,'centered')]=du
    return ret

def calc():
    rows=[]
    for s in tim():
        for test in ['hold','extra']:
            a=counterfactual(s,'plain',test)
            b=counterfactual(s,'fill',test)
            for mode,data in [('plain',a),('fill',b),('gap',{k:a[k]-b[k] for k in a})]:
                for (method,c),val in data.items():
                    item=dict(step=s,deck=test,mode=mode,method=method,measure=c,n=256 if test=='hold' else 128,**bdetail(val))
                    rows.append(item)
                    if mode=='gap' and test=='hold' and c in ('total','offset','centered'):
                        print(s,method,c,*np.round(arr(item)*100,3))
    writecsv('offset_cells.csv',rows)
    rows=[]
    for a,s in allpoints():
        if not p0path(a,s).exists():continue
        x=margin(panel(p0path(a,s)))
        for g in range(3):
            # Pair the two sibling nodes using the pre-fixed item index within each leaf.
            m=x[...,g];right=np.arange(8)^(4>>g)
            l=np.arange(8)[right>np.arange(8)]
            p=m[l];q=m[right[l]]
            pos=(p>0)&(q>0);neg=(p<0)&(q<0);same=(p*q<0);tie=(p*q==0)
            assert (pos|neg|same|tie).all()
            assert (np.add.reduce([v.astype(int) for v in [pos,neg,same,tie]])==1).all()
            np.testing.assert_allclose(hit(p+q).mean(),num(p0(a,s,g+1),'pair_mean'))
            for name,v in [('both_correct',pos),('both_wrong',neg),('same_label',same),('one_tied',tie),('ordering',hit(p+q))]:
                rows.append(dict(model=a,step=s,level=g+1,measure=name,trials=v.size,count=v.sum(),**stats(v.mean(-1),k=4)))
    writecsv('pair_cells.csv',rows)
if __name__=='__main__':calc()
