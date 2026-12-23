"""Fixed ridge. Fit labels rotate only on training rows. Reuse the same held-out examples."""
from statcommon import *
from tasks import enc
import scipy.sparse as sp
import scipy.linalg as la
def Xbow(dat):
    x=[enc(r['stem']) for r in dat]
    z=sp.csr_matrix((np.ones(sum(map(len,x))),np.concatenate(x),np.cumsum([0]+list(map(len,x)))),shape=(len(x),50257))
    return sp.diags(1/np.asarray(z.sum(1))[:,0])@z
def readout(z,eq=False,shuffle=False):
    vals=np.empty((8,32,2,3))
    rng=np.random.default_rng(1223)
    for test_style in [0,1]:
        for g in range(3):
            for node in range(1<<g):
                nleaf=8>>g
                i0=node*nleaf
                ind=np.arange(1024).reshape(8,8,8,2)[i0:i0+nleaf]
                tr=ind[:,0::2,:,1-test_style].reshape(nleaf,-1);te=ind[:,1::2,:,test_style].ravel()
                if eq:tr=tr[:,::(4>>g)]
                tr=tr.ravel()
                y=np.repeat([1.,-1.],len(tr)//2)
                if shuffle:y=rng.permutation(y)
                x=z[tr];xt=z[te]
                if sp.issparse(x):
                    g0=(x@x.T).toarray()
                    g1=(xt@x.T).toarray()
                    c=g0.mean(0)
                    g0=g0-c[None,:]-c[:,None]+c.mean()
                    g1=g1-c[None,:]-g1.mean(1,keepdims=True)+c.mean()
                else:
                    x=x.astype('d');xt=xt.astype('d')
                    m=x.mean(0);x-=m;xt-=m
                    g0=x@x.T;g1=xt@x.T
                scale=np.trace(g0)
                assert scale>0
                alpha=la.solve(g0+.01*scale*np.eye(len(y)),y,assume_a='pos')
                xtg=(g1@alpha).reshape(nleaf,-1)
                yt=np.repeat([1.,-1.],nleaf//2)
                vals[i0:i0+nleaf,:,test_style,g]=yt[:,None]*xtg
    return vals
def record(k,arr,rows,nd,tag,cond):
    hitv=hit(arr)
    for g in range(3):
        v=hitv[...,g]
        r=dict(**tag,condition=cond,obj=k,level=g+1,acc0=v[...,0].mean(),acc1=v[...,1].mean(),
            **stats(v.mean(-1)),**groupci(v))
        rows.append(r)
        if cond in ('std','equal'):
            for node,y in enumerate(v.reshape((1<<g),-1,32,2)):
                nd.append(dict(**tag,condition=cond,obj=k,level=g+1,node=node,acc0=y[...,0].mean(),acc1=y[...,1].mean(),**stats(y.mean(-1),len(y))))
def changes(allz,cond,tag,write,rows):
    for i,j in [(1,2),(2,4),(4,7),(1,7),(4,5),(5,6),(7,8),(8,9)]:
        if i not in write or j not in write:continue
        for k in ['K','F','V','X']:
            if k+str(i) not in allz or k+str(j) not in allz:continue
            gain=hit(allz[k+str(j)])-hit(allz[k+str(i)])
            for name,v in [('G1',gain[...,0]),('G2',gain[...,1]),('G3',gain[...,2]),('A',gain[...,0]-gain[...,2])]:
                rows.append(dict(**tag,condition=cond,early=i,late=j,obj=k,measure=name,**stats(v.mean(-1)),**groupci(v)))
def main():
    ds=readset('questions')
    assert all((v['fold']=='hold')==bool((i//16)%2) and v['leaf']==i//128 and v['style']==i%2 for i,v in enumerate(ds))
    rows=[];nd=[];diff=[]
    bow=Xbow(ds)
    baseline={'bow':bow,'length':np.array([[len(enc(r['stem']))] for r in ds],float)}
    for label,feat in baseline.items():
        for cond in ('std','equal','permuted'):
            scores=readout(feat,cond=='equal',cond=='permuted')
            record(label,scores,rows,nd,dict(model='text',step=0),cond)
            np.save(J/f'probe_{label}_{cond}.npy',scores)
    for a,s in allpoints():
        p=J/f'feats_{key(a,s)}.npz'
        if not p.is_file():continue
        tag=dict(model=a,step=s)
        standard=(a=='base' and s==61036) or (a=='full' and s in [3000,6000])
        cores=[0,1,2,4,7] if a=='base' else list(range(10))
        with np.load(p) as src:
            for cond in (['std','equal','last','permuted','head0','head1','head2','head3'] if standard else ['std']):
                cached=J/f'readout_{key(a,s)}_{cond}.npz'
                zz={}
                if cached.exists():zz=dict(np.load(cached))
                else:
                    for item in src.files:
                        if item.endswith('_end') or item[0] not in 'KFVX' and item!='embed':continue
                        if cond.startswith('head') and item[0] not in 'KFV':continue
                        feat=src[item+('_end' if cond=='last' else '')]
                        if cond.startswith('head'):feat=feat.reshape(1024,4,128)[:,int(cond[-1])]
                        zz[item]=readout(feat,cond=='equal',cond=='permuted')
                    np.savez(cached,**zz)
                for k,arr in zz.items():record(k,arr,rows,nd,tag,cond)
                changes(zz,cond,tag,cores,diff)
        print('done',a,s,flush=True)
    for f,rr in [('probes.csv',rows),('probe_nodes.csv',nd),('probe_deltas.csv',diff)]:
        if rr:writecsv(f,rr)
    for r in diff:
        if r['early']==1 and r['late']==2 and r['measure']=='A' and r['condition'] in ('std','equal') and r['obj'] in ('K','F') and r['step'] in [3000,61036,6000]:
            print(*(r[k] for k in ('model','step','condition','obj','mean','l95','h95')),flush=True)
if __name__=='__main__':main()
