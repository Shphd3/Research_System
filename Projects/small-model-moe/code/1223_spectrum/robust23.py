"""Post-hoc controls. Never used to select spectral axes or fit intervention."""
from stats23 import *
def transitions(s):
    rows=get(f'axes{s}');saved=[]
    for a in ['1','4','7']:
        for d in ['web','q']:
            for k in [16,32,64]:
                grp=[]
                for h in range(4):
                    z=[x for x in rows if x['stage']==a and int(x['head'])==h and x['domain']==d]
                    assert len(z)==128
                    ranks=lambda v:np.argsort(np.argsort([-float(r[v]) for r in z]))+1
                    m=(ranks('var1')>k)&(ranks('var2')<=k)
                    for j,x in enumerate(z):
                        if int(x['rank'])>k and int(x['newrank'])<=k:
                            grp.append((m[j],float(x['slope']),float(x['ratio'])))
                b,r,q=np.array(grp).T
                saved.append(dict(step=s,stage=a,domain=d,threshold=k,n=len(b),retained=int(b.sum()),varup=int((q>1).sum()),amp=int((r>1).sum()),mean=r.mean(),max=r.max()))
    save(f'rerank{s}',saved)
def repeat(s):
    z=np.load(Z/f'read{s}_web.npz')
    x=np.load(os.environ['XW']+'/pages.npy')
    tar=x[:,97:129];bucket=np.load(Z.parent/'1220_pair/d384/input/tok_bucket.npy')[tar]
    repeat=np.stack([(x[:,:i]==x[:,i:i+1]).any(1) for i in range(97,129)],1)
    # Verify numbering and exact definition with a second, sequential implementation.
    for i,row in enumerate(x):
        seen=set(row[:97])
        for j,t in enumerate(row[97:]):
            assert repeat[i,j]==(t in seen);seen.add(t)
    unq=np.zeros(512,bool);unq[np.unique(x[:,:20],axis=0,return_index=True)[1]]=True
    cells=[];cmp=[]
    for t in ts:
        ref=z[f'{t}_ref'].astype(float)
        X={g:z[f'{t}_{g}']-ref for g in groups}
        X={**X,'LL-SL':X['LL']-X['SL'],'LL-SS':X['LL']-X['SS'],'LL-rnd':X['LL']-X['rnd']}
        val=np.stack(list(X.values()),-1)
        bins=np.minimum(10,np.floor(ref)).astype(int)
        def matched(A,B,n):
            keep=[j for j in range(11) if min(((bins==j)&m).sum() for m in (A,B))>=n]
            masks=np.stack([(bins==j)&m for j in keep for m in (A,B)],-1)
            counts=(bw@masks.sum(1)).reshape(len(bw),len(keep),2)
            assert counts[0].min()>0 and (counts.min(2).sum(1)>0).all()
            if counts.min()==0: print("Empty resampled cells with exactly zero matched weight",s,t,(counts==0).sum())
            wei=counts.min(2); wei/=wei.sum(1,keepdims=True)
            def agg(v):
                per=np.einsum('ntk,ntg->nkg',masks.astype(float),v)
                total=(bw@per.reshape(512,-1)).reshape(*counts.shape,-1)
                return ((total/np.maximum(counts[...,None],1))*wei[:,:,None,None]).sum(1)
            return agg,counts[0].sum(0).astype(int),masks.any(-1),int(counts[0].min(1).sum())
        lo,hi=bucket>=3,bucket==0
        agg,N,elig,omega=matched(lo,hi,20)
        total=agg(val);part=agg(val*repeat[...,None])
        mass=agg(repeat[...,None].astype(float))[0,:,0]
        for i,m in enumerate((lo,hi)):
            for j,g in enumerate(X):
                k=dict(step=s,t=t,freq=['low','high'][i],group=g,n=N[i],repeat=int((elig&m&repeat).sum()),mass=mass[i],overlap=omega)
                for tag,v in [('total',total[:,i,j]),('repeat',part[:,i,j]),('novel',total[:,i,j]-part[:,i,j])]:
                    cells.append(dict(**k,which=tag,**conf(v)))
        for tag,A,B,n in [('low',repeat&lo,~repeat&lo,10),('high',repeat&hi,~repeat&hi,10),('uniq20',lo&unq[:,None],hi&unq[:,None],20)]:
            agg,nn,_,w=matched(A,B,n)
            val2=agg(val)
            for j,g in enumerate(X):
                cmp.append(dict(step=s,t=t,panel=tag,group=g,n1=nn[0],n2=nn[1],weight=w,first=val2[0,0,j],second=val2[0,1,j],**conf(val2[:,0,j]-val2[:,1,j])))
    save(f'repeat{s}',cells);save(f'conditional{s}',cmp)
if __name__=='__main__':
    for s in (6000,3000):
        transitions(s)
        if (Z/f'read{s}_web.npz').exists():repeat(s)
