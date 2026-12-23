import numpy as np, csv, os,sys
from pathlib import Path
Z,L=map(lambda k:Path(os.environ[k]),('ZW','ZE'))
groups=('LL','LS','SL','SS','rnd'); ts=(2,3,5,6,8,9)
def get(name):return list(csv.DictReader(open(L/(name+'.csv'))))
def save(name,arr):
    assert arr
    with (L/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(arr[0]));w.writeheader();w.writerows(arr)
def avg(rr,k):return np.mean([float(r[k]) for r in rr])
def bi(n):
    return np.vstack([np.ones(n),np.random.default_rng(122323).multinomial(n,np.full(n,1/n),5000)])
bw=bi(512);bq=bi(256)/256
def conf(v):
    assert np.isfinite(v).all()
    q=np.quantile(v[1:],[.025,.975,.025/6,1-.025/6])
    return dict(mean=v[0],lo=q[0],hi=q[1],lo6=q[2],hi6=q[3])
def summary():
    a=[];b=[]
    for s in (6000,3000):
        geo=get('geometry'+str(s)); axes=get('axes'+str(s))
        for t in ('1','4','7'):
            for k in [4,8,16,32,64]:
                x=[r for r in geo if r['stage']==t and int(r['k'])==k];assert len(x)==4
                a.append(dict(step=s,stage=t,k=k,cross=sum(int(r['cross']) for r in x),**{n:avg(x,n) for n in ('overlap','expected','energy1','energy2','cos','random','upmass')},low=min(float(r['overlap']) for r in x),high=max(float(r['overlap']) for r in x)))
            for d in ['web','q']:
                for g in groups[:-1]:
                    x=[r for r in axes if r['stage']==t and r['group']==g and r['domain']==d]
                    rhos=np.array([float(r['corr']) for r in x]);beta=np.array([float(r['slope']) for r in x])
                    assert np.allclose(beta,rhos*np.sqrt([float(r['ratio']) for r in x]))
                    b.append(dict(step=s,stage=t,data=d,group=g,n=len(x),gain=sum(int(r['gain']) for r in x),beta_above=int(sum(beta>1)),bmax=beta.max(),increased=sum(float(r['ratio'])>1 for r in x),same_var_share=np.mean(rhos**2),**{k:avg(x,k) for k in ['ratio','slope','corr','shift']},other=avg(x,'other') if d=='web' else ''))
    save('geo',a);save('signals',b)
def differences(arr):
    return {**arr,'SL-LL':arr['SL']-arr['LL'],'SL-rnd':arr['SL']-arr['rnd'],'SL-LS':arr['SL']-arr['LS']}
def freq(z,s):
    target=np.load(os.environ['XW']+'/pages.npy')[:,-32:]
    bucket=np.load(Z.parent/'1220_pair/d384/input/tok_bucket.npy')[target]
    rows=[];stats={}
    for t in ts:
        ref=z[f'{t}_ref'].astype(float)
        xx=np.stack([z[f'{t}_{g}']-ref for g in groups],-1)
        assert xx.shape==(512,32,5)
        bins=np.minimum(10,np.floor(ref)).astype(int)
        for style in ('raw','matched'):
            bb=[bins==i for i in range(11) if min(((bins==i)&(bucket==0)).sum(),((bins==i)&(bucket>=3)).sum())>=20] if style=='matched' else [np.ones_like(ref,dtype=bool)]
            masks=np.stack([q&c for q in bb for c in (bucket>=3,bucket==0)],axis=2)
            den=(bw@masks.sum(1)).reshape(len(bw),-1,2);assert den.min()>0
            wei=den.min(2,keepdims=True);wei/=wei.sum(1,keepdims=True)
            def aggregate(z):
                v=np.einsum('ntk,ntg->nkg',masks.astype(float),z)
                res=(bw@v.reshape(512,-1)).reshape(*den.shape,z.shape[-1])
                return (res*(wei/den)[...,None]).sum(1)
            diff=aggregate(xx)
            losses=aggregate(ref[...,None])[0,:,0]
            overall=bw@xx.mean(1)/512
            for i,gp in enumerate(('low','high','low-high','all')):
                ar=[diff[:,0],diff[:,1],diff[:,0]-diff[:,1],overall][i]
                for g,v in differences(dict(zip(groups,ar.T))).items():
                    stats[(t,style,gp,g)]=v
                    rows.append(dict(step=s,t=t,style=style,metric=gp,group=g,low=int(den[0,:,0].sum()),high=int(den[0,:,1].sum()),nll_low=losses[0],nll_high=losses[1],**conf(v)))
    save(f'web{s}',rows);return stats
def sem(z,s,mode):
    out=[];gates=[];st={}
    def m(k):
        y=z[k].astype('d')
        assert y.shape==(3072,2)
        if mode=='fill':assert np.max(abs(y[0::2]-y[1::2]))<1e-4
        return (y[:,0]-y[:,1]).reshape(256,2,3,2).mean(-1)
    assert np.all(z['g'].reshape(-1,3,2)==np.arange(3)[None,:,None])
    assert np.all(z['fam'].reshape(256,12)==np.unique(z['fam'])[:,None])
    refnat=m('2_ref'); assert all(np.array_equal(m(f'{t}_ref'),refnat) for t in (5,8))
    for t in ts:
        ref=m(f'{t}_ref')
        dd={g:ref-m(f'{t}_{g}') for g in groups}
        for i,gp in enumerate(['subject','branch','topic','topic-subject']):
            if i<3:
                for h in [0,1]:
                    v=(ref[:,h,i]>0)
                    gates.append(dict(step=s,mode=mode,t=t,level=gp,wording=h,n=256,hits=int(v.sum()),**conf(bq@v)))
            vv={g:v[:,:,i] if i<3 else v[:,:,2]-v[:,:,0] for g,v in dd.items()}
            for g,x in differences(vv).items():
                v=bq@x.mean(1)
                st[(t,mode,gp,g)]=v
                out.append(dict(step=s,mode=mode,t=t,level=gp,group=g,n=256,hits=int((ref[:,:,i]>0).sum()) if i<3 else '',after=int(((ref[:,:,i]-x)>0).sum()) if i<3 and g in groups else '',w0=x[:,0].mean(),w1=x[:,1].mean(),**conf(v)))
    save(f'{mode}{s}',out);save(f'gate_{mode}{s}',gates);return st
def run(s,mode):
    z=np.load(Z/f'read{s}_{mode}.npz')
    stats=freq(z,s) if mode=='web' else sem(z,s,mode)
    rows=[];changes=[]
    for t in ts:
        vals=[]
        for g in groups:
            d=z[f'diag_{t}_{g}']
            x=d[:,:6].sum(0)/d[:,6].sum();vals.append(x[1])
            rows.append(dict(step=s,mode=mode,t=t,group=g,n=int(d[:,6].sum()),tv_full=x[0],tv=x[1],delta0=x[2],deltaF=x[3],active=x[4],alpha=x[5],worst=d[:,7].max()))
        assert np.ptp(vals)<3.e-5
    for (t,st,gp,g),v in stats.items():
        if t%3==0:changes.append(dict(step=s,t=t,style=st,measure=gp,group=g,**conf(v-stats[(t-1,st,gp,g)])))
    save(f'diagnostics_{mode}{s}',rows);save(f'changes_{mode}{s}',changes)
if __name__=='__main__':
    summary()
    for s in [6000,3000]:
        for mode in ['web','plain','fill']:
            if (Z/f'read{s}_{mode}.npz').exists():
                run(s,mode);print('complete',s,mode)
