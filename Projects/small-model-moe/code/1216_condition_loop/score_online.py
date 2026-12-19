"""E06 check raw held-out predictions, first-round boundary, update rates and wait."""
from measure import *
from score_updates import wait
DS=['D06','D10','D16','D22','D16late','D22late']
checks=['TownRand','Bias','BiasSmall','Suppress','Upweight','TownBlind','Random']
def contrast(df,a,b):
    ref=df[df.arm==a].set_index('world').sort_index()
    tgt=df[df.arm==b].set_index('world').sort_index()
    assert tgt.index.equals(ref.index)
    v=ref.wait.to_numpy()-tgt.wait.to_numpy()
    d=dict(reference=a,test=b,n=len(v),mean=v.mean(),sd=v.std(ddof=1),pos=int((v>0).sum()),neg=int((v<0).sum()),zero=int((v==0).sum()))
    for k in ['old','old_ce','overall','final','stable','ever']:d[k]=float((tgt[k]-ref[k]).mean())
    def quality(sign):
        return (min(sign*d[k] for k in ['old','final','stable'])>=-.01 and max(sign*d[k] for k in ['old_ce','overall'])<=.01)
    boot=np.random.default_rng(121606).choice(v,(20000,len(v)),replace=True).mean(1)
    d['low'],d['high']=np.quantile(boot,[.05/8,1-.05/8])
    d['quality']=bool(quality(1));d['reverse_quality']=bool(quality(-1))
    d['forward']=bool(d['mean']>=2 and d['pos']>=10 and d['low']>0 and d['quality'])
    d['reverse']=bool(d['mean']<=-2 and d['neg']>=10 and d['high']<0 and d['reverse_quality'])
    d['specific']=bool(d['mean']>=1 and d['pos']>=9 and d['quality'])
    return d

def data(src,stage,dst):
    if stage!='smoke':verified(src)
    worlds=sorted(p for p in (src/stage).iterdir() if p.is_dir())
    assert len(worlds)==dict(smoke=1,dev=4,confirm=12)[stage]
    stats=[];cells=[];curves=[];gates=[];loads=[];metadata=[]
    for d in worlds:
        w=int(d.name);p=d/'P3'
        meta=load(p/'completed.json')
        archive=ROOT/'inputs'/('e06_'+('dev' if stage=='smoke' else stage))/f'{w}.npz'
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==load(archive.parent/'manifest.json')[archive.name]
        f=np.load(p/'measure.npz')
        z=np.load(archive)
        hist=f['history'].astype(float)
        choices=meta['arms'];sched=meta['base'];i_ref=choices.index(sched)
        r=f['rare'];c=f['reg']
        n=meta['rounds'];width=meta['width']
        assert (n,width)==((2,4) if stage=='smoke' else (64,42))
        assert len(r)==42 and len(c)==150 and np.array_equal(np.sort(np.r_[r,c]),np.arange(192))
        assert np.array_equal(np.flatnonzero(z['flag']),np.sort(r))
        assert not np.isin(z['joint'][:,:,1:]//4,r).any()
        assert np.all(np.sort(z['joint'][:,:,0]//4,axis=1)==np.sort(r))
        assert not (z['joint']%4==3).any() and not (z['warm']%4==3).any()
        # Independent estimate of the historical default and the exception bit.
        bank=z['bank'].reshape(-1,15)
        truth=z['bank'][:,3,12]
        marks=z['joint'][0].ravel()
        default=np.array([np.bincount(bank[z['warm'][z['warm']//4%16==j],12]).argmax() for j in range(16)])
        derived=np.zeros(192,dtype=bool)
        derived[marks//4]=bank[marks,12]!=default[marks//4%16]
        assert np.array_equal(default,z['default']) and np.array_equal(derived,z['flag'])
        assert np.array_equal(derived,f['flag']) and np.array_equal(default,f['default'])
        assert np.isfinite(hist).all() and np.isfinite(f['train_ce']).all()
        assert hist.shape==(19,n+1,192,4) and f['train_ce'].shape==(18,n*width*4)
        for ar in [hist,f['default_route'],f['off']]:
            assert np.isfinite(ar).all()
            assert np.array_equal(ar[...,2]==truth,ar[...,1].astype(bool))
        assert np.array_equal(hist[i_ref,0],hist[-1,0])
        assert np.array_equal(hist[i_ref,:,c,2],hist[-1,:,c,2])
        assert np.array_equal(hist[i_ref,-1,:,2],f['default_route'][-1,:,2])
        assert np.array_equal(hist[choices.index('TownBlind'),-1,:,2],f['default_route'][choices.index('TownBlind'),:,2])
        assert np.array_equal(hist[choices.index('Upweight'),1,:,2],hist[i_ref,1,:,2])
        for j,lab in enumerate(choices[:-1]):
            code=lab if lab in DS else sched
            exp=int(code[1:3])/100.
            rr=np.arange(1,n+1)
            eta=exp*np.where((rr>32)&code.endswith('late'),.1+.45*(1+np.cos(np.pi*(rr-32)/32)),1.)
            per=eta[:,None]*np.array([1./13,1.,1.,1.])[None,:]
            if lab=='Upweight':per[1:,0]*=2
            assert np.allclose(f['train_lr'][j].reshape(n,width,4),per[:,None],rtol=1.e-6,atol=1.e-9)
        warm=load(d/'warm/warm.json')['scores']
        metadata.append(dict(world=w,ref=sched,old=warm['unseen_old_acc'],rare=warm['unseen_acc'],flags=derived.sum(),unique_keys=len(np.unique(marks//4)),
             params=meta['params'],scale=meta['scale'],tokens=meta['tokens'],updates=meta['updates'],elapsed=meta['elapsed'],peak=meta['peak_bytes']))
        for j,g in enumerate(meta['groups']):
            table=z['posterior'][j,r]
            k,l=np.triu_indices(len(r),1)
            same=(r[k]%16==r[l]%16)
            clash=(table[k]*table[l]).sum(-1)>0
            assert g['shared_conflict']==(same&clash&(truth[r[k]]!=truth[r[l]])).sum()
            prior=z['prior'][j]
            x=z['joint'][:n,:width]//4
            counts=prior[x[0]].sum(axis=(0,1))+z['posterior'][j,x[1:]].sum(axis=(0,1,2))
            assert np.array_equal(counts,meta['calls'][j]) and counts.sum()==width*n*40
            loads.append(dict(world=w,**{k:v for k,v in g.items() if k!='loads'},**{'count'+str(i):a for i,a in enumerate(counts)}))
        for j,(name,x) in enumerate(zip(choices,hist[:,1:])):
            init=dict(world=w,arm=name,schedule=(name if name in DS else sched))
            old=np.stack([(x[:,c[c%16==i%16],1]==0).sum(1) for i in r])
            rare=x[:,r,1].T==1
            ok=rare&(old==0)
            tw=wait(ok)
            # Explicit check of count and first triple.
            if n>=3:
                tr=ok[:,:-2]&ok[:,1:-1]&ok[:,2:]
                assert np.array_equal(tw,np.where(tr.any(1),tr.argmax(1)+3,n+1))
            st=ok[:,-3:].all(1)
            loss=.975*x[:,c,3].mean(1)+.025*x[:,r,3].mean(1)
            stats.append(dict(init,wait=tw.mean(),ever=(tw<=n).mean(),early=(tw<=4).mean(),stable=st.mean(),
               final=rare[:,-1].mean(),old=x[-1,c,1].mean(),old_ce=x[-1,c,0].mean(),target_ce=x[-1,r,0].mean(),overall=loss[-1],
               false_early=((tw<=n)&~st).mean(),avg_wrong=old.mean(),wrong_end=old[:,-1].mean(),
               joint=ok[:,-1].mean(),target_only=wait(rare).mean(),not_done=(tw>n).sum(),mean_new_loss=x[:,r,0].mean(),mean_old_loss=x[:,c,0].mean()))
            for i,key in enumerate(r):
                cells.append(dict(init,cell=key,wait=tw[i],stable=int(st[i]),joint=int(ok[i,-1]),old_n=(c%16==key%16).sum(),
                     same_errors=old[i,-1],final=rare[i,-1].astype(int)))
            for epoch,row in enumerate(x):
                curves.append(dict(init,epoch=epoch+1,rare=row[r,1].mean(),old=row[c,1].mean(),joint=ok[:,epoch].mean(),rolling=ok[:,epoch-2:epoch+1].all(1).mean() if epoch>=2 else 0.,ever=(tw<=epoch+1).mean(),
                    wrong=old[:,epoch].mean(),target_ce=row[r,0].mean(),old_ce=row[c,0].mean(),overall=loss[epoch]))
            for route,y in [('native',x[-1]),('off',f['off'][j]),('default',f['default_route'][j])]:
                gates.append(dict(init,route=route,rare=y[r,1].mean(),old=y[c,1].mean(),target_ce=y[r,0].mean(),old_ce=y[c,0].mean(),
                     default_fraction=(y[r,2]==default[r%16]).mean(),overall=.975*y[c,3].mean()+.025*y[r,3].mean()))
    for key,vals in [('online',stats),('online_cells',cells),('online_curves',curves),('ablation',gates),('loads',loads),('metadata',metadata)]:store(dst,key,vals)
    return pd.DataFrame(stats)

def run(stage,at):
    src=ROOT/'e06'/stage/at
    dst=OUT/('e06_'+stage+'_'+at)
    dst.mkdir(parents=True,exist_ok=True)
    df=data(src,stage,dst)
    mean=df.groupby('arm').mean(numeric_only=True).drop(columns=['world']).reset_index()
    store(dst,'mean',mean)
    print(mean[['arm','wait','ever','stable','old','final','old_ce','overall']].round(4).to_string(index=False))
    rates=mean[mean.arm.isin(DS)][['arm','wait','old','early','ever']].copy()
    rates['eligible']=(rates.old>=.95)&(rates.early<=.80)&(rates.ever>=.2)
    rates['rate']=rates.arm.str[1:3].astype(int)/100
    rates['late']=rates.arm.str.endswith('late')
    store(dst,'rates',rates)
    decision=ROOT/'registry/e06-confirm-gate.json'
    if stage=='dev':
        choices=rates[rates.eligible].sort_values(['wait','rate','late'])
        main='D16' if choices.empty else str(choices.iloc[0].arm)
        immutable(decision,dict(ready=True,resolution=not choices.empty,schedule=main,report=rates.to_dict('records'),source=str(src),criterion='E06 section 9. Shared-only qualification on four development worlds.'))
        print('Choice',main)
    else:
        g=load(decision);main=g['schedule']
        assert df.loc[~df.arm.isin(DS),'schedule'].eq(main).all()
        gates=bool(g['resolution'] and rates.loc[rates.arm==main,'eligible'].iloc[0])
        main_out={k:contrast(df,a,b) for k,a,b in [('H11','Together','Apart'),('H12','Apart','Town'),('H13',main,'Town'),('H14',main,'TownBlind')]}
        controls={k:contrast(df,k,'Town') for k in checks}
        extra=[contrast(df,main,k) for k in df.arm.unique()]+[contrast(df,'Town',k) for k in DS]
        store(dst,'tests',[*main_out.values(),*controls.values(),*extra])
        result=dict(main=main,resolution=gates,primary=main_out,controls=controls,specific=bool(gates and main_out['H13']['forward'] and all(r['specific'] for r in controls.values())))
        immutable(dst/'decisions.json',result)
        for k,m in main_out.items():print(k,round(m['mean'],3),m['pos'],m['quality'],m['forward'])
        print('Resolution',gates,'Specific',result['specific'])
if __name__=='__main__':run(*sys.argv[1:])
