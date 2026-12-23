from measure import *
res=[]
for panel in ['main','hold']:
    a=dict(np.load(O/(panel+'_align.npz')));raw=dict(np.load(O/(panel+'_raw.npz')))
    k=np.load(O/(panel+'_geo.npz'))['anchorK9'].mean(1)
    assert all(z.shape==raw['ref'].shape and np.isfinite(z).all() for z in a.values())
    for key in ['K7','K9star']:
        for mode,idx in [('all',np.arange(len(k))),('low',np.argsort(k)[:len(k)//4])]:
            bt=boots(len(idx))
            for metric,pre in [('nll',''),('kl','kl_')]:
                z={name:a[pre+key+'_'+name][idx].mean(1,dtype=float) for name in ['base','wrong','fixV0','fixF','fixBoth']}
                base=raw['ref'][idx].mean(1,dtype=float) if metric=='nll' else 0
                contrasts={'base':z['base']-base,'wrong-base':z['wrong']-z['base'],'fixV0-base':z['fixV0']-z['base'],'fixF-base':z['fixF']-z['base'],'fixV0-fixF':z['fixV0']-z['fixF'],'both-base':z['fixBoth']-z['base']}
                for label,x in contrasts.items():
                    e,l,h=ci(x,bt)
                    res.append(dict(panel=panel,group=mode,key=key,article_count=len(idx),targets=len(idx)*32,k_overlap=k[idx].mean(),metric=metric,comparison=label,estimate=e,lo=l,hi=h))
                    if metric=='nll' and label in ('wrong-base','fixV0-base','fixF-base','fixV0-fixF'):print(panel,mode,key,label,*np.round([e,l,h],6))
write('align',res)
