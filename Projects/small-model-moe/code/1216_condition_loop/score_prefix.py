"""E08. Only world is a resampling unit. Reconstruct first and lasting hits from raw next-token decisions."""
from measure import *
from score_updates import wait
RULES=['Native','Rotated']
DENSE=['D16','D22','D28','D34']
FIX=['Town','Col1','Col2','Col3','Rand1','Rand2','Rand3','Stack','TownRandom','Half']
GATE=['C1','C01','F1','F01']
LABELS=DENSE+FIX+GATE
PAIRS=[('H40','D22','Town'),('H41','Rand','Col'),('H42','Col','Town'),('H43','TownRandom','Town')]
def estimate(arm,pair,valid):
    name,ref,test=pair
    a,b=[arm[arm.arm==x].set_index('world').sort_index() for x in (ref,test)]
    assert a.index.equals(b.index) and not a.index.has_duplicates
    v=(a.wait-b.wait).values
    boot=np.random.default_rng(121640).choice(v,(20000,len(v))).mean(1)
    lo,hi=np.quantile(boot,[.05/16,1-.05/16])
    z=dict(name=name,reference=ref,test=test,n=len(v),mean=v.mean(),pos=int((v>0).sum()),neg=int((v<0).sum()),
           low=lo,high=hi,valid=valid,through=(a.through-b.through).mean())
    for k in ['stable','old','final','ever','old_ce','overall']:
        z[k]=(b[k]-a[k]).mean()
    for sign,side in [(1,'forward'),(-1,'reverse')]:
        ok=min(sign*z[k] for k in ['stable','old','final'])>=-.01 and max(sign*z[k] for k in ['old_ce','overall'])<=.01
        z[side+'_quality']=bool(ok)
        z[side]=bool(valid and len(v)==12 and ok and sign*v.mean()>=2 and (sign*v>0).sum()>=10 and (lo>0 if sign==1 else hi<0))
    return z
def groups(g,r,t):
    '''Counts for fixed groups or the top two at the final held-out pass.'''
    def pairs(idx):
        i,j=np.triu_indices(len(idx),1)
        a,b=idx[i],idx[j]
        same=a%16==b%16
        over=(g[a]*g[b]).sum(1)
        return int((same&(over>0)).sum()),int((same&(over>0)&(t[a]!=t[b])).sum()),float(over[same].sum())
    allpair,allbad,w_all=pairs(np.arange(192))
    rp,rb,w_rare=pairs(r)
    return dict(pairs=allpair,conflicts=allbad,rare_pairs=rp,rare_conflicts=rb,
                dot_all=w_all,dot_rare=w_rare,keys_active=int((g.sum(0)>0).sum()),
                rare_active=int((g[r].sum(0)>0).sum()),keys_max=g.sum(0).max(),rare_max=g[r].sum(0).max())
def observations(src,stage,dst):
    smoke=stage=='smoke'
    if not smoke:verified(src)
    rs=[];ms=[];cs=[];ps=[];ts=[];gs=[]
    worlds=sorted(x for x in (src/stage).iterdir() if x.is_dir())
    assert [int(k.name) for k in worlds]==([2026123100] if smoke else list(range(2026123101,2026123113)))
    for wd in worlds:
        w=int(wd.name)
        path=ROOT/'inputs/e08_confirm'/f'{w}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==load(path.parent/'manifest.json')[path.name]
        z=np.load(path);bank=z['bank'];g=z['groups'];seq=z['joint']
        au=load(path.with_suffix('.json'))['audit']
        assert au['group_hash']==hashlib.sha256(g.tobytes()).hexdigest()
        assert np.array_equal(np.delete(bank[0],12,2),np.delete(bank[1],12,2))
        assert np.array_equal(np.sort(bank[0,:,:,12].reshape(12,16,4),0),np.sort(bank[1,:,:,12].reshape(12,16,4),0))
        assert (bank[0,:,3,12]!=bank[1,:,3,12]).sum()==au['changed']
        assert np.all(seq%4<3) and all(np.bincount(r).tolist()==[16]*12 for r in g)
        warm=load(wd/'warm/warm.json')['scores']
        assert warm['unseen_old_acc']>=.95 and warm['unseen_acc']<=.05
        for vi,rule in enumerate(RULES):
            d=wd/rule;meta=load(d/'completed.json');f=np.load(d/'measure.npz')
            a=f['history'];r=f['rare'];c=f['reg'];truth=bank[vi,:,3,12]
            assert len(r)==42 and len(c)==150 and np.array_equal(np.sort(np.r_[r,c]),np.arange(192))
            assert np.array_equal(bank[0,c],bank[1,c]) and np.array_equal(np.sort(seq[:,:,0]//4,1),np.tile(np.sort(r),(64,1)))
            assert np.isin(seq[:,:,1:]//4,c).all()
            assert (truth[c]==truth[[c[c%16==i%16][0] for i in c]]).all()
            assert (truth[r]!=truth[[c[c%16==i%16][0] for i in r]]).all()
            assert meta['version']==rule and meta['arms']==LABELS
            n,width=(2,4) if smoke else (64,42)
            assert meta['updates']==n*width*4 and meta['targets_per_arm']==n*width*560
            assert a.shape==(18,n+1,192,4) and f['train_lr'].shape==f['train_ce'].shape==(18,n*width*4)
            for k,v in f.items():assert np.isfinite(v).all(),k
            for t in [a,f['off'],f['shift']]:
                assert np.array_equal((t[...,2]==truth).astype(float),t[...,1])
            assert np.all(a[:,0,:,2]==a[0,0,:,2]) and np.allclose(a[:,0,:,0],a[0,0,:,0],atol=1e-5)
            if vi==0:initial=a[0,0,:,2].copy();base=f['start'].copy()
            else:assert np.array_equal(initial,a[0,0,:,2]) and np.array_equal(base,f['start'])
            for key in ['off','shift']:assert np.array_equal(f[key][:4,:,2],a[:4,-1,:,2])
            assert f['counts'].shape==(14,12) and np.allclose(f['counts'].sum(1),n*width*40,rtol=1.e-6)
            for p in [f['start'],f['final']]:
                assert p.shape==(14,192,12) and np.allclose(p.sum(2),1.,rtol=1.e-6) and (p>=0).all()
                assert np.array_equal(p[:10],np.eye(12)[g])
                assert ((p[10:]>0).sum(2)<=2).all()
            ms.append(dict(world=w,rule=rule,n=n,old=warm['unseen_old_acc'],rare=warm['unseen_acc'],changed=au['changed'],
              offset=au[rule.lower()],params=meta['params'],tokens=meta['tokens'],updates=meta['updates'],elapsed=meta['elapsed'],peak=meta['peak_bytes']))
            for j,arm in enumerate(LABELS):
                flds=dict(world=w,rule=rule,arm=arm)
                rate=int(arm[1:])/100 if arm in DENSE else .22
                assert np.allclose(f['train_lr'][j].reshape(-1,4),rate*np.array([1/13,1,1,1]),rtol=1e-6,atol=1.e-9)
                if j>=4:
                    i=j-4;calls=f['counts'][i]
                    if arm in FIX:
                        actual=np.bincount(g[i,seq[:n,:width]//4].ravel(),minlength=12)
                        assert np.array_equal(actual,calls)
                    start=f['start'][i];end=f['final'][i];ch=f['gate_change'][i-10] if arm in GATE else 0.
                    obs=groups(end,r,truth)
                    if arm.startswith('Col') or arm.startswith('Town'):assert obs['pairs']==0
                    gs.append(dict(flds,**obs,change=ch,top1_switch=(start.argmax(1)!=end.argmax(1)).mean(),
                           effective=1/np.square(calls/calls.sum()).sum(),max_share=calls.max()/calls.sum(),min_share=calls.min()/calls.sum(),
                           **{'count'+str(b):q for b,q in enumerate(calls)}))
                x=a[j,1:]
                rare=x[:,r,1].T.astype(bool)
                errs=np.stack([(1-x[:,c[c%16==k%16],1]).sum(1) for k in r]).astype(int)
                ok=rare&(errs==0)
                first=wait(ok)
                last=(~ok*np.arange(1,n+1)).max(1)
                thru=np.minimum(n+1,last+3)
                stable=(thru<=n)
                if n>=3:
                    trip=ok[:,:-2]&ok[:,1:-1]&ok[:,2:]
                    assert np.array_equal(first,np.where(trip.any(1),trip.argmax(1)+3,n+1))
                    assert np.array_equal(stable,trip[:,-1])
                assert (thru>=first).all()
                loss=.975*x[:,c,3].mean(1)+.025*x[:,r,3].mean(1)
                rs.append(dict(flds,wait=first.mean(),through=thru.mean(),early=(first<=4).mean(),ever=(first<=n).mean(),stable=stable.mean(),
                    old=x[-1,c,1].mean(),old_ce=x[-1,c,0].mean(),final=rare[:,-1].mean(),target_ce=x[-1,r,0].mean(),overall=loss[-1],
                    first_only=((first<=n)&~stable).mean(),joint=ok[:,-1].mean(),avg_errors=errs.mean(),target_only=wait(rare).mean()))
                for i,k in enumerate(r):
                    cs.append(dict(flds,cell=k,answer=truth[k],wait=first[i],through=thru[i],last_failure=last[i],old_n=(c%16==k%16).sum(),
                        stable=int(stable[i]),final=int(rare[i,-1]),same_errors=errs[i,-1]))
                for epoch,y in enumerate(x):
                    ts.append(dict(flds,epoch=epoch+1,old=y[c,1].mean(),rare=y[r,1].mean(),joint=ok[:,epoch].mean(),
                        rolling=ok[:,epoch-2:epoch+1].all(1).mean() if epoch>=2 else 0.,ever=(first<=epoch+1).mean(),overall=loss[epoch]))
                for kind,y in [('normal',x[-1]),('off',f['off'][j]),('shift',f['shift'][j])]:
                    ps.append(dict(flds,kind=kind,old=y[c,1].mean(),rare=y[r,1].mean(),old_ce=y[c,0].mean(),target_ce=y[r,0].mean(),
                        overall=.975*y[c,3].mean()+.025*y[r,3].mean()))
    for name,rows in [('raw',rs),('meta',ms),('cells',cs),('curves',ts),('ablation',ps),('gates',gs)]:
        store(dst,name,rows)
    return pd.DataFrame(rs),pd.DataFrame(ms)
def reduce_three(df):
    a=df.copy();a['arm']=a.arm.str.replace(r'^(Col|Rand)[123]$',r'\1',regex=True)
    k=['rule','world','arm']
    assert a.groupby(k).size().reset_index(name='n').eval("n in [1,3]").all()
    return a.groupby(k).mean(numeric_only=True).reset_index()
def run(at,seed=None):
    smoke=at=='smoke'
    src=ROOT/'local-engineering'/seed if smoke else ROOT/'e08'/'confirm'/at
    dst=ROOT/'local-engineering'/('score-'+seed) if smoke else OUT/f'e08_confirm_{at}'
    dst.mkdir(exist_ok=True)
    frame,meta=observations(src,'smoke' if smoke else 'confirm',dst)
    df=store(dst,'worlds',reduce_three(frame))
    audit=meta[meta.rule=='Rotated'];q=int(((audit.changed>=20)&(audit.offset<=4)).sum())
    out={'rule_changes':q,'adequate':q>=10,'rules':{}}
    contrast=[];extra=[]
    for rule in RULES:
        s=df[df.rule==rule];ref=s[s.arm=='D22'].mean(numeric_only=True)
        ok=bool(not smoke and ref.old>=.95 and ref.early<=.5 and ref.ever>=.2)
        effects=[estimate(s,p,ok) for p in PAIRS]
        contrast.extend([dict(rule=rule,**e) for e in effects])
        out['rules'][rule]=dict(valid=ok,**{e['name']:e for e in effects})
        for other in ['D16','D22','D28','D34','Half','Stack','Col','Rand','TownRandom']+GATE:
            extra.append(dict(rule=rule,**estimate(s,('sensitivity',other,'Town'),ok)))
    out['across']={p[0]:all(out['rules'][r][p[0]]['forward'] for r in RULES) and q>=10 for p in PAIRS}
    store(dst,'tests',contrast);store(dst,'extras',extra)
    immutable(dst/'decisions.json',out)
    print('Two rules | n worlds',len(audit),'| joint support',out['across'])
    print(pd.DataFrame(contrast)[['name','rule','mean','pos','low','high','forward_quality','forward','reverse']].round(4).to_string(index=False))
if __name__=='__main__':run(*sys.argv[1:])
