"""E09 preregistered comparison of group-level backward interventions."""
from measure import *
from score_updates import wait
ARMS=['Rand','Hit','Other','Full','Warm','Prob','Col','ColWarm','ColProb']
NAMES=['D22']+[k+str(i) for k in ARMS for i in range(1,4)]
RULES=['Native','Rotated']
METRICS=['wait','through','stable','final','old','old_ce','target_ce','overall','ever','target_only']
def check(z,k,w,n,b):
    """Reconstruct matching separately, using independent intersections and per-step counts."""
    m=z['mapping'];s=z['joint'][:n,:b]//4
    warm=np.zeros(192,bool);warm[np.unique(z['warm']//4)]=True
    assert warm.sum()==150 and not warm[s[:,:,0]].any() and warm[s[:,:,1:]].all()
    stop=k['stopped'];pr=k['prob'];mag=k['magnitude']
    assert (pr>=0).all() and (pr<=1).all() and (mag>=0).all()
    assert pr.shape==stop.shape==mag.shape==(27,n,b,40)
    cut=np.zeros_like(stop)
    cut[12:15]=cut[21:24]=warm[s]
    cut[15:18]=pr[15:18]>=np.float32(.9)
    cut[24:27]=pr[24:27]>=np.float32(.9)
    assert (m[:18].reshape(6,3,192)==z['groups'][None,4:7]).all()
    assert (m[18:].reshape(3,3,192)==z['groups'][None,1:4]).all()
    assert (k['start']==np.eye(12)[m]).all() and (k['final']==k['start']).all()
    controls=[]
    for i in range(3):
        g=m[i]
        for group in range(12):
            members=np.flatnonzero(g==group)
            assert len(members)==16
            old=members[warm[members]];fresh=members[~warm[members]]
            flag=np.zeros(192,bool);flag[old]=np.isin(old%16,fresh%16)
            normal=s[:,:,1:].reshape(-1,13)
            present=g[normal]==group
            a=present&flag[normal];d=present&~flag[normal]
            limit=np.minimum(a.sum(1),d.sum(1))[:,None]
            ka=a&(a.cumsum(1)<=limit);kd=d&(d.cumsum(1)<=limit)
            assert np.array_equal(ka.sum(1),kd.sum(1))
            for step,q in [(3,ka),(6,kd),(9,a)]:
                cut[step+i,:,:,1:]|=q.reshape(n,b,39)
            selected=np.bincount(normal[ka],minlength=192)
            for t in fresh:
                peers=old[old%16==t%16]
                other=fresh[(fresh!=t)&(fresh%16==t%16)]
                number=selected[peers].sum()
                controls.append(dict(world=w,draw=i+1,group=group,cell=t,old=len(peers),rare=len(other),
                    relevant=number,eligible=len(peers)>0 and len(other)==0))
    assert (stop==cut).all()
    assert np.array_equal(np.stack([np.bincount(g[s].ravel(),minlength=12) for g in m]),k['counts'])
    return pd.DataFrame(controls)
def score(at):
    smoke=at=='smoke'
    if smoke:
        src=ROOT/'local-engineering/sm09a'
        dest=ROOT/'local-engineering/score-sm09a'
    else:
        src=ROOT/'e09/confirm'/at;verified(src)
        dest=OUT/f'e09_confirm_{at}'
    dest.mkdir(exist_ok=True)
    n,b=(2,4) if smoke else (64,42)
    seeds=[2027010100] if smoke else list(range(2027010101,2027010113))
    rows=[];cells=[];raw=[];dose=[];checks=[];curves=[]
    for w in seeds:
        wd=src/('smoke' if smoke else 'confirm')/str(w)
        meta=load(wd/'warm/warm.json');assert meta['scores']['unseen_old_acc']>=.95 and meta['scores']['unseen_acc']<=.05
        path=ROOT/'inputs/e09_confirm'/f'{w}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==load(path.parent/'manifest.json')[path.name]
        with np.load(path) as f:z=dict(f)
        bank=z['bank'];seq=z['joint'][:n,:b]//4
        assert np.array_equal(np.sort(bank[0,:,3,12].reshape(12,16),0),np.sort(bank[1,:,3,12].reshape(12,16),0))
        assert np.array_equal(np.delete(bank[0],12,2),np.delete(bank[1],12,2))
        for vi,rule in enumerate(RULES):
            d=wd/rule;k=load(d/'completed.json')
            assert k['arms']==NAMES and k['tokens']==n*b*560 and k['updates']==n*b*4
            with np.load(d/'measure.npz') as f:data=dict(f)
            assert all(np.isfinite(x).all() for x in data.values())
            assert np.allclose(data['train_lr'].reshape(28,-1,4),.22*np.array([1/13,1,1,1]),atol=1e-8)
            assert data['train_ce'].shape==(28,n*b*4)
            r=data['rare'];c=data['reg'];gold=bank[vi,:,3,12]
            assert np.array_equal(np.sort(r),np.flatnonzero(~z['seen'])) and np.array_equal(np.sort(c),np.flatnonzero(z['seen']))
            assert (bank[0,c]==bank[1,c]).all()
            points=check(z,data,w,n,b)
            if vi==0:rows.append(points)
            else:pd.testing.assert_frame_equal(rows[-1],points)
            a=data['history']
            assert a.shape==(28,n+1,192,4) and np.array_equal(a[...,2]==gold,a[...,1])
            assert (a[:,0,:,2]==a[0:1,0,:,2]).all()
            if vi==0:initial=a[0,0,:,2]
            else:assert np.array_equal(a[0,0,:,2],initial)
            # Use vocabulary lookup rather than token ID arithmetic for a non-contiguous word list.
            base=np.array([gold[c[c%16==j][0]] for j in range(16)])
            assert (gold[c]==base[c%16]).all() and len(set(base))==16 and (gold[r]!=base[r%16]).all()
            offsets=(np.argmax(bank[1,:,3,12,None]==base[None],1)-np.arange(192))%16
            bits=points[points.eligible]
            checks.append(dict(world=w,rule=rule,changed=int((bank[0,:,3,12]!=bank[1,:,3,12]).sum()),
                       uniform=sum(len(set(offsets[r[r//16==j]]))==1 for j in range(12)),n=len(bits),
                       min_hit=int(bits.relevant.min()),eligible=bool(len(bits) and bits.relevant.min()>0),
                       loss=data['train_ce'].mean(),tokens=k['tokens'],peak=k['peak_bytes'],sec=k['elapsed']))
            for j,arm in enumerate(NAMES):
                policy,draw=(arm[:-1],int(arm[-1])) if j else ('D22',0)
                keys=dict(world=w,rule=rule,arm=arm,policy=policy,draw=draw)
                x=a[j,1:];rare=x[:,r,1].T.astype(bool)
                miss=np.stack([(1-x[:,c[c%16==h%16],1]).sum(1) for h in r]).astype(int)
                ok=rare&(miss==0)
                first=wait(ok);thru=np.minimum(n+1,(~ok*np.arange(1,n+1)).max(1)+3)
                stable=thru<=n
                if not smoke:assert np.array_equal(stable,ok[:,-3:].all(1))
                full=x[:,c,3].mean(1)*.975+x[:,r,3].mean(1)*.025
                record=dict(keys,wait=first.mean(),through=thru.mean(),stable=stable.mean(),final=rare[:,-1].mean(),
                    old=x[-1,c,1].mean(),old_ce=x[-1,c,0].mean(),target_ce=x[-1,r,0].mean(),overall=full[-1],
                    ever=(first<=n).mean(),target_only=wait(rare).mean())
                raw.append(record)
                relevant=set(points.loc[(points.draw==draw)&points.eligible,'cell']) if draw and not policy.startswith('Col') else set()
                for i,h in enumerate(r):
                    cells.append(dict(keys,cell=h,answer=gold[h],eligible=h in relevant,wait=first[i],through=thru[i],stable=stable[i]*1,
                                 final=rare[i,-1]*1,old_errors=miss[i,-1],ever=(first[i]<=n)*1))
                for i in range(n):
                    curves.append(dict(keys,epoch=i+1,old=x[i,c,1].mean(),rare=rare[:,i].mean(),joint=ok[:,i].mean(),
                                passed=(first<=i+1).mean(),overall=full[i]))
                if j:
                    q=data['stopped'][j-1];size=data['magnitude'][j-1]
                    for kind,sl in [('old',slice(1,None)),('rare',slice(0,1))]:
                        u=q[:,:,sl];v=size[:,:,sl]
                        dose.append(dict(keys,kind=kind,n=u.size,cut=u.sum(),rate=u.mean(),removed=v[u].astype(float).sum(),
                            possible=v.astype(float).sum(),avg_prob=data['prob'][j-1,:,:,sl].mean()))
    record=store(dest,'raw',raw)
    item=store(dest,'cells',cells)
    controls=store(dest,'matching',pd.concat(rows,ignore_index=True))
    expo=store(dest,'dose',dose)
    qc=store(dest,'checks',checks)
    store(dest,'curve',curves)
    assert len(item)==len(seeds)*2*28*42
    by=store(dest,'worlds',record.groupby(['world','rule','policy'],as_index=False)[METRICS].mean())
    keep=store(dest,'affected',item[item.eligible].groupby(['world','rule','policy'],as_index=False)[['wait','stable','through','final']].mean())
    if smoke:return print('Engineering only. Mask audit and all history checks passed.',len(item))
    paired=expo[expo.policy.isin(['Hit','Other'])].pivot(index=['world','rule','draw','kind'],columns='policy',values='cut')
    assert (paired.Hit==paired.Other).all() and paired.Hit.sum()>0
    assert len(keep)==12*2*6 and len(controls)==12*3*42
    valid=bool(((qc.changed>=20)&(qc.uniform<=4)).sum()>=20)
    tests=[]
    for rule in RULES:
        idx=by[by.rule==rule].set_index(['policy','world']).sort_index()
        sub=keep[keep.rule==rule].set_index(['policy','world']).sort_index()
        for h,ref,method in [('H54','Other','Hit'),('H55','Rand','Warm'),('H56','Rand','Prob'),('H57','Rand','Col'),('H58','Rand','Warm')]:
            delta=(sub if h=='H54' else idx).loc[ref].wait-(sub if h=='H54' else idx).loc[method].wait
            if h=='H58':delta=delta-(idx.loc['Col'].wait-idx.loc['ColWarm'].wait)
            v=delta.to_numpy();assert np.isfinite(v).all() and len(v)==12
            lo,hi=np.quantile(np.random.default_rng(121654).choice(v,(20000,12)).mean(1),[.05/20,1-.05/20])
            row=dict(rule=rule,name=h,ref=ref,method=method,pos=(v>0).sum(),neg=(v<0).sum(),mean=v.mean(),low=lo,high=hi,
                     interaction=h=='H58',selected=h=='H54',check_quality=h in ['H55','H56','H57'])
            # H58 is a difference of differences. All metric columns also report that interaction.
            for key in METRICS:row[key]=(idx.loc[method][key]-idx.loc[ref][key]).mean()
            if h=='H58':
                for key in METRICS:row[key]-=(idx.loc['ColWarm'][key]-idx.loc['Col'][key]).mean()
            for sign,label in [(1,'forward'),(-1,'reverse')]:
                ok=max(sign*row[k] for k in ['old_ce','overall'])<=.01 and min(sign*row[k] for k in ['old','stable','final'])>=-.01
                row[label+'_quality']=ok
                good=sign*v.mean()>=2 and (sign*v>0).sum()>=10 and (lo>0 if sign>0 else hi<0)
                if h=='H54':good=good and bool(qc.eligible.all())
                row[label]=good and (ok or not row['check_quality'])
            tests.append(row)
    t=store(dest,'tests',tests)
    immutable(dest/'decisions.json',dict(altered=valid,match=bool(qc.eligible.all()),
        cross={h:bool(v.forward.all() and valid) for h,v in t.groupby('name')}))
    print(t[['rule','name','mean','low','high','pos','forward','forward_quality']].round(3).to_string(index=False))
if __name__=='__main__':score(sys.argv[1])
