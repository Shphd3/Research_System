"""E15 independent validation of a record intervention discovered in E13."""
from measure import *
from score_loop import bench
from score_cross import summarize
from score_rounds import unpack
ARMS=['J','Rec','Pad','Row','ZeroRec','ZeroRow']
def metric(v,label,kind='lift'):
    a=np.asarray(v,dtype=float)
    assert np.isfinite(a).all() and len(a)==12
    lo,hi=np.quantile(np.random.default_rng(121644).choice(a,(20000,len(a))).mean(1),[.05/18,1-.05/18])
    pos=int((a>0).sum());neg=int((a<0).sum())
    return dict(name=label,kind=kind,mean=a.mean(),n=len(a),low=lo,high=hi,pos=pos,neg=neg,zero=12-pos-neg,
        positive=bool(pos>=10 and a.mean()>=5 and lo>0),negative=bool(neg>=10 and a.mean()<=-5 and hi<0),retained=bool(lo>-5))
def crossread(src,dst,quick=False):
    vals=[];scores=[];parts=[];tallies=[];guards=[];audits=[]
    for w in sorted(src.iterdir()):
        if not w.is_dir():continue
        seed=int(w.name)
        assert sorted([p.name for p in w.iterdir() if p.is_dir()])==sorted(ARMS)
        infos={k:load(w/k/'done.json') for k in ARMS}
        assert len({p['initial'] for p in infos.values()})==1
        assert len({p['parameters'] for p in infos.values()})==1 and infos['J']['parameters']==92256
        assert len({p['digest'] for k,p in infos.items() if not k.startswith('Zero')})==1
        assert infos['ZeroRec']['digest']==infos['ZeroRow']['digest']!=infos['J']['digest']
        for name in (['rare_smoke'] if quick else ['rare_8192','regular_8192','rare_1024','regular_1024']):
            keys=[]
            for arm in ARMS:
                with np.load(w/arm/(name+'.npz')) as f:
                    keys.append(hashlib.sha256(b''.join(f[k].tobytes() for k in ['gold','table','target','records','obj','branch','branchpos','objpos'])).hexdigest())
                    n=len(f['gold'])
                    if arm=='Rec' and name in ('rare_8192','rare_smoke'):native=f['pred'].copy()
            assert len(set(keys))==1
            audits.append(dict(world=seed,panel=name,n=n,models=len(keys),sha=keys[0],initial=infos['J']['initial']))
        d=w/'Rec'
        a,b=summarize(d,seed)
        # Compare the unmodified native path against the round intervention in
        # the same 256-question batches. Retain the independent 384-question
        # training evaluation and inspect every cross-batch near tie.
        with np.load(d/'crossed.npz') as test, np.load(d/'rounds.npz') as replay, np.load(d/('rare_smoke.npz' if quick else 'rare_8192.npz')) as held:
            pred=test['native']
            assert np.array_equal(test['gold'],held['gold']) and np.array_equal(test['gold'],replay['gold'])
            assert np.array_equal(held['table'],replay['table'])
            assert all(np.array_equal(replay[k+'_old'],pred) for k in replay['kinds'])
            assert np.array_equal(held['pred'],native)
            for j in np.flatnonzero(native!=pred):
                i1,i2=int(native[j]),int(pred[j]);assert min(i1,i2)>=55
                gap=float(held['logits'][j,i1-55]-held['logits'][j,i2-55])
                assert 0<=gap<1e-4,(seed,j,gap)
                print('retained cross-batch discrepancy',seed,j,i1,i2,gap)
        c,raw,paths=unpack(d,seed,quick)
        assert c['argmax_mismatch']==0
        vals.extend(a);scores.append(b);guards.append(c);parts.extend(paths);tallies.extend(raw)
    tables=[('matching',audits),('endpoints',guards),('rounds',tallies),('paths',parts),('crossed',vals),('checks',scores)]
    for k,r in tables:store(dst,k,r)
    print('checked',len(scores),'seeds',len(vals),'interventions')
    return pd.DataFrame(scores)
def run(at):
    if at=='smoke':
        dst=ROOT/'local-engineering/score-sm15a';dst.mkdir(exist_ok=True)
        crossread(ROOT/'local-engineering/sm15a/smoke',dst,True)
        return
    src=ROOT/'e15'/'confirm'/at
    dst=OUT/f'e15_confirm_{at}';dst.mkdir(exist_ok=True)
    df=bench(src,'confirm',dst,'e15')
    obs=crossread(src/'confirm',dst)
    assert list(obs.world)==list(range(82401,82413))
    u=df[df.subset=='full'].copy();u['paired']=(u.branch+u['item'])/2.
    a=store(dst,'read',u[['world','arm','step','panel','n','branch_n','acc','branch','item','paired','fit','evidence','row2','row4','nll']])
    end=a[a.step==8192]
    works=(end.pivot(index='world',columns=['arm','panel'],values='acc')>=.7)
    ev=end[end.panel=='rare'].set_index(['arm','world']).sort_index()
    def qualified(arm):
        return works[arm].all(1)
    def scale(arm):
        return bool(ev.loc[arm][['branch','item']].mean().min()>=.50)
    access={arm:dict(ready=int(qualified(arm).sum()),switch=scale(arm),
        overlap=int((qualified(arm)&qualified('Rec')).sum())) for arm in ARMS}
    allowed=access['Rec']['ready']>=10 and scale('Rec')
    out={'access':access,'ready':allowed}
    results=[]
    for tag,k in [('H44','J'),('H45','Pad')]:
        v=metric(100*(ev.loc['Rec'].paired-ev.loc[k].paired),tag)
        results.append(v);out[tag]=bool(allowed and v['positive'])
    for tag,k in [('H46','ZeroRec'),('H47','Row')]:
        ok=allowed and access[k]['overlap']>=10 and scale(k)
        for f in ['branch','item']:
            v=metric(100*(ev.loc[k][f]-ev.loc['Rec'][f]),tag+'_'+f,'retention')
            ok=ok and v['retained'];results.append(v)
        out[tag]=bool(ok)
    access['cross']=int(obs.eligible.sum())
    passed=allowed and access['cross']>=10 and min(obs[k].mean() for k in ['diag01','diag10','cancel'])>=.70
    for k,tag in [('H24','address'),('H25','content'),('H26','crossed')]:
        v=metric(obs[k],'H48_'+tag)
        results.append(v);passed=passed and v['positive']
    out['H48']=bool(passed)
    table=store(dst,'tests',results)
    assert len(table)==9
    immutable(dst/'decisions.json',out)
    print(table[['name','mean','low','high','pos','neg']].round(4).to_string(index=False))
    print(out)
if __name__=='__main__':run(sys.argv[1])
