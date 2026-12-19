"""P0/P1 paired transfer. Technical gate never selects arms on their outcome."""
from measure import *
arms=['J','P','C','Zero','I4','IU','IR','IK','IKshift']
def score(stage,at):
    dst=OUT/f'e12_{stage}_{at}'
    rt=ROOT/'e12'/stage/at/stage
    a=pd.read_csv(dst/'raw.csv')
    a=a[(a.step==8192)&(a.subset=='full')]
    report=[]
    for w in sorted(rt.iterdir()):
        if not w.is_dir():continue
        name=int(w.name)
        assert set(arms)=={p.name for p in w.iterdir() if p.is_dir()}
        runs={k:load(w/k/'done.json') for k in arms}
        assert len({runs[k]['initial'] for k in arms[:5]})==1
        assert len({runs[k]['digest'] for k in arms[4:]})==1
        for panel in ['regular','rare']:
            for grouping in (arms[:4],arms[4:]):
                h=[]
                for arm in grouping:
                    x=np.load(w/arm/(panel+'_8192.npz'))
                    h.append(hashlib.sha256(b''.join(x[k].tobytes() for k in ('gold','target','table','branch','obj','records','branchpos','objpos'))).hexdigest())
                assert len(set(h))==1
                report.append(dict(world=name,panel=panel,reference=grouping[0],n_arms=len(h),panel_sha=h[0]))
    store(dst,'audits',report)
    def get(panel,arm):
        return a[(a.arm==arm)&(a.panel==panel)].sort_values('world').set_index('world')
    n=len(get('rare','J'))
    assert n=={'dev':4,'confirm':12}[stage]
    def ratearm(k):return get('regular',k).acc>=.70
    def contrast(h,panel,metric,treatment,ref,primary=True):
        t=get(panel,treatment)[metric]
        b=get(panel,ref)[metric]
        diff=(t-b)*100
        u=bootstrap(diff,121620)
        ids=np.random.default_rng(121620).integers(n,size=(20000,n))
        lo,hi=np.quantile(diff.to_numpy()[ids].mean(1),[.05/12,1-.05/12])
        u.update(low=lo,high=hi)
        u.update(positive=bool(n==12 and lo>0 and u['pos']>=10 and u['mean']>=5),negative=bool(n==12 and hi<0 and u['neg']>=10 and u['mean']<=-5))
        return dict(hypothesis=h,primary=primary,panel=panel,metric=metric,treatment=treatment,reference=ref,value=t.mean(),baseline=b.mean(),**u)
    q=[
        contrast('H7','rare','branch','P','C'),
        contrast('H8','rare','branch','Zero','J'),
        contrast('H8','rare','item','Zero','J'),
        contrast('H9','regular','item','IU','I4'),
        contrast('H10','regular','item','IK','I4'),
        contrast('H10','regular','item','IK','IKshift'),
        contrast('H7','rare','branch','P','J',False),
        contrast('H7','rare','branch','C','J',False),
        contrast('H9','regular','item','IR','I4',False),
        contrast('H8','regular','acc','Zero','J',False),
        contrast('H8','rare','acc','Zero','J',False)]
    ps=store(dst,'estimates',q)
    status={a:int(ratearm(a).sum()) for a in arms}
    jz=int((ratearm('J')&ratearm('Zero')).sum())
    criteria=dict(n=n,reg_count=status,common_JZ=jz,power_J=status['J']>0,power_I=bool((get('regular','I4').acc<1).any()),
        H7_support=q[0]['positive'] and min(status['P'],status['C'])>=10,
        H7_not_worse_than_J=q[6]['mean']>=-2,
        H8_close=jz>=10 and min(q[1]['low'],q[2]['low'])>-5 and min(q[1]['value'],q[2]['value'])>=.50,
        H9_support=q[3]['positive'],H10_support=q[4]['positive'] and q[5]['positive'])
    immutable(dst/'decisions.json',criteria)
    print(ps[['hypothesis','metric','treatment','reference','mean','pos','low','high']].round(3).to_string(index=False));print(criteria)
    if stage=='dev':
        immutable(ROOT/'registry/e12-confirm-gate.json',dict(ready=True,arms=arms,technical='all models and counters complete, checks passed, no outcome selection',source=str(rt),development_diagnostic_J=not criteria['power_J'],development_diagnostic_I=not criteria['power_I']))
if __name__=='__main__':score(*sys.argv[1:])
