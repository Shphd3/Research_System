"""Derived E05–E09 tables. Read fixed data only, with no forward passes or sampling."""
from pathlib import Path
import os, hashlib, json
import numpy as np
import pandas as pd
sysroot=Path(__file__).resolve().parents[4]
b=Path(os.environ.get("V5_RUNS","/data/250010109/MoE_Router/experiments/1214_v5_bridge"))
dest=sysroot/'daily_research_reports/1214/meeting_report/sgd'
w=dest.parent/'v5/data'
dest.mkdir(exist_ok=True)
sources={}
def sha(p):
    u=hashlib.sha256(p.read_bytes()).hexdigest()
    sources[str(p)]=u
    return u
def js(p):
    sha(p)
    return json.loads(p.read_text())
def table(n):
    p=w/(n+'.csv')
    sha(p)
    return pd.read_csv(p)
def output(n,t):
    t=pd.DataFrame(t)
    t.to_csv(dest/(n+'.csv'),index=False,float_format='%.12g')
    return t
def gradient():
    # E06 is stratified. Compare exactly the same fixed examples, not i.i.d. draws.
    start=b/'static2/qwen06'
    checks=js(start/'complete.json')['files']
    for f in ['rows.jsonl','L19/grams.npz']: assert sha(start/f)==checks[f]
    rs=[json.loads(s) for s in (start/'rows.jsonl').read_text().splitlines()]
    db=js(b/'matchFit1/index.json')
    assert db['layer']==19 and db['model']==js(start/'setup.json')['spec'] and db['model']['asset']=='model_qwen3_0p6b_base_official_a5'
    for i,r in enumerate(db['samples'][:704]):
        assert all(r[k]==rs[i][k] for k in ('line','fact','group','order','kind'))
        assert r['rel']==rs[i]['stratum'] and not rs[i]['changed']
    t=np.array(db['arrays']['train'])
    c=np.array(db['arrays']['common'])
    assert t.shape==(4,28) and c.shape==(128,)
    assert all(rs[i]['kind']=='copy' and rs[i]['split']=='common_fit' for i in c)
    assert all(rs[i]['kind']=='qa' and rs[i]['split']=='tail_fit' for i in t.ravel())
    for key in ['page','otherpage','fact','group']: assert not ({rs[i][key] for i in t.ravel()} & {rs[i][key] for i in c})
    assert set(rs[i]['stratum'] for i in t[:,0])=={'author','director','genre','screenwriter'}
    assert all(len({rs[i]['stratum'] for i in group})==1 for group in t)
    batches=[]
    for seed in range(14301,14309):
        d=b/('matchFit1' if seed==14301 else 'matchFit2')/('trial_'+str(seed))
        ref=js(d/'conditions.json')
        assert sha(d/'scores.npz')==ref['sha'] and ref['seed']==seed
        with np.load(d/'scores.npz') as m: idx=m['indices'].copy()
        assert idx.shape==(160,16) and np.isin(idx[:,:12],c).all()
        assert all(np.isin(idx[:,12+i],part).all() for i,part in enumerate(t))
        batches.append(idx[:,12:])
    v=np.stack(batches)
    # Compute exact expected squares for independent uniform draws within each of 4 strata.
    # Contributions of the four QA rows are divided by 16, as in the training code.
    def measure(g):
        trials=g[v[:,:,:,None],v[:,:,None,:]].sum(axis=(-2,-1))/256
        diag=g.diagonal()[v].mean((1,2))
        ii=t.ravel()
        cross=g[np.ix_(ii,ii)].reshape(4,28,4,28).mean((1,3))
        signal=cross.sum()/256
        noise=(g.diagonal()[ii].sum()/28-cross.trace())/256
        alt=0.
        for i,idx in enumerate(t):
            alt+=g.diagonal()[idx].mean()
            for j,jdx in enumerate(t):
                if i!=j:alt+=g[np.ix_(idx,jdx)].mean()
        assert np.isclose(alt/256,signal+noise)
        return dict(per_question_pool=g.diagonal()[ii].mean(),per_question_stream=diag.mean(),
              per_batch_exact=signal+noise,per_batch_stream=trials.mean(),per_batch_first=trials[:,0].mean(),
              expected_batch_signal=signal,expected_batch_variance=noise,
              **{str(seed):trials[i].mean() for i,seed in enumerate(range(14301,14309))})
    rows=[]
    with np.load(start/'L19/grams.npz') as gram:
        for block in ['Q','K','V','QKV']:
            g=sum(gram[k].astype(float) for k in block)
            assert np.allclose(g,g.T)
            d=measure(g)
            lam,U=np.linalg.eigh(g[np.ix_(c,c)])
            assert lam[-8]>0
            proj=g[:,c]@U[:,-8:]/np.sqrt(lam[-8:])
            a=measure(proj@proj.T)
            check=((proj[v].sum(axis=2)/16)**2).sum(axis=2)
            assert np.isclose(check.mean(),a['per_batch_stream'])
            held=np.array(db['arrays']['test'])
            assert len(held)==160
            wf=np.array([296,284,158,133],float)
            wf/=wf.sum()
            for key,grp in zip(['author','director','genre','screenwriter'],held.reshape(4,40)):
                assert all(rs[i]['stratum']==key for i in grp)
            a['E05_eval']=wf@((proj[held]**2).sum(1).reshape(4,40).mean(1))
            d['E05_eval']=wf@g.diagonal()[held].reshape(4,40).mean(1)
            old=table('mean-vs-each')
            old=old[(old.model=='qwen06')&(old.block==block)&(old.ref=='copy')&(old.objective=='nll')].iloc[0]
            assert abs(old.kappa_each-a['E05_eval']/d['E05_eval'])<1e-7
            for key in d:
                assert 0<=a[key]<=d[key]
                rows.append(dict(model='Qwen3-0.6B-Base',layer=19,reference='copy',rank=8,block=block,metric=key,
                                 projected=a[key],total=d[key],kappa=a[key]/d[key]))
    f=output('E06-batch',rows)
    print(f[~f.metric.str.isdigit()].pivot(index='metric',columns='block',values='kappa').round(5))
    print(f[(f.block=='QKV')&f.metric.str.isdigit()].kappa.agg(['min','max']))
    print(f[(f.block=='QKV')&f.metric.str.contains('expected')][['metric','projected','total','kappa']])


def sensitivity():
    # Match two existing trajectory tables. M and Vhalf are invariant to the chosen initial D kappa.
    base=table('v5-individual')
    extra=table('v5-kappa-window')
    key=['seed','eps','arm']
    for df in [base,extra]:
        assert not df.duplicated(key).any() and (df.bad_at==0).all()
        assert df.worst_public.max()<=.001 and (df.final<=150000).all()
        assert np.all(df.confirm==np.where(df.start>0,df.start+99,0))
        assert set(df.seed)==set(range(121301,121333)) and df.eps.nunique()==14
    same=base.merge(extra,on=key,how='inner')
    assert len(same)==4*14*32
    for col in ['first','start','confirm','bad_at','final']:
        assert np.array_equal(same[col+'_x'],same[col+'_y'])
    kk=table('v5-kappa-treatments').set_index('arm')
    e=table('a0-rank8').query("ref=='copy' and objective=='nll' and block=='QKV' and mode=='event' and relation=='all'").iloc[0]
    assert np.allclose(kk.loc['copy_joint',['kq','kk','kv']],e.estimate)
    for field in ('A','qgroup','vgroup','boost','aq','av','base_eta'):
        assert kk.at['copy_joint',field]==kk.at['isolate',field]==kk.at['D',field]
    dd=pd.concat([base,extra[~extra.arm.isin(base.arm)]])
    audit=table('v5-kappa-contrast').set_index(['eps','measure','baseline','treatment'])
    v=[]
    for measure in ['first','start','confirm']:
        ss=dd.pivot(index=['eps','seed'],columns='arm',values=measure)
        for eps in sorted(dd.eps.unique(),reverse=True):
            q=ss.loc[eps].sort_index()
            assert q.shape[0]==32 and not q.isna().any().any()
            cols=[('D','M'),('D','Vhalf'),('D','QKonly'),('D','Vonly'),('D','isolate'),
                  ('mean_joint','isolate'),('D_event','isolate'),('D_event','M'),('mean_joint','M'),
                  ('copy_joint','isolate'),('copy_joint','M'),('copy_joint','Vhalf'),
                  ('copy_blocks','isolate'),('copy_blocks','M'),('isolate','M'),('isolate','groups'),('groups','rates'),('rates','M')]
            for d,m in cols:
                a=q[d].to_numpy();k=q[m].to_numpy()
                n=int(((a>0)&(k>0)).sum())
                z=dict(eps=eps,measure=measure,base=d,alternative=m,base_n=sum(a>0),alternative_n=sum(k>0),both=n,n=32)
                if n==32:
                    rat=a/k
                    z.update(ratio=np.median(rat),minimum=rat.min(),maximum=rat.max(),median_base=np.median(a),median_alt=np.median(k),wins=(rat>1).sum())
                    if (eps,measure,d,m) in audit.index:
                        assert np.isclose(z['ratio'],audit.loc[(eps,measure,d,m),'ratio'])
                v.append(z)
    t=output('E08-sensitivity',v)
    print(t.query("measure=='start' and base=='copy_joint'").pivot(index='eps',columns='alternative',values='ratio').round(5))
    print(t.query("measure=='start' and eps==.01")[['base','alternative','ratio']].round(4).to_string(index=False))

def counts():
    old=table('roster-ramp-trials').set_index(['seed','tag'])
    m=js(b/'wordsWarm1/result.json')
    z=next(y['accepted'] for y in m['all'] if y['rep']=='fixed')
    warm=z['targets'];assert warm==16*256
    s=[]
    for seed in range(17521,17529):
        p=b/'rampFit1'/str(seed)
        cfg=js(p/'conditions.json')
        assert cfg['scores']==sha(p/'scores.npz') and cfg['steps']==1000 and cfg['targets']==256000
        with np.load(p/'scores.npz') as f:
            c,h=f['counts'].astype(int),f['history']
        assert c.shape==(1000,25) and (c.sum(axis=1)==256).all()
        for j,tag in enumerate(cfg['tags']):
            risk=h[:,j,1:,0].max(1)
            cost=h[:,j,0,0]-h[0,j,0,0]
            good=np.logical_and.accumulate((cost<=.005)&(h[:,j,0,1]>=h[0,j,0,1]-.01))
            line=old.loc[(seed,tag)]
            windows=np.where(np.convolve(((risk<=.01)&good).astype(int),np.ones(100),'valid')==100)[0]
            f=int(windows[0]+99) if len(windows) else -1
            assert int(line['confirm'])==f
            a=dict(seed=seed,tag=tag,confirmed=f>0,steps_run=1000,questions_run=256000,
                   total_tail_run=c[:,1:].sum(),warm=warm,first_breach=line.first_breach,tail_start_only=line.tail_only)
            if f>0:
                n=c[:f].sum(0)
                a.update(start=f-99,confirm=f,questions=f*256,including_warm=f*256+warm,
                         common=n[0],tail=n[1:].sum(),ignore=n[1:13].sum(),intersect=n[13:].sum())
                assert n.sum()==a['questions']
            s.append(a)
    df=output('E07-budget',s)
    print(df.groupby('tag')[['start','confirm','questions','including_warm','common','tail','total_tail_run']].median().to_string())
    b0=df.pivot(index='seed',columns='tag',values='confirm')
    ratio=b0.ramp/b0.split20
    r=table('roster-ramp-paired').query("base=='ramp' and alternative=='split20'").iloc[0]
    assert np.isclose(ratio.median(),r.confirm_ratio)
    print('per-seed ratios',list(ratio.round(5)),'med/min/max',ratio.median(),ratio.min(),ratio.max())
    print('savings',np.median(1-1/ratio),'incl warm',np.median((b0.ramp+16)/(b0.split20+16)))
    print('tail counts range',df.groupby('tag')['tail'].agg(['min','max']).to_string())

def budgets():
    # Parameter counts refer to distinct, logically trainable matrices in the chosen block.
    q=js(b/'matchFit1/index.json')['model']
    cfg=js(Path(q['path'])/'config.json')
    sizes={'E06':{'Q':cfg['num_attention_heads']*cfg['head_dim']*cfg['hidden_size'],
                  'K':cfg['num_key_value_heads']*cfg['head_dim']*cfg['hidden_size'],
                  'V':cfg['num_key_value_heads']*cfg['head_dim']*cfg['hidden_size']},
           'E07':{'Q':96*64,'K':96*64,'V':32*32},
           'E09':{'Q':2*128*32,'K':128*32,'V':128*32}}
    assert sum(sizes['E06'].values())==4194304 and sum(sizes['E07'].values())==13312
    rows=[]
    for exp,d in sizes.items():
        for sep in ['', 'QK','V','QKV']:
            base=sum(d.values());over=sum(d[k] for k in sep)
            rows.append(dict(experiment=exp,split=sep or 'shared',base=base,added=over,distinct=base+over,
                             added_fraction=over/base,logical_active=base,fp32_extra_MiB=over*4/(2**20)))
    f=output('block-parameters',rows)
    print(f.to_string(index=False))

if __name__=='__main__':
    gradient()
    sensitivity()
    counts()
    budgets()
    (dest/'inputs.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(sources.items())))

