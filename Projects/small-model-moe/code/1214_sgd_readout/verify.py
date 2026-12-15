"""Cross-check derived E06, E07 and E08 used in the meeting, without model access."""
from readback import b, w, dest
import numpy as np, json, pandas as pd
from itertools import product
def df(d,k): return pd.read_csv(d/(k+'.csv'))
a=df(dest,'E06-batch')
db=json.load(open(b/'matchFit1/index.json'))
t=np.array(db['arrays']['train'])
c=np.array(db['arrays']['common'])
idx=np.indices((28,)*4,dtype=int).reshape(4,-1).T
cart=t[np.arange(4),idx]
assert cart.shape==(614656,4)
def sample(s):
    r=np.random.default_rng(s)
    r.choice(c,(160,12))
    ids=np.stack([r.choice(q,160) for q in t],-1)
    path=b/('matchFit1' if s==14301 else 'matchFit2')/('trial_'+str(s))/'scores.npz'
    with np.load(path) as archive:assert np.array_equal(archive['indices'][:,12:],ids)
    return ids
obs=np.concatenate([sample(s) for s in range(14301,14309)])
z=np.load(b/'static2/qwen06/L19/grams.npz')
for block in ['Q','K','V','QKV']:
    g=sum(z[k].astype(float) for k in block)
    u,s,v=np.linalg.svd(g[np.ix_(c,c)])
    x=g[:,c]@(u[:,:8]/np.sqrt(s[:8]))
    y=x@x.T
    for kind,seq in [('per_batch_exact',cart),('per_batch_stream',obs)]:
        r=a[(a.block==block)&(a.metric==kind)].iloc[0]
        def ev(G):
            return sum(G[seq[:,i],seq[:,j]].mean() for i,j in product(range(4),repeat=2))/16**2
        assert abs(r.kappa-ev(y)/ev(g))<1e-7
        assert abs(ev(g)-r.total)<1e-6 and abs(ev(y)-r.projected)<1e-6
print('Checked 4 blocks, all 614656 batches and 1280 stored index rows.')
for name,l in [('roster-ramp-paired','ramp'),('roster-fixed-paired','shared')]:
    tab=df(w,name).query("base==@l")
    if l=='ramp':
        t=df(dest,'E07-budget').pivot(index='seed',columns='tag',values='questions')
        assert abs((t.ramp/t.split20).median()-tab[tab.alternative=='split20'].confirm_ratio.item())<1e-7
    else:assert (tab.query("eps==.01 and w==100 and tag=='QK'").median_confirm.item()-14.57928)**2<1e-9
print('Roster pairs OK')
sr=df(dest,'E08-sensitivity')
pairs=df(w,'v5-individual').query("arm in ['M','Vhalf']")
cst=df(w,'v5-kappa-window').query("arm=='copy_joint'")
for arm in ['M','Vhalf']:
    records=cst.merge(pairs[pairs.arm==arm],on=['eps','seed'],validate='one_to_one')
    assert len(records)==448
    for key in ['first','start','confirm']:
        for eps,g in records.groupby('eps'):
            x0=sr[(sr.measure==key)&(sr.eps==eps)&(sr.base=='copy_joint')&(sr.alternative==arm)].iloc[0]
            assert (g[key+'_y']>0).sum()==x0.alternative_n
            if x0.both==32:assert abs((g[key+'_x']/g[key+'_y']).median()-x0.ratio)<1e-7
            else:assert pd.isna(x0.ratio)
print('V5 measurements paired by 32 seeds at 14 thresholds OK')

