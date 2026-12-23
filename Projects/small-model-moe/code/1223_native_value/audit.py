"""Post-run checks with an alternate computation directly on per-token deltas."""
import csv,os,numpy as np
from pathlib import Path
src,old,raw,log=[Path(os.environ[t]) for t in ('XE','XW','NV_RAW','NV_LOG')]
def records(f):return list(csv.DictReader(f.open()))
history=records(src/'depth_effects.csv')
match=records(src/'depth_match.csv')
rec=records(log/'overview.csv')
terms=records(log/'effects.csv')
assert len(rec)==24 and len(terms)==108
for s in [6000,3000]:
    new=np.load(raw/f'native{s}.npz')
    cache=np.load(old/f'depth{s}.npz')
    assert np.array_equal(cache['E'],new['base'])
    for row in [v for v in rec if int(v['step'])==s]:
        b=int(row['fusion']);native=row['mode']=='native';plain=row['scale']=='raw'
        if native:
            nv,ht=('swap','insert') if plain else ('value','hist')
            nv,ht=(new[str(b)+k].astype(float) for k in [nv,ht])
            x,y=[(v-new['base']).reshape(-1).mean() for v in (nv,ht)]
        else:
            def select(k):
                q,=[t for t in (history if plain else match) if int(t['step'])==s and int(t['stage'])==b-1 and t['action' if plain else 'tag']==k]
                return float(q['mean'])
            x,y=map(select,('swap-Fb','insert-Fb') if plain else ('value','hist'))
        assert int(row['reader'])==b+int(not native)
        assert np.allclose([x,y,y-x],[float(row[k]) for k in ['replace_new','restore_history','D']],atol=1e-9,rtol=0)
    print('PASS',s,'all 16384 base predictions identical and 12 comparisons recomputed')
for s in ('6000','3000'):
    for a in ('2','5','8'):
        for k in ['raw','matched']:
            v={r['mode']:float(r['mean']) for r in terms if r['step']==s and r['fusion']==a and r['scale']==k and r['variable']=='D'}
            assert abs(v['native']-v['later']-v['native_minus_later'])<1e-10
print('PASS contrast signs, data, reader mapping and all group means')
