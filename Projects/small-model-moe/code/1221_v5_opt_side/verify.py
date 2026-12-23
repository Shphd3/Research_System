"""Audit evaluation windows against the corrected E08 finite2 archive."""
import csv, os
from pathlib import Path
import numpy as np
from collections import defaultdict
out=Path(os.environ['OUT'])
arms=[l.split()[0] for l in (out/'locked').read_text().splitlines()]
items=defaultdict(list)
for seed in range(121301,121333):
    records=list(csv.DictReader((out/'test'/f'{seed}.csv').open()))
    assert sorted(r['id'] for r in records)==sorted(arms)
    ref=out.parent/'1214_v5_bridge'/'finite2'/f'{seed}_thresholds.csv'
    if 'groups' in arms: old={r['arm']:int(r['start']) for r in csv.DictReader(ref.open()) if float(r['eps'])==.01}
    for r in records:
        a=r['id']
        assert int(r['seed'])==seed and not int(r['bad']) and float(r['public_max'])<=.001
        assert (int(r['stop'])==int(r['T'])+99 and float(r['worst'])<=.01) if int(r['T']) else int(r['stop'])==150000
        if a in ('ref','groups'):assert int(r['T'])==old['rates' if a=='ref' else a]
        items[a].append(r)
t={k:np.array([int(r['T']) for r in rows]) for k,rows in items.items()}
if 'groups' in arms: assert np.array_equal(t['0_before1'],t['0_p1'])
with (out/'paired.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['seed']+arms)
    for i in range(32):w.writerow([121301+i]+[t[a][i] for a in arms])
if 'groups' in arms: print('Verified 64 historical windows and SGD before/after equivalence. T=0 in paired.csv means censored.')
print('id n medianT base medianRatio 95%bootstrap wins medianConfirmRatio clipFraction')
for a in arms:
    base='groups' if a in ('ref','groups') else a[0]+'_p0'
    if not t[a].all():
        print(a,np.count_nonzero(t[a]),'censored');continue
    ratio=t[base]/t[a]
    lo,hi=np.percentile(np.median(np.random.default_rng(499).choice(ratio,(20000,32)),axis=1),[2.5,97.5])
    frac=np.median([int(r['clips'])/int(r['stop'])/9 for r in items[a]])
    print(a,32,np.median(t[a]),base,round(np.median(ratio),4),np.round([lo,hi],4),sum(ratio>1),round(np.median((t[base]+99)/(t[a]+99)),4),round(frac,3))
