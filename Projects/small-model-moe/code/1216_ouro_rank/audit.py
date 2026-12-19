"""Check the grid against raw per-document deltas without calling the summary routines."""
import json,sys,itertools
from inputs import ROOT, RANKS, sha, MODEL, WEIGHT_SHA
import numpy as np
from pathlib import Path
P=ROOT/sys.argv[1]

def read(name):
    return json.loads((P/name).read_text())

def audit():
    meta=read('meta.json')
    assert meta['model']==WEIGHT_SHA and meta['ranks']==RANKS
    for name in ('measure.py','replay.py','inputs.py','factor.py','rankstats.py','reduce.py','representations.py'):
        assert meta[name]==sha(Path(__file__).with_name(name)),name
    for f in ('modeling_ouro.py','configuration_ouro.py','config.json'):
        assert sha(MODEL/f)==meta[f]
    assert meta['panels.npy']==sha(ROOT/'input/panels.npy')
    done=read('done.json')
    assert done['sha']==sha(P/'curves.jsonl') and done['rows']==416 and done['restored']
    for p in 'AB':
        x=read(f'base_{p}.json')
        assert len(x['baseline'])==16 and len(x['checks'])==7 and all(v==0 for v in x['checks'].values())
    d=read('tables.json')
    key=lambda r:(r['panel'],r['loop'],r['layer'],r['block'])
    raw={key(r):np.array(r['delta']) for r in map(json.loads,(P/'curves.jsonl').read_text().splitlines())}
    assert len(raw)==416 and len(d['rows'])==1248 and len(d['curves'])==4992
    for r in d['rows']:
        arr=raw[key(r)]
        means=list(map(lambda v:sum(v)/len(v),arr))
        stable=min(k for j,k in enumerate(RANKS) if max(means[j:])<=r['tolerance'])
        assert stable==r['stable'] and r['lo']<=r['hi']
        assert abs(means[RANKS.index(stable)]-r['delta'])<1e-12
    for r in d['curves']:
        assert abs(raw[key(r)][RANKS.index(r['rank'])].mean()-r['delta'])<1e-12
    assert len(d['kv'])==192 and all(1<=r['erank']<=2048 and r['positions']==4096 for r in d['kv'])
    print('PASS 416 curves × 12 ranks, 3 tolerances. Source manifest, restore, 192 activation spectra.')
    for b in 'KV':
        for t in range(1,5):
            z=[r for r in d['kv'] if r['block']==b and r['loop']==t]
            s=[r['stable'] for r in d['rows'] if r['layer'] and r['loop']==t and r['tolerance']==.01 and r['block']==b]
            print(b,t,'erank',round(np.mean([r['erank'] for r in z]),1),
                  'cos',round(np.mean([r['cosine'] for r in z]),3) if t>1 else None,
                  'functional median',np.median(s),'range',min(s),max(s))
if __name__=='__main__':audit()
