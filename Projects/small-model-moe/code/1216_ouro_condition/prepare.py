"""Recover the deterministic table banks without changing an existing file."""
from tables import ROOT,make,json
ROOT.mkdir(exist_ok=True)
seen=set()
for label,seed,reps,donor in [('development',121601,2,False),('source',121609,4,True),('test',121607,8,False),
                             ('position',121617,8,False),('when',121627,4,False),('repeat',121637,4,False)]:
    rows=make(seed,reps,donor)
    keys={(r['pair'],r['group'],r['k'],tuple(r['order']),tuple(r['codes'])) for r in rows}
    assert not keys&seen and len(rows)==len(keys)
    seen.update(keys)
    p=ROOT/(label+'.json')
    if not p.exists():
        with p.open('x') as handle:json.dump(rows,handle)
    assert p.read_text()==json.dumps(rows)
    print(label,len(rows))
