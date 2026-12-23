"""Paired checks of the training-by-round interaction on already measured documents."""
from summarize import A,ci_table,STEPS
import numpy as np,json
rng=np.random.default_rng(1220)
def detail(v):
    t=ci_table({'delta':v},rng)['delta']
    t.update(halves=[float(x.mean()) for x in np.split(v,2)],trimmed=float(np.sort(v)[10:-10].mean()),positive=int((v>0).sum()))
    return t
def calc():
    records={}
    seen=set()
    for step in STEPS:
        if not (A/f'q3_{step}.npz').exists():continue
        d=np.load(A/f'{step}.npz')
        q=np.load(A/f'q3_{step}.npz')
        seen.add(json.loads((A/f'{step}.json').read_text())['panel_hash'])
        a={k[3:]:d[k]-d['r1_'+k[3:]] for k in d.files if k.startswith('r4_')}
        a.update({k:q[k].astype(float) for k in q.files if k.startswith('4minus1')})
        records[step]=a
    assert len(seen)==1
    records['interaction']={k:records[1422500][k]-records[1000][k] for k in records[1000]}
    summary={str(step):{name:detail(values) for name,values in arms.items()} for step,arms in records.items()}
    (A/'paired.json').write_text(json.dumps(summary,indent=1))
    for step,rec in summary.items():
        print(step)
        for k in ('A256_delta','A256_first16','A528_delta','4minus1_delta'):
            t=rec[k]
            print(k,*(round(v*1000,4) for v in (t['mean'],t['lo'],t['hi'],*t['halves'],t['trimmed'])),t['positive'])
if __name__=='__main__':calc()
