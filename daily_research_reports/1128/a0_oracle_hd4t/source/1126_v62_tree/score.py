"""Freeze four bins by training-event mass and replay identical held-out targets."""
import csv,json,hashlib,math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
U=EXP/'1118_narrow_expert_train/1118-training-unigram.npz'
EV=EXP/'20261109_atom_concentration_regularizer/data/EVAL_tokens.npy'
def bins():
    meta=json.loads(U.with_suffix('.json').read_text())
    assert hashlib.sha256(U.read_bytes()).hexdigest()==meta['sha256']
    assert meta['data_manifest_sha256']==json.loads((EXP/'1125_sd_moe/config-14.json').read_text())['data_manifest_sha256']
    counts=np.load(U)['counts']
    keys=np.lexsort((np.arange(len(counts)),-counts))
    middle=(np.cumsum(counts[keys])-.5*counts[keys])/counts.sum()
    group=np.empty(len(keys),dtype=np.uint8)
    group[keys]=np.searchsorted([.30,.55,.80],middle,side='right')
    return group

def replay():
    assert hashlib.sha256(EV.read_bytes()).hexdigest()=='bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097'
    ids=np.load(EV).reshape(-1)[1:2097153]
    category=bins()[ids]
    rows=[]
    for arm in ('A0','B','T1','T2','T3'):
        root=EXP/'1125_sd_moe/runs-14-2x2'/arm if arm in ('A0','B') else HERE/'runs'/arm/'formal'
        for f in sorted(root.glob('positions_*.npz')):
            e=json.loads(f.with_name(f.name.replace('positions_','eval_').replace('.npz','.json')).read_text())
            v=np.load(f)['loss'].reshape(-1).astype('float64')
            mean=v.mean()
            assert abs(mean-e['bands']['overall']['nll'])<.001
            for b in (-1,0,1,2,3):
                val=v if b<0 else v[category==b]
                nll=e['bands']['overall']['nll'] if b<0 else val.mean()
                rows.append([arm,e['step'],e['tokens'],b,len(val),nll,math.exp(nll)])
    with (HERE/'quality.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['arm','step','training_tokens','bucket_minus1_is_overall','eval_targets','nll','ppl']);w.writerows(rows)
    for row in rows:
        if row[0]=='A0' and row[1]==11446 and row[3] in (-1,3):print(row)
if __name__=='__main__':replay()
