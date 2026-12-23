"""CPU verification of saved results, with a single post-hoc top-1 example."""
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
import csv, sys
root = Path(sys.argv[1])
with open(sys.argv[2]) as f:
    records = {(row['model'],row['measure']):row for row in csv.DictReader(f) if row['panel']=='pooled'}
x = np.load('.research/runtime/1220_kv/data/test_384.npy')
for model in ['full','latest']:
    z = []
    for i in [256,768]:
        with np.load(root/f'{model}_{i}.npz') as a:
            np.testing.assert_array_equal(a['idx'],np.arange(i,i+256))
            np.testing.assert_array_equal(x[a['idx'],129:145],a['target'])
            assert all(a[k].shape==(256,16) for k in a.files if k!='idx')
            z.append(dict(a))
    d={k:np.concatenate([v[k] for v in z]) for k in z[0]}
    for name in ['B','C','D','E','p05','p50','p95']:
        for key, val in [('loss_',d['nll_'+name]-d['nll_A']),
                         ('response_kl_',d['kl_'+name]-d['kl_fix_'+name]),
                         ('response_loss_',d['nll_'+name]-d['nll_fix_'+name])]:
            np.testing.assert_allclose(val.mean(),float(records[model,key+name]['mean']),atol=1e-10)
        assert d['kl_'+name].min()>=-1e-9
    correct = d['top_A']==d['target']
    lost = correct & (d['top_p05']!=d['target'])
    print(model,'8192 aligned targets. A correct to p05 wrong, of which fixed still correct:',
          lost.sum(), (lost & (d['top_fix_p05']==d['target'])).sum())
t=Tokenizer.from_file('/data/250010109/MoE_Router/experiments/1219_loop/hrj/gpt2-tokenizer.json')
j,p=365-256,13
print('Latest test_384 row 365 (zero-based), query 141:',t.decode(x[365,138:142].tolist()))
print('Target',t.decode([d['target'][j,p]]))
for key in ['A','fix_p05','p05','B','E']:
    print(key,t.decode([d['top_'+key][j,p]]),np.exp(-d['nll_'+key][j,p]))
