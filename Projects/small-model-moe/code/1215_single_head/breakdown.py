"""Post hoc accounting by correctness at the split. No new forward passes."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text())


def breakdown(raw, dest, phase):
    assert phase in ('early', 'long')
    folder = dest / phase
    total = pd.read_csv(folder / 'one_step_rules.csv')
    parts = pd.read_csv(folder / 'rule_parts.csv')
    modes = ['shared', 'half', 'random', 'split']
    rows = []
    for seed in sorted(total.seed.unique()):
        meta = read(raw / 'r1' / str(seed) / 'warm' / 'manifest.json')
        run = raw / 'r2' / phase / str(seed)
        start = read(run / 'start.json')
        assert meta['seed'] == seed and len(set(meta['rare'])) == 42
        assert abs(np.mean(start['cell_nll']) - start['tail']) < 1e-5
        for k in 'qkvo':
            endpoints = {}
            for mode in modes:
                arm, = run.glob(k + '_' + mode + '_*/result.json')
                curve = read(arm)['curve']
                for field in ('tail', 'old', 'macro_acc', 'old_acc'):
                    assert np.allclose(curve['0'][field], start[field], atol=1e-5, rtol=0)
                end = endpoints[mode] = curve['128']
                assert abs(np.mean(end['cell_nll']) - end['tail']) < 1e-5
            for j, i in enumerate(meta['rare']):
                acc = start['cell_acc'][j]
                group = 'all' if acc == 1 else ('none' if acc == 0 else 'some')
                row = dict(seed=seed, cell=i, block=k, before=group,
                           town=meta['towns'][i//16], role=meta['roles'][i%16],
                           default=meta['tools'][i%16], answer=meta['tools'][meta['answers'][i]],
                           nll=start['cell_nll'][j], accuracy=acc)
                for mode, end in endpoints.items():
                    row[mode] = end['cell_nll'][j] - row['nll']
                    row[mode+'_acc_change'] = end['cell_acc'][j] - acc
                rows.append(row)
    def save(df, name):
        df.to_csv(folder / (name+'.csv'), index=False, float_format='%.11g')
    keys = ['seed', 'cell', 'block']
    one = pd.DataFrame(rows).merge(total[keys+['exposures', 'measured_extra']], on=keys, validate='1:1')
    assert len(one) == len(total)
    fine = parts.merge(one[keys+['before']], on=keys, validate='m:1')
    assert len(fine) == len(parts)
    save(one, 'start_rules')
    save(fine.groupby(['block', 'definition', 'part', 'before']).extra.agg(['mean', 'size']).reset_index(),
         'start_parts')
    result = []
    refs = pd.read_csv(folder / 'retention.csv').set_index('block')
    for block, frame in one.groupby('block'):
        assert abs((frame.split - frame.shared).mean() - refs.loc[block,'delta']) < 1e-5
        for group, panel in frame.groupby('before'):
            row = dict(block=block, before=group, n=len(panel), worlds=panel.seed.nunique(),
                       one_step=panel.measured_extra.mean())
            for mode in modes:
                row[mode] = panel[mode].mean()
                row[mode+'_n_changed'] = (panel[mode+'_acc_change'] != 0).sum()
            result.append(row)
    save(pd.DataFrame(result), 'start_groups')


if __name__ == '__main__':
    for phase in ('early', 'long'):
        breakdown(Path(sys.argv[1]), Path(sys.argv[2]), phase)
