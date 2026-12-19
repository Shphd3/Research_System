"""Verify stage manifests. Build UI inputs and a tidy world-level export from raw results."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from scipy.stats import t

from task import ROOT, REPO, sha, write_json, dataset
from stress_data import CODES, encode

REPORT = REPO / 'daily_research_reports/1216/function_moe'
STAGES = ('confirm01','confirm02','confirm03','confirm04')


def read(folder):
    manifest = json.loads((ROOT/folder/'manifest.json').read_text())
    with ThreadPoolExecutor(8) as workers:
        files = list(manifest['files'].items())
        assert all(workers.map(lambda pair: sha(ROOT/folder/pair[0]) == pair[1], files))
    assert manifest['completed']
    return json.loads((ROOT/folder/'results.json').read_text())


def verified_splits(rows, stage):
    """Recompute every retained model's predictions with int8 votes and direct bit comparisons."""
    for r in rows:
        method = 'both' if stage == 'confirm04' else 'accepted'
        seed, case = r['seed'], r['case']
        directory = 'rotate_inputs' if method=='both' else 'admit_inputs'
        test = dataset(seed,case,'test',directory)
        train = dataset(seed,case,'train',directory)
        assert not np.intersect1d(train['j'][test['g']>0], test['hold']).size
        with np.load(ROOT/stage/f'{seed}_{case}'/'operators.npz') as f:
            ops = f[method + '_ops']
            assignment = f[method + '_route']
            public = f[method + '_public']
        out = r['results'][method]
        assert out['experts'] == len(ops)-1 and set(np.unique(ops[1:])).issubset({-1.,0.,1.})
        pred = public[test['j']].copy()
        for e, w in enumerate(ops[1:]):
            idx = assignment == e
            x = ((pred[idx,:,None] >> np.arange(8)) & 1).astype(np.int16)*2-1
            answer = (x @ w.astype(np.int16)) > 0
            pred[idx] = np.packbits(answer, axis=-1, bitorder='little')[:,:,0]
        equal = pred == test['y']
        mask = test['base'][test['j']] != test['y']
        assert (equal[mask].mean() == out['tail'] and equal[~mask].mean() == out['common']
                and equal[test['g']==0].mean() == out['normal'] and mask.sum() == out['n_changed'])


def summarize(rows):
    methods = list(rows[0]['results'])
    meanvals = lambda vs: float(np.mean(vs))
    scores = {a: {k: meanvals([r['results'][a][k] for r in rows])
                  for k in rows[0]['results'][a] if k in ('tail','normal','common','all','experts','tail_nll','ordinary_trigger')}
              for a in methods}
    group = next(a for a in ('group','accepted','both') if a in methods)
    v = lambda a: np.array([r['results'][a]['tail'] for r in rows])
    for a in methods:
        x = (v(group) - v(a))*100
        radius = t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        scores[a]['delta'] = [float(x.mean()), float(x.mean()-radius), float(x.mean()+radius)]
        scores[a]['min'] = float(v(a).min())
    if 'fresh' in rows[0]:
        for a in ('group','soft','top2','ridge','shuffle'):
            scores[a]['fresh'] = [meanvals([r['fresh'][f'{a}_{k}']['tail'] for r in rows]) for k in (1,2,4)]
    return scores


def examples(rows):
    """One fixed address per rule. Include every held-out item for each of 12 worlds."""
    out = []
    for r in rows:
        seed = r['seed']
        test = dataset(seed, 'rewire','test','stress_inputs')
        train = dataset(seed, 'rewire','train','stress_inputs')
        with np.load(ROOT/'confirm02'/f'{seed}_rewire_4'/'predictions.npz') as p:
            ops, route, base = p['ops'], p['route'], p['public']
        addr = [int(np.flatnonzero(test['g']==g)[0]) for g in range(1,5)]
        assert all((test['j'][c] == test['hold']).all() for c in addr)
        code = base[test['hold']]
        pred = encode(CODES[code] @ ops)
        controls = [{'c':c,'e':int(route[c]+1),'correct':test['y'][c].tolist(),
                     'support':np.stack((base[train['j'][c,:4]],train['y'][c,:4]),1).tolist()} for c in addr]
        assert all((pred[line['e']] == line['correct']).all() for line in controls)
        out.append(dict(seed=seed, address=controls, pred=pred.tolist(), items=test['hold'].tolist(),
                        source=code.tolist(), matrix=r['diagnostics']['matrix'],
                        ops=np.round(ops,6).tolist()))
    return out


def export():
    REPORT.mkdir(exist_ok=True, parents=True)
    raw = {stage: read(stage) for stage in STAGES}
    for stage in STAGES[2:]:
        verified_splits(raw[stage], stage)
    ui = {}
    keys = ['stage','case','k','seed','method','changed_n','tail','normal','common','all','tail_nll',
            'experts','ordinary_trigger','support_1','support_2','support_4','group1','group2','group3','group4']
    records = []
    for stage, rows in raw.items():
        for case,k in sorted({(r['case'],r['k']) for r in rows}):
            cohort = [r for r in rows if r['k']==k and r['case']==case]
            assert len(cohort) == len({r['seed'] for r in cohort}) == (24 if stage=='confirm04' else 12)
            ui[f'{stage[-1]}_{case}_{k}'] = summarize(cohort)
            for r in cohort:
                for a, metrics in r['results'].items():
                    n = r.get('n_changed',r.get('diagnostics',{}).get('n_changed', metrics.get('n_changed')))
                    d = dict(stage=stage, case=case, k=k, seed=r['seed'], method=a, changed_n=n)
                    d.update({key:metrics[key] for key in keys if key in metrics})
                    if 'by_group' in metrics:
                        d.update({f'group{i+1}':v for i,v in enumerate(metrics['by_group'])})
                    if 'fresh' in r and a+'_2' in r['fresh']:
                        d.update({f'support_{i}':r['fresh'][a+'_'+str(i)]['tail'] for i in (1,2,4)})
                    records.append(d)
    with (REPORT/'worlds.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    ui['examples'] = examples([r for r in raw['confirm02'] if r['case']=='rewire' and r['k']==4])
    ui['audit'] = json.loads((ROOT/'audit.json').read_text())
    ui['noise'] = [[r['seed'], *[r['results'][a]['tail'] for a in ['both','single','repeat','full']]]
                   for r in raw['confirm04'] if r['case']=='noisy']
    ui['freq'] = {a:np.array([r['results'][a]['by_group'] for r in raw['confirm04']
                             if r['case']=='unequal']).mean(0).tolist() for a in ['both','single','relaxed','full']}
    write_json(ROOT/'ui.json',ui)
    print('manifests valid, predictions verified for 192 panels, CSV rows', len(records))


if __name__ == '__main__':
    export()
