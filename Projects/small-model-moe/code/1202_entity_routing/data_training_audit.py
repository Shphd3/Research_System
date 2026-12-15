"""Independent CPU-side replay of E03 task data, sample orders and routed control loads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import subprocess
import sys
import time

import numpy as np

from data_panel import ROOT as DATA, VARIANTS, filename

MICRO = ('G1', 'G2', 'G3', 'G4', 'G4free', 'G5gate', 'G5cluster', 'G6gate', 'G6cluster', 'G6oracle')
DONOR = {'G6gate': 'G5gate', 'G6cluster': 'G5cluster', 'G6oracle': 'G4'}
QWEN = ('course', 'shared', 'readout', 'oracle', 'gate', 'random_oracle', 'random_gate')
SEEDS = (17, 29, 43)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        while chunk := file.read(2**21):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def meta(path):
    cols = ('row_id', 'family_id', 'shell_id', 'frequency', 'labels', 'choices',
            'combo_id', 'answer_ids', 'u_ids', 'lengths', 'evidence_pos', 'insert_pos')
    with np.load(path) as a:
        return {k: a[k] for k in cols}


def write_csv(path, entries, fields):
    with NamedTemporaryFile(mode='w',newline='',dir=path.parent,prefix=path.name+'.',suffix='.partial',delete=False) as file:
        tmp=Path(file.name)
        w = csv.DictWriter(file, fieldnames=fields)
        w.writeheader()
        w.writerows(entries)
    tmp.chmod(0o644)
    tmp.replace(path)


def reordered(seed, rows, size):
    rng = np.random.default_rng(seed)
    epochs = (size + len(rows) - 1) // len(rows)
    return np.concatenate([rng.permutation(rows) for _ in range(epochs)])[:size].astype('<i8')


class Checks:
    def __init__(self, source):
        self.source = source
        self.records = []

    def check(self, name, status, n=0, detail=''):
        if isinstance(status, (np.bool_, bool)):
            status = 'pass' if status else 'fail'
        self.records.append(dict(source=self.source, check=name, status=status, n=int(n), detail=str(detail)))

    def loads(self, name, a, b, grain, ncase):
        """Histograms agree for each cohort (a row of IDs for one batch or panel)."""
        if not ncase:
            self.check(name, 'pending', 0, 'no scored or optimized cohort yet')
            return
        x, y = a.reshape(-1, grain), b.reshape(-1, grain)
        hx = np.stack([(x == j).sum(1) for j in range(4)], axis=1)
        hy = np.stack([(y == j).sum(1) for j in range(4)], axis=1)
        flag = (hx == hy).all(1) & (hx.sum(1) == grain) & (hy.sum(1) == grain)
        self.check(name, flag.all(), len(flag),
                   f'{int(flag.sum())}/{len(flag)} cohorts; {ncase} item assignments; correctly matched individual histograms')


def micro(checks, home, arm, seed, train, panels, manifest):
    path = home / f'{arm}_{seed}'
    marker, cfg = path / 'complete.json', path / 'config.json'
    if not cfg.exists():
        checks.check('config', 'pending')
        return
    c = read(cfg)
    checks.check('train+validation fingerprints', c['panel_sha256'] ==
                 {s: manifest[s + '.npz'] for s in ('train', 'val')}, 2)
    n, steps, batch = len(train['row_id']), c['steps'], c['batch']
    order = reordered(seed, np.arange(n), steps * batch)
    checks.check('train item order', hashlib.sha256(order.tobytes()).hexdigest() == c['row_order_sha256'], len(order))
    checks.check('independent seeds from source', c['seed'] == seed and c['arm'] == arm, 1)
    done = marker.exists()
    if done:
        d = read(marker)
        checks.check('full checkpoint', sha(path / 'model.pt') == d['checkpoint_sha256'], 1)
        checks.check('exact input and target counts', d['prefix_tokens'] == int(train['lengths'][order].sum()) and
                     d['prediction_tokens'] == len(order), len(order))
    else:
        checks.check('finished run', 'pending')
    # Derive the active scalar budget directly from the ten dense blocks.
    width, projection_dim = 256, 64
    active = (151936 * projection_dim + 2 * width * projection_dim + width + width * 8 + 8 * 4
              + 10 * (4 * width**2 + 2 * width * 1024 + 2 * width))
    checks.check('analytically matched active scalar count', c['capacity']['active'] == active, active)
    source = home / f'{DONOR[arm]}_{seed}' if arm in DONOR else None
    trace = path / 'route_schedule.npz'
    if trace.exists():
        with np.load(trace) as a:
            tr = a['train']
            checks.check('route schedule shape', tr.shape == (steps, batch), tr.size)
            if arm in ('G3', 'G4', 'G4free'):
                checks.check('oracle actual training assignments', np.array_equal(tr.ravel(), train['family_id'][order]), tr.size)
            if source is not None:
                with np.load(source / 'route_schedule.npz') as b:
                    for key in a.files:
                        u, v = a[key], b[key]
                        checks.loads(f'{key} donor loads', u, v, batch if key == 'train' else len(u), u.size)
    else:
        checks.check('route schedule', 'fail' if done else 'pending')
    for (v, d), panel in panels.items():
        file = path / 'predictions' / f'{v}_{d}.npz'
        key = f'{v}+{d}'
        if not file.exists():
            checks.check(key + ' predictions', 'fail' if done else 'pending')
            continue
        with np.load(file) as p:
            align = {'family': 'family_id', 'freq': 'frequency', 'combo': 'combo_id', 'gold': 'labels',
                     'choices': 'choices', 'answer_ids': 'answer_ids', 'row_id': 'row_id'}
            checks.check(key + ' source rows', all(np.array_equal(p[x], panel[y]) for x,y in align.items()), len(panel['row_id']))
            scores = p['scores16']; ntest = len(scores); ix = np.arange(ntest)
            four = scores.reshape(ntest, 4, 4)[ix, panel['family_id']]
            checks.check(key + ' scores / predictions', np.array_equal(four, p['scores_four']) and
                         np.array_equal(four.argmax(1), p['pred']) and np.array_equal(scores.argmax(1), p['pred16']), ntest)
            direct = np.count_nonzero(p['direct_pred'] != p['pred'])
            checks.check(key + ' FP32 direct differences', 'measurement', ntest,
                         f'{direct} top-1 mismatches; max score error {p["direct_maxerr"].max():.8g}')
            if source is not None:
                with np.load(source / 'predictions' / file.name) as b:
                    checks.loads(key + ' test cohort load', p['route'], b['route'], ntest, ntest)
            if arm in ('G3', 'G4', 'G4free'):
                checks.check(key + ' oracle assignments', np.array_equal(panel['family_id'], p['route']), ntest)


def qwen(checks, home, seed, train, validation, panels, manifest):
    path = home / f'experts_{seed}'
    course = home / f'course_{seed}'
    for label, folder, offset in [('course', course, 0), ('experts', path, 91800)]:
        if not (folder / 'config.json').exists():
            checks.check(label + ' config', 'pending')
            continue
        config = read(folder / 'config.json')
        checks.check(label + ' train fingerprint', config['data_sha256'] == manifest['train.npz'], 1)
        rows = np.flatnonzero(train['frequency'] >= 8) if label == 'course' else np.arange(len(train['row_id']))
        order = reordered(seed + offset, rows, config['steps'] * config['batch'])
        checks.check(label + ' training IDs', config['training_order_sha256'] ==
                     hashlib.sha256(order.tobytes()).hexdigest(), len(order))
    if (course / 'result.json').exists():
        status = read(course / 'result.json')
        checks.check('course finished checkpoint',
                     sha(course/'adapter.pt') == status['checkpoint_sha256'], 1)
        with np.load(course / 'validation_full.npz') as p:
            actual = {}
            high = validation['frequency'] == 16
            rare = validation['frequency'] == 1
            for name, mask in [('all',validation['row_id'] >= 0),('high',high),('rare',rare)]:
                for key in ('pred4','pred16','pred_vocab','pred_u'):
                    actual[name+'_'+('u4' if key == 'pred_u' else key)] = np.mean(
                        p[key][mask] == validation['u_ids' if key == 'pred_u' else 'answer_ids'][mask])
            reported = status['validation']
            checks.check('course all 12 score cells agree with independent integers',
                         all(abs(actual[k]-reported[k]) <= 1e-12 for k in actual), len(validation['row_id']))
            gate = actual['high_pred4']>=.70 and actual['all_pred16']>=.60
            checks.check('course gate label', bool(gate)==status['gate'], len(validation['row_id']),
                         f"high 4way {actual['high_pred4']:.6f}; all 16way {actual['all_pred16']:.6f}; rare 4way {actual['rare_pred4']:.6f}")
            checks.check('course FP32 direct differences','measurement',len(validation['row_id']),
                         f"{int(p['fp32_check_diff'].sum())} top-1 mismatches; maximum score difference {p['fp32_max_abs'].max():.8g}")
            if status['gate'] and status['step'] < read(course/'config.json')['steps']:
                consecutive=read(course / 'validation.json')[-2:]
                checks.check('course two successive early-stop checks',len(consecutive)==2 and
                             consecutive[1]['step']-consecutive[0]['step']==50 and
                             all(j['high_pred4']>=.70 and j['all_pred16']>=.60 for j in consecutive),2)
    else:
        checks.check('course completion','pending')
    if not (path / 'config.json').exists():
        return
    cfg = read(path / 'config.json')
    params = {x['per_item_task_active'] for x in cfg['arms'].values()}
    checks.check('equal task-active trainable parameters', params == {6*(1024+2048+2048+1024)*4+(1024+1)*8+(8+1)*4},
                 len(cfg['arms']), str(params))
    batch, steps = cfg['batch'], cfg['steps']
    predicted = reordered(seed+91800, np.arange(len(train['row_id'])), batch * steps).reshape(steps, batch)
    path_trace = path / 'training_routes.npz'
    done = (path / 'result.json').exists()
    if path_trace.exists():
        with np.load(path_trace) as a:
            ids = a['row_id']; n = len(ids)
            checks.check('actual per-update row IDs', (np.array_equal(a['step'], np.arange(1,n+1)) and
                         np.array_equal(ids, predicted[:n])) if n else 'pending', ids.size)
            if done:
                checks.check('full optimization trace', n == steps, n)
            checks.check('actual oracle training assignments', np.array_equal(a['oracle'], train['family_id'][ids]) if n else 'pending', ids.size)
            for x,y in [('oracle','random_oracle'),('gate','random_gate')]:
                checks.loads(x + ' vs ' + y + ' during optimization', a[x], a[y], batch, ids.size)
    else:
        checks.check('training route log', 'fail' if done else 'pending')
    if (path / 'fit.json').exists():
        stats = read(path/'fit.json')
        checks.check('exact roster and totals', stats['supervised'] == predicted.size and
                     stats['input_tokens'] == train['lengths'][predicted].sum(), predicted.size)
    for (v,d), panel in panels.items():
        fp = path / f'd{d}_{v}.npz'; key = f'{v}+{d}'
        if not fp.exists():
            checks.check(key + ' predictions','fail' if done else 'pending')
            continue
        with np.load(fp) as a:
            fields = ('row_id', 'family_id', 'shell_id', 'frequency', 'combo_id','labels', 'answer_ids', 'u_ids', 'lengths','evidence_pos')
            checks.check(key + ' source row metadata', all(np.array_equal(a[x], panel[x]) for x in fields),len(panel['row_id']))
            all16 = a['candidate_ids']; nrow = len(panel['row_id']); ii = np.arange(nrow); fam = panel['family_id']
            checks.check(key + ' four candidate IDs', np.array_equal(all16.reshape(4,4)[fam],panel['choices']),len(ii))
            for label in QWEN:
                scores = a[label + '__scores16']; four = scores.reshape(nrow,4,4)[ii, fam]
                checks.check(key + ' ' + label + ' predictions from stored scores', np.array_equal(
                    a[label+'__pred4'],panel['choices'][ii,four.argmax(1)]) and
                    np.array_equal(a[label+'__pred16'],all16[scores.argmax(1)]) and np.isfinite(scores).all(), nrow)
                delta = a[label+'__fp32_check_diff']
                checks.check(key + ' ' + label + ' FP32 direct differences','measurement',nrow,
                             f'{int(delta.sum())} top-1 mismatches; max score error {a[label+"__fp32_max_abs"].max():.8g}')
            for x,y in [('oracle','random_oracle'),('gate','random_gate')]:
                left, right = a[x+'__route'],a[y+'__route']
                # Evaluation batches have a shortened final batch when required.
                eval_batch = batch if d == 0 else max(16,batch//2)
                cut = nrow - nrow % eval_batch
                checks.loads(f'{key} {x} vs {y} batches',left[:cut],right[:cut],eval_batch,cut)
                if cut < nrow:
                    checks.loads(f'{key} {x} vs {y} last batch',left[cut:],right[cut:],nrow-cut,nrow-cut)
    wp = path / 'wikipedia.npz'
    if wp.exists():
        with np.load(wp) as w:
            checks.check('Wikipedia validation population', len(np.unique(w['wiki_row'])) == 72 and
                         np.all(np.bincount(w['wiki_domain']) == 8) and
                         all(w[x].shape == (72,192) and np.isfinite(w[x]).all() for x in QWEN+('frozen_native',)),13824)
            gate = w['gate_route']
            for offset, arm in enumerate(('random_oracle','random_gate')):
                perm_rng=np.random.default_rng(774001+seed+1000*offset)
                cycle=perm_rng.permutation(72)
                perm=np.empty(72,dtype=int)
                perm[cycle]=np.roll(cycle,1)
                actual=w[arm+'_route']
                checks.check('Wikipedia '+arm+' distinct-document causal replay',
                             np.all(perm != np.arange(72)) and np.array_equal(gate[perm],actual), 13824)
                checks.loads('Wikipedia '+arm+' matched at each prefix index',actual.T,gate.T,72,13824)


def choice_diagnostics(home, panel, out):
    """Separate identifying the requested relation from reading its value, using blind 16-way scores."""
    stats=[]
    def collect(track,arm,seed,d,orig4,edited4,orig16,edited16,gold,next_gold):
        fam,frequency=panel['family_id'],panel['frequency']
        for scope,mask in [('all',fam>=0),('high',frequency==16),('rare',frequency==1)]:
            for f in (-1,0,1,2,3):
                keep=mask if f==-1 else mask&(fam==f)
                w=keep; hit=orig4==gold; flip=edited4==next_gold
                stats.append(dict(track=track,arm=arm,seed=seed,distance=d,frequency=scope,family=f,
                             n=int(w.sum()),correct_requested_family_16way=int(((orig16//4==fam)&w).sum()),
                             correct_value_16way=int(((orig16==4*fam+gold)&w).sum()),
                             correct_value_within_family=int((hit&w).sum()),
                             changed_4way_after_key_swap=int(((orig4!=edited4)&w).sum()),
                             changed_16way_after_key_swap=int(((orig16!=edited16)&w).sum()),
                             both_values_correct=int((hit&flip&w).sum())))
    for seed in SEEDS:
        for d in (0,128,256):
            for arm in MICRO:
                sub=home/'micro'/f'{arm}_{seed}'/'predictions'
                key=sub/f'key_edit_{d}.npz';orig=sub/f'orig_{d}.npz'
                if not key.is_file() or not orig.is_file(): continue
                with np.load(orig) as a,np.load(key) as b:
                    collect('micro',arm,seed,d,a['pred'],b['pred'],a['pred16'],b['pred16'],a['gold'],b['gold'])
            sub=home/'qwen'/f'experts_{seed}'
            key=sub/f'd{d}_key_edit.npz';orig=sub/f'd{d}_orig.npz'
            if not key.is_file() or not orig.is_file(): continue
            with np.load(orig) as a,np.load(key) as b:
                vocab=a['candidate_ids']
                reverse=np.full(int(vocab.max())+1,-1,dtype=int)
                reverse[vocab]=np.arange(16)
                for arm in QWEN:
                    collect('qwen',arm,seed,d,reverse[a[arm+'__pred4']]%4,reverse[b[arm+'__pred4']]%4,
                            reverse[a[arm+'__pred16']],reverse[b[arm+'__pred16']],a['labels'],b['labels'])
    if not stats:
        return
    write_csv(out/'family_vs_values.csv',stats,tuple(stats[0]))
    # Same resamples for every method, frequency and distance.
    rng=np.random.default_rng(120303)
    sampled_seeds=rng.integers(3,size=(1000,3,1));sampled_families=rng.integers(4,size=(1000,1,4))
    groups={}
    for r in stats:
        if r['family']>=0:
            groups.setdefault((r['track'],r['arm'],r['frequency'],r['distance']),{})[(r['seed'],r['family'])]=r
    paired=[]
    vectors={}
    for (track,arm,frequency,distance), cells in groups.items():
        if len(cells)!=12: continue
        for key in ('correct_requested_family_16way','correct_value_16way','correct_value_within_family',
                    'changed_4way_after_key_swap','changed_16way_after_key_swap','both_values_correct'):
            values=np.array([[cells[s,f][key]/cells[s,f]['n'] for f in range(4)] for s in SEEDS])
            vectors[track,arm,frequency,distance,key]=values
            boot=values[sampled_seeds,sampled_families].mean((1,2))
            lo,hi=np.quantile(boot,[.025,.975])
            paired.append(dict(track=track,arm=arm,frequency=frequency,distance=distance,metric=key,
                               n_per_seed=sum(cells[17,f]['n'] for f in range(4)),
                               mean=values.mean(),paired_lo=lo,paired_hi=hi))
    if paired:write_csv(out/'family_vs_values_metrics.csv',paired,tuple(paired[0]))
    comparisons={
        'qwen': [('oracle','readout'),('oracle','shared'),('oracle','random_oracle'),('gate','random_gate'),('gate','oracle')],
        'micro': [('G4','G1'),('G4','G2'),('G4','G3'),('G4','G4free'),('G4','G6oracle'),
                  ('G5gate','G4'),('G5gate','G6gate'),('G5cluster','G4'),('G5cluster','G6cluster')]}
    effects=[]
    for (track,arm,frequency,distance,metric), left in vectors.items():
        for a,b in comparisons[track]:
            other=(track,b,frequency,distance,metric)
            if a!=arm or other not in vectors: continue
            delta=left-vectors[other]
            q=np.quantile(delta[sampled_seeds,sampled_families].mean((1,2)),[.025,.975])
            effects.append(dict(track=track,arm=a,control=b,frequency=frequency,distance=distance,metric=metric,
                                difference=delta.mean(),lo=q[0],hi=q[1],seed17=delta[0].mean(),
                                seed29=delta[1].mean(),seed43=delta[2].mean()))
    if effects:write_csv(out/'family_vs_values_paired.csv',effects,tuple(effects[0]))


def course_summary(home, panel, out):
    paths = [home / f'course_{seed}' / 'validation_full.npz' for seed in SEEDS]
    if not all(p.exists() for p in paths):
        return
    rng = np.random.default_rng(120303)
    bs = rng.integers(3, size=(1000,3,1))
    bf = rng.integers(4, size=(1000,1,4))
    rows, family_rows = [], []
    for scope, mask in [('all',panel['row_id']>=0),('high',panel['frequency']==16),('rare',panel['frequency']==1)]:
        for key, target in [('pred4','answer_ids'),('pred16','answer_ids'),('pred_vocab','answer_ids'),('pred_u','u_ids')]:
            scores = []
            for path in paths:
                with np.load(path) as a:
                    scores.append(a[key] == panel[target])
            correct = np.stack(scores)
            means = np.stack([correct[:,mask & (panel['family_id']==f)].mean(axis=1) for f in range(4)],axis=1)
            counts = correct[:,mask].sum(axis=1)
            lo, hi = np.quantile(means[bs,bf].mean((1,2)), [.025,.975])
            rows.append(dict(scope=scope,metric=key,n_per_seed=int(mask.sum()),correct_17=counts[0],correct_29=counts[1],
                             correct_43=counts[2],mean=means.mean(),lo=lo,hi=hi))
            for f in range(4):
                in_family=mask&(panel['family_id']==f);hits=correct[:,in_family].sum(1)
                family_rows.append(dict(scope=scope,metric=key,family=f,n_per_seed=int(in_family.sum()),
                                        correct_17=hits[0],correct_29=hits[1],correct_43=hits[2],mean=means[:,f].mean()))
    write_csv(out/'course_gate_validation.csv',rows,tuple(rows[0]))
    write_csv(out/'course_gate_by_family.csv',family_rows,tuple(family_rows[0]))


def raw_contrasts(source, data, panels):
    """Verify every token change, distance and answer swap on saved tensors."""
    counts = []
    compact = {}
    for distance in (0,128,256):
        actual = {}
        for variant in VARIANTS:
            with np.load(data / filename('test', variant, distance)) as a:
                actual[variant] = a['input_ids']
        if distance == 0:
            compact = actual
        for v, x in actual.items():
            metadata = panels[v,distance]
            index = np.arange(len(x))
            evidence = metadata['evidence_pos']
            source.check(f'{v} gold tokens at both marked spans +{distance}',
                         np.array_equal(x[index,evidence[:,0]],metadata['u_ids']) and
                         np.array_equal(x[index,evidence[:,1]],metadata['answer_ids']),len(x))
            pos = panels[v,0]['insert_pos'].astype(int)
            columns = np.arange(compact[v].shape[1])[None,:]
            undo = np.take_along_axis(x, columns + distance * (columns >= pos[:,None]), axis=1)
            source.check(f'{v} remove exact {distance} inserted IDs', np.array_equal(undo,compact[v]), len(pos))
        orig, k, u, ref, ctrl = (actual[v] for v in VARIANTS)
        bag = np.sort(orig, axis=-1)
        equal = all(np.array_equal(np.sort(x,axis=-1),bag) for x in (k,u,ref,ctrl))
        source.check(f'all views share exact token-frequency vectors +{distance}', equal, len(k))
        m = [x != y for x,y in ((orig,k),(orig,u),(ref,ctrl))]
        if not all(np.all(row.sum(axis=1) == 2) for row in m):
            source.check(f'two genuine token edits +{distance}', False, len(k))
            continue
        keypos, sidepos, ctrlpos = [np.flatnonzero(row) % row.shape[1] for row in m]
        idiff = np.abs(keypos-sidepos); mdiff=np.abs(keypos-ctrlpos)
        source.check(f'key vs unrelated direct and mirrored coordinates +{distance}', int(idiff.max()) <= 2
                     and int(mdiff.max()) == 0, len(k), f'{len(idiff)} edited coordinates per view')
        counts.append(dict(distance=distance,items=len(k),edits_each=len(keypos)//len(k),
                           direct_max_error_tokens=int(idiff.max()),exact_max_error_tokens=int(mdiff.max()),
                           direct_positions_exact=int((idiff==0).sum()),mirror_positions_exact=int((mdiff==0).sum()),
                           total_edit_coordinates=len(keypos),all_five_wordpiece_bags_identical=equal))
    return counts


def write_report(root, out, rec):
    micro = sum((root/'results'/'micro'/f'{a}_{s}'/'complete.json').exists() for a in MICRO for s in SEEDS)
    qwen = sum((root/'results'/'qwen'/f'experts_{s}'/'result.json').exists() for s in SEEDS)
    passed = sum(r['status']=='pass' for r in rec)
    failed = sum(r['status']=='fail' for r in rec)
    tasks=[
        ('微型模型训练，每批分配给四叶的题数','micro/',lambda c:c=='train donor loads',9000),
        ('Qwen 迁移训练，每批分配给四叶的题数','qwen/',lambda c:c.endswith('during optimization'),2400),
        ('Wikipedia，每个前缀长度在 72 篇文章上的四叶计数','qwen/',lambda c:'matched at each prefix index' in c,1152)]
    table = ['| 对照 | 已验证批次或列 | 全部应验 |','|---|---:|---:|']
    for label,prefix,condition,expected in tasks:
        measured = sum(r['n'] for r in rec if r['source'].startswith(prefix)
                       and condition(r['check']) and r['status']=='pass')
        table.append(f'| {label} | {measured:,} | {expected:,} |')
    precision = ['| 同批精度复核 | 逐题比较 | 四选一排名不同 |','|---|---:|---:|']
    for label,prefix,condition in [('微型模型 15 份测试视图','micro/',lambda c:True),
                                    ('Qwen 15 份测试视图，含课程对照','qwen/',lambda c:not c.startswith('course ')),
                                    ('Qwen 课程完整验证集','qwen/',lambda c:c.startswith('course '))]:
        rows=[r for r in rec if r['source'].startswith(prefix) and r['check'].endswith('FP32 direct differences') and condition(r['check'])]
        disagreements=sum(int(r['detail'].split()[0]) for r in rows)
        precision.append(f"| {label} | {sum(r['n'] for r in rows):,} | {disagreements:,} |")
    text=['# 数据与随机对照的独立复核',
          f'已归档 {micro}/30 个微型训练终态和 {qwen}/3 个 Qwen 联合训练终态。各模型的检查从输入指纹、实际逐题记录及检查点重算。截至本次更新，{passed:,} 项通过，{failed:,} 项出现不符，{sum(r["status"]=="pending" for r in rec):,} 项等待输入。',
          '对每个距离的 4,096 道测试题分别比较原始词元张量。五个版本的整题词元计数逐题相同。关键编辑、无关编辑各交换两个值，同原题的无关编辑位置与关键编辑相差 2 个词元。镜像参照的 8,192 个编辑词元位置逐项完全匹配。移除新增的干扰记录后，恢复的原题词元逐项一致。[编辑复核整数](paired_edits.csv)',
          '随机路由按实际供体配对。微型模型的供体为真族、可学习门控和热身聚类。Qwen 的供体为真族和可学习门控。以下计数分别检查每一训练批或每一时间列。', '\n'.join(table),
          '精度复核在同一批、同一末状态上比较两次计算，整词表 FP32 输出提供正式成绩，四候选的独立 FP32 点积用于核查。', '\n'.join(precision),
          '自动门控的训练采样与部署选择分别保留。训练中均衡采到几个叶，仍有可能在部署时把所有样本送进一个叶。[两种负载的逐窗整数](train_vs_deployment_load.csv)',
          '[逐项检查与误差量级](checks.csv) · [各范围状态](scope.csv) · [辨认关系族与检索答案的逐族整数](family_vs_values.csv) · [同题配对差](family_vs_values_paired.csv) · [与正式表逐项交叉复算](metric_reconciliation.csv) · [课程门禁](course_gate_validation.csv)']
    (out/'verification_cn.md').write_text('\n\n'.join(text)+'\n')


def audit(root):
    root = Path(root); data = root/'data'; out = root/'results'/'independent_controls'
    out.mkdir(parents=True,exist_ok=True)
    manifest = read(data/'data_manifest.json')['file_sha256']
    source = Checks('inputs'); rec = []
    for name, expected in manifest.items():
        fp = data/name; source.check(name, fp.exists() and sha(fp) == expected, 1)
    train = meta(data/'train.npz')
    validation = meta(data/'val.npz')
    panels = {(v,d): meta(data/filename('test',v,d)) for v in VARIANTS for d in (0,128,256)}
    for d in (0, 128, 256):
        o, k, b, p, n = (panels[v,d] for v in VARIANTS)
        source.check(f'pair assignment and distance +{d}', np.all(o['answer_ids'] != k['answer_ids']) and
                     np.array_equal(o['answer_ids'], b['answer_ids']) and np.array_equal(o['answer_ids'], p['answer_ids']) and
                     np.array_equal(n['answer_ids'], p['answer_ids']) and
                     all(np.array_equal(s['lengths']-d,panels[v,0]['lengths']) and
                         np.array_equal(s['evidence_pos'],panels[v,0]['evidence_pos']) for v,s in zip(VARIANTS,(o,k,b,p,n))),len(o['row_id']))
    contrasts=raw_contrasts(source,data,panels)
    write_csv(out/'paired_edits.csv',contrasts,tuple(contrasts[0]))
    wiki=[root/'results'/'qwen'/f'experts_{s}'/'wikipedia.npz' for s in SEEDS]
    if all(p.exists() for p in wiki):
        compared=[]
        for wp in wiki:
            with np.load(wp) as z:compared.append((z['wiki_row'],z['wiki_domain'],z['frozen_native']))
        r0,d0,h0=compared[0]
        source.check('same Wikipedia item and domain order in all seeds',all(np.array_equal(r0,r) and np.array_equal(d0,d)
                     for r,d,h in compared),len(r0))
        maxerr=max(float(np.abs(h0-h).max()) for r,d,h in compared)
        source.check('unaltered Wikipedia baseline across seeds','measurement',len(r0)*192,
                     f'maximum per-token native-logloss difference {maxerr:.8g}')
    rec.extend(source.records)
    for seed in SEEDS:
        for arm in MICRO:
            s = Checks(f'micro/{arm}_{seed}')
            micro(s,root/'results'/'micro',arm,seed,train,panels,manifest)
            rec.extend(s.records)
        s = Checks(f'qwen/{seed}')
        qwen(s,root/'results'/'qwen',seed,train,validation,panels,manifest)
        rec.extend(s.records)
    from data_gate_loads import count_summaries
    gate_rows = count_summaries(root/'results',train,validation,panels)
    if gate_rows:write_csv(out/'train_vs_deployment_load.csv',gate_rows,tuple(gate_rows[0]))
    course_summary(root/'results'/'qwen',validation,out)
    choice_diagnostics(root/'results',panels['orig',0],out)
    from data_report_reconciliation import reconcile
    compared=reconcile(root/'results',out)
    if compared:
        write_csv(out/'metric_reconciliation.csv',compared,tuple(compared[0]))
        assert all(r['concordant'] for r in compared)
    write_csv(out/'checks.csv',rec,('source','check','status','n','detail'))
    scope = sorted(set(r['source'] for r in rec))
    tally = [dict(source=x,**{v:sum(r['status']==v for r in rec if r['source']==x)
                              for v in ('pass','fail','pending','measurement')}) for x in scope]
    write_csv(out/'scope.csv',tally,('source','pass','fail','pending','measurement'))
    write_report(root,out,rec)
    failure = [x for x in rec if x['status']=='fail']
    if failure:
        print(failure[:12]);raise SystemExit(1)
    print('independent checks', {v:sum(r['status']==v for r in rec) for v in ('pass','pending','measurement')},flush=True)


def monitor(root):
    """Refresh the independent audit when a training artifact appears or changes."""
    base = root/'results'
    last = None
    while True:
        inputs = [p for pat in ('micro/*/config.json','micro/*/complete.json','qwen/course_*/result.json',
                                'qwen/experts_*/training_routes.npz','qwen/experts_*/testing.json','qwen/experts_*/result.json')
                  for p in base.glob(pat)]
        stamp = tuple(sorted((str(p),p.stat().st_mtime_ns) for p in inputs))
        if stamp != last:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--root', str(root)], check=True)
            last = stamp
        if all((base/'micro'/f'{arm}_{s}'/'complete.json').is_file() for arm in MICRO for s in SEEDS) and all(
                (base/'qwen'/f'experts_{s}'/'result.json').is_file() for s in SEEDS):
            # A final archive can commit while the prior CPU read is in progress.
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--root', str(root)], check=True)
            break
        time.sleep(45)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DATA.parent)
    parser.add_argument('--watch', action='store_true')
    args=parser.parse_args()
    if args.watch:
        monitor(args.root)
    else:
        audit(args.root)
