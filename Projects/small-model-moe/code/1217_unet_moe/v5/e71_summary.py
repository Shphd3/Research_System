"""Summarize sealed E71 finite interventions without loading models or corpus arrays."""
import argparse
import csv
from pathlib import Path
import shutil

import numpy as np


KINDS = range(4)
SIDES = ('source', 'target')
PARENTS = {'e70a2': 2841, 'e70b': 2842}
STEPS = (128, 512, 1024, 1536, 2048)
LAYERS = 6
PARTS = ('q', 'k', 'v', 'o', 'ffn', 'router')
MERGED_PARTS = ('qk', 'v', 'o', 'ffn', 'router')
MODULES = tuple(f'l{layer}.{part}' for layer in range(LAYERS) for part in (*PARTS, 'qk'))
GROUPS = (*MODULES, 'body', 'rest', 'all')
WRITES = ('normalized', 'adam', 'zero')
ACTIONS = (*WRITES, 'info')
PAIRS = ('AC', 'CA', 'AA', 'CC', 'AB', 'CB', 'BA', 'BC', 'AD', 'DA', 'CD', 'DC')
T_CRITICAL = 2.571


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def panel_shape(panel, first_block, *, blocks=6, samples=24):
    """Require the archived block, kind, sample order before reshaping effects."""
    shape = (blocks, len(KINDS), samples)
    assert len(panel['line']) == np.unique(panel['line']).size == np.prod(shape)
    for axis, (name, values) in enumerate((('block', first_block + np.arange(blocks)),
                                          ('kind', np.arange(len(KINDS))), ('sample', np.arange(samples)))):
        expected = np.broadcast_to(np.expand_dims(values, tuple(i for i in range(3) if i != axis)), shape)
        np.testing.assert_array_equal(panel[name], expected.ravel(), err_msg=name)
    return shape


def check_panels(reference, fold, panels, lines):
    """Keep the exact archived row order across checkpoints and model starts."""
    combined = np.concatenate([panels[side]['line'] for side in SIDES])
    assert np.unique(combined).size == len(combined), 'source and target share a line'
    if fold in reference:
        for side in SIDES:
            expected, actual = reference[fold][side], panels[side]
            assert actual.keys() == expected.keys()
            for name, values in expected.items():
                assert actual[name].dtype == values.dtype, (side, name)
                np.testing.assert_array_equal(actual[name], values, err_msg=f'{side}.{name}')
    else:
        for other in lines.values():
            assert not np.intersect1d(other, combined).size, 'folds share a corpus line'
        reference[fold], lines[fold] = panels, combined


def _keys(groups, actions):
    return {(group, action, source) for group in groups for action in actions
            for source in ((-1,) if action == 'zero' else KINDS)}


def read_arms(effects, csv_rows, shape, groups=GROUPS):
    """Validate the complete effect grid and reconcile raw rows with every CSV cell."""
    expected = _keys(groups, WRITES)
    keys = list(zip(effects['group'].tolist(), effects['action'].tolist(), effects['source'].tolist(), strict=True))
    assert len(keys) == len(expected) and set(keys) == expected, 'incomplete or duplicate effect arms'
    n = int(np.prod(shape))
    gain, switched, baseline = (effects[key] for key in ('gain', 'switched', 'baseline_nll'))
    assert gain.shape == (len(keys), n) and switched.shape == (len(keys), n, LAYERS)
    assert switched.dtype == np.bool_ and baseline.shape == (n,)
    assert np.isfinite(baseline).all() and np.isfinite(gain).all() and (baseline >= 0).all()
    written = baseline.astype(np.float64) - gain
    assert (written >= -2e-7).all(), 'reconstructed written CE is negative'
    rows = {}
    for row in csv_rows:
        key = (row['group'], row['action'], int(row['source']), int(row['target']))
        assert key not in rows, ('duplicate metrics row', key)
        rows[key] = row
    assert rows.keys() == {(*key, j) for key in keys for j in KINDS}, 'incomplete or extra metrics rows'
    arms = {}
    for i, key in enumerate(keys):
        values, routes = gain[i].astype(np.float64).reshape(shape), switched[i].reshape(*shape, LAYERS)
        cells = [rows[(*key, j)] for j in KINDS]
        np.testing.assert_allclose([float(row['gain']) for row in cells], values.mean(axis=(0, 2)),
                                   atol=2e-7, rtol=2e-6, err_msg=str(key))
        rate = routes.mean(axis=(0, 2))
        np.testing.assert_allclose([float(row['route_switch']) for row in cells], rate.mean(axis=-1),
                                   atol=4e-8, rtol=0, err_msg=str(key))
        np.testing.assert_allclose([[float(row[f'route_switch_l{layer}']) for layer in range(LAYERS)] for row in cells],
                                   rate, atol=4e-8, rtol=0, err_msg=str(key))
        arm = dict(gain=values, route_switch=rate.mean(axis=-1))
        for name, column in (('linear', 'first_order'), ('cosine', 'cosine'), ('dot', 'grad_dot'),
                             ('source_grad_norm', 'source_grad_norm'), ('target_grad_norm', 'target_grad_norm'),
                             ('norm', 'update_norm')):
            if key[1] == 'zero' and name in ('cosine', 'dot', 'source_grad_norm'):
                assert all(row[column] == '' for row in cells)
                arm[name] = None
            else:
                arm[name] = np.asarray([float(row[column]) for row in cells])
                assert np.isfinite(arm[name]).all(), (key, column)
        arm['parameter_count'] = int(cells[0]['parameter_count'])
        assert arm['parameter_count'] > 0
        assert all(int(row['parameter_count']) == arm['parameter_count'] for row in cells)
        assert (arm['norm'] == arm['norm'][0]).all() and arm['norm'][0] >= 0
        arms[key] = arm
    for group in groups:
        zero = arms[group, 'zero', -1]
        for i in KINDS:
            adam = arms[group, 'adam', i]
            arms[group, 'info', i] = dict(adam, gain=adam['gain'] - zero['gain'],
                                         linear=adam['linear'] - zero['linear'], norm=None, route_switch=None)
    return arms


def interval(block_means):
    mean = float(block_means.mean())
    radius = T_CRITICAL * float(block_means.std(ddof=1)) / np.sqrt(len(block_means))
    return mean, mean - radius, mean + radius


def transfer_rows(meta, arms):
    for (group, action, i), arm in arms.items():
        blocks = arm['gain'].mean(axis=2)
        for j in KINDS:
            gain, lo, hi = interval(blocks[:, j])
            yield dict(**meta, group=group, action=action, source=i, target=j, gain=gain, lo=lo, hi=hi,
                       parameter_count=arm['parameter_count'],
                       **{name: None if arm[name] is None else float(arm[name][j]) for name in
                          ('linear', 'cosine', 'dot', 'norm', 'source_grad_norm', 'target_grad_norm', 'route_switch')})


def contrast_rows(meta, arms, groups=GROUPS):
    for group in groups:
        for action in ('normalized', 'adam', 'info'):
            pairs = {pair: arms[group, action, ord(pair[0]) - ord('A')]['gain'][:, ord(pair[1]) - ord('A'), :]
                     for pair in PAIRS}
            aa, cc, ac, ca = (pairs[key] for key in ('AA', 'CC', 'AC', 'CA'))
            delta = ((aa + cc - ac - ca) / 2).mean(axis=1)
            mean, lo, hi = interval(delta)
            passes = (aa > 0) & (cc > 0) & (ac < 0) & (ca < 0)
            yield dict(**meta, group=group, action=action, contrast=mean, lo=lo, hi=hi,
                       simultaneous_sign_fraction=float(passes.mean()), n_pairs=passes.size,
                       **{pair: float(values.mean(axis=1).mean()) for pair, values in pairs.items()})


def locality_rows(meta, arms):
    for action in ('adam', 'info', 'zero'):
        for i in ((-1,) if action == 'zero' else KINDS):
            group = {name: arms[name, action, i] for name in GROUPS}
            linear = {name: row['linear'] for name, row in group.items()}
            gain = {name: row['gain'].mean(axis=(0, 2)) for name, row in group.items()}
            for layer in range(LAYERS):
                q, k, qk = (f'l{layer}.{part}' for part in ('q', 'k', 'qk'))
                np.testing.assert_allclose(linear[qk], linear[q] + linear[k], atol=1e-10, rtol=1e-8,
                                           err_msg=f'{action} source={i} layer={layer}')
                assert group[qk]['parameter_count'] == group[q]['parameter_count'] + group[k]['parameter_count']
            fields = {}
            for metric, values in (('gain', gain), ('linear', linear)):
                separate = sum(values[f'l{layer}.{part}'] for layer in range(LAYERS) for part in PARTS)
                merged = sum(values[f'l{layer}.{part}'] for layer in range(LAYERS) for part in MERGED_PARTS)
                body_rest = values['body'] + values['rest']
                if metric == 'linear':
                    for estimate in (body_rest, separate + values['rest'], merged + values['rest']):
                        np.testing.assert_allclose(values['all'], estimate, atol=1e-10, rtol=1e-8,
                                                   err_msg=f'{action} source={i} partition')
                    assert group['all']['parameter_count'] == group['body']['parameter_count'] + group['rest']['parameter_count']
                    assert group['body']['parameter_count'] == sum(group[f'l{layer}.{part}']['parameter_count']
                                                                    for layer in range(LAYERS) for part in PARTS)
                fields.update({f'{name}_{metric}': values[name] for name in ('all', 'body', 'rest')})
                fields.update({f'separate_{metric}': separate, f'merged_qk_{metric}': merged,
                               f'body_plus_rest_{metric}': body_rest, f'separate_plus_rest_{metric}': separate + values['rest'],
                               f'merged_qk_plus_rest_{metric}': merged + values['rest']})
            for j in KINDS:
                yield dict(**meta, action=action, source=i, target=j,
                           **{key: float(values[j]) for key, values in fields.items()})


def summary_rows(meta, arms):
    for action in ACTIONS:
        selected = [arm for (group, kind, _), arm in arms.items() if group in MODULES and kind == action]
        gain = np.concatenate([arm['gain'].mean(axis=(0, 2)) for arm in selected])
        linear = np.concatenate([arm['linear'] for arm in selected])
        correlation = float(np.corrcoef(gain, linear)[0, 1]) if np.ptp(gain) and np.ptp(linear) else None
        yield dict(**meta, action=action, cells=len(gain), pearson=correlation,
                   sign_agreement=float((np.sign(gain) == np.sign(linear)).mean()))


def verify_inputs(u, root, config, inputs):
    """Verify upstream manifest bindings without reading raw arrays or checkpoints."""
    parent, step = config['parent'], config['step']
    paths = dict(parent=root / 'analysis' / parent, corpus=root / 'inputs/dclm', triples=root / 'analysis/t3triples')
    assert inputs.keys() == paths.keys()
    manifests = {}
    for name, folder in paths.items():
        binding = inputs[name]
        assert Path(binding['path']) == folder
        path = folder / 'manifest.json'
        assert u.sha(path) == binding['manifest_sha256']
        manifest = u.read(path)
        assert binding['files'] == {file: manifest['files'][file] for file in binding['files']}
        assert u.sha(path) == binding['manifest_sha256']
        manifests[name] = manifest
    corpus = inputs['corpus']
    assert manifests['corpus']['id'] == corpus['id']
    assert {'train.npy', 'train_index.npy', 'groups.npy', 'counts.npy'} <= corpus['files'].keys()
    triples = manifests['triples']
    assert triples['kind'] == 'v5_lexical_triples' and triples['input'] == {key: corpus[key] for key in
                                                                          ('id', 'manifest_sha256', 'files')}
    assert {'source.npz', 'target.npz', 'token_blocks.npy'} <= inputs['triples']['files'].keys()
    assert (triples['config']['blocks'], triples['config']['n'], triples['split_rows']) == (12, 24, 864)
    upstream = manifests['parent']
    saved = config['checkpoint_config']
    assert upstream['kind'] == 'v5_e70_train' and saved == upstream['config']
    assert saved['seed'] == PARENTS[parent] and saved['arch']['depth'] == LAYERS
    assert saved['asset_hash'] == upstream['input']['manifest_sha256'] == corpus['manifest_sha256']
    stage = upstream['stages'][STEPS.index(step)]
    checkpoint = f'train/{"final.pt" if step == STEPS[-1] else f"step{step}.pt"}'
    assert (stage['step'], stage['tokens'], stage['checkpoint'], stage['fingerprint']) == (
        step, config['tokens'], checkpoint, config['checkpoint_fingerprint'])
    assert stage['sha'] == inputs['parent']['files'][checkpoint]
    assert {'stages.json', 'train/config.json'} <= inputs['parent']['files'].keys()


def open_run(u, tag):
    folder = u.ROOT / 'analysis' / tag
    path = folder / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_e71_direct'
    files = manifest['files']
    assert {'config.json', 'finish.json', 'calibration.json', 'effects.npz', 'metrics.csv',
            'source.npz', 'target.npz'} <= files.keys()
    u.check_files(folder, files)
    assert {'e71_direct.py', 'e71_dynamics.py'} <= manifest['code'].keys()
    assert all(files[f'src/{name}'] == value for name, value in manifest['code'].items())
    assert manifest['row_order'] == 'block, kind, sample' and manifest['gain'] == 'baseline CE minus written CE'
    config, finish = (u.read(folder / f'{name}.json') for name in ('config', 'finish'))
    assert config == manifest['config']
    assert len(config['groups']) == len(GROUPS) and set(config['groups']) == set(GROUPS)
    fold, step = config['fold'], config['step']
    assert fold in (0, 1) and step in STEPS and config['parent'] in PARENTS
    assert config['coordinate'] == 'completed_optimizer_updates'
    assert finish['step'] == step and finish['tokens'] == config['tokens'] == step * 8192
    assert len(set(finish['lr'])) == 1
    verify_inputs(u, u.ROOT, config, manifest['inputs'])
    panels = {side: read_arrays(folder / f'{side}.npz') for side in SIDES}
    for number, side in enumerate(SIDES):
        shape = panel_shape(panels[side], 6 * ((fold + number) % 2))
    with (folder / 'metrics.csv').open(newline='') as handle:
        arms = read_arms(read_arrays(folder / 'effects.npz'), csv.DictReader(handle), shape)
    assert u.sha(path) == digest
    meta = dict(run=tag, parent=config['parent'], fold=fold, step=step, lr=finish['lr'][0])
    binding = dict(path=str(path), manifest_sha256=digest, inputs=manifest['inputs'], code=manifest['code'])
    return meta, panels, arms, binding


README = '''# E71 update transfer

A is a tail target absent from the visible prefix. B has seen the tail target without the earlier pair. C has seen the pair. D is the position-matched common control. IDs 0–3 map to A–D. Source -1 identifies the shared zero-data AdamW write. Each source class contributes one aggregate gradient. Targets are matched by block and sample.

`transfer.csv` reports gain in nats per target as baseline CE minus written CE. It weights the six target word blocks equally. The descriptive bounds are block mean ± 2.571 × sample SD / √6, conditional on the fixed source write and sampled blocks. `linear` is −target gradient dot displacement. `norm` is the actual displacement norm. `route_switch` averages the changed unordered Top-2 indicator over target rows and layers. `info` subtracts the matching zero write row by row and subtracts its linear prediction. Its norm and route rate are blank. Cosine and dot for `info` describe the source and target gradients, as for raw Adam.

`contrasts.csv` computes (AA + CC − AC − CA)/2 within the matched block and sample before applying the same interval to block means. The sign fraction requires AA and CC positive and AC and CA negative at the same block and sample. A source-free zero write has no source contrast.

`locality.csv` gives actual gains and linear predictions for all, body, rest and two disjoint sums of local slices. `separate` uses q, k, v, o, ffn and router. `merged_qk` substitutes qk for q and k. The linear sums are checked against the full write. Finite gains can differ when displacements interact. Independently normalized writes are excluded from the partition comparison.

`summary.csv` reports Pearson correlation and exact sign agreement across the 42 layer-module by source by target cells within each run and action. Zero uses one source-free row per target per module. Constant inputs leave Pearson blank. The 42 modules include q, k and qk, so these descriptive cells are dependent.
'''


def run(tag, tags):
    import universal as u

    assert tag.isidentifier() and all(name.isidentifier() and name != tag for name in tags)
    assert tags and len(tags) == len(set(tags))
    reference, lines, sources = {}, {}, {}
    tables = {name: [] for name in ('transfer', 'contrasts', 'locality', 'summary')}
    coordinates = set()
    shared_inputs = None
    for name in tags:
        meta, panels, arms, binding = open_run(u, name)
        coordinate = tuple(meta[key] for key in ('parent', 'fold', 'step'))
        assert coordinate not in coordinates, ('duplicate run coordinate', coordinate)
        coordinates.add(coordinate)
        common = {key: binding['inputs'][key] for key in ('corpus', 'triples')}
        if shared_inputs is None:
            shared_inputs = common
        assert common == shared_inputs, 'runs use different corpus or T3 receipts'
        check_panels(reference, meta['fold'], panels, lines)
        sources[name] = binding
        for table, rows in (('transfer', transfer_rows(meta, arms)), ('contrasts', contrast_rows(meta, arms)),
                            ('locality', locality_rows(meta, arms)), ('summary', summary_rows(meta, arms))):
            tables[table].extend(rows)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        with (out / f'{name}.csv').open('x', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / 'README.md').write_text(README, encoding='utf-8')
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    code = {}
    for path in (script, script.with_name('test_e71_summary.py'), Path(u.__file__).resolve()):
        code[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == code[path.name]
    for binding in sources.values():
        assert u.sha(Path(binding['path'])) == binding['manifest_sha256']
    u.seal(out, dict(kind='v5_e71_summary', sources=sources, code=code, numpy=np.__version__,
                     interval=dict(blocks=6, t_critical=T_CRITICAL, ddof=1)))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.runs)


if __name__ == '__main__':
    main()
