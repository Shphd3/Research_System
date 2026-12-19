"""Replay blockwise recombinations of the frozen C1-R endpoints on CPU."""
import argparse
import csv
from itertools import product
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import qk_confirmation as confirmation
import qk_core as core
import qk_data as data
import qk_gain as gain
import qk_report as report
import qk_run as runner


PANELS = ('old_seen', 'old_held')
MASKS = tuple(product((0, 1), repeat=3))
COMPONENTS = (('A', 'B', 'gate.head.weight', 'gate.head.bias'), ('Q', 'K'), ('V',))
FROZEN = ('Q0', 'K0', 'W')
ENDPOINTS = (('joint', runner.JOINT), ('final', data.STEPS))
STATE_KEYS = set(FROZEN).union(*COMPONENTS)
COUNTS = ('correct_to_wrong', 'wrong_to_correct', 'switches', 'switches_and_wrong', 'switches_correct_to_wrong')


def mask_label(mask):
    return 'm' + ''.join(map(str, mask))


def combine(joint, final, mask):
    assert mask in MASKS and joint.keys() == final.keys() == STATE_KEYS
    for name in STATE_KEYS:
        assert joint[name].shape == final[name].shape and joint[name].dtype == final[name].dtype, name
    for name in FROZEN:
        torch.testing.assert_close(joint[name], final[name], atol=0, rtol=0)
    result = {name: joint[name] for name in FROZEN}
    for flag, names in zip(mask, COMPONENTS, strict=True):
        endpoint = (joint, final)[flag]
        result.update({name: endpoint[name] for name in names})
    return result


@torch.no_grad()
def hard_routes(model, x):
    """Use the same gate scores and ties as hard inference, with only visible cues."""
    a, b = x[..., 42] - 71, x[..., 43] - 83
    gate = model.gate(model.A[a.flatten()] * model.B[b.flatten()])
    log_gate = gate if model.spec['split'] else gate.log_softmax(-1)
    return log_gate.argmax(-1).reshape(a.shape).numpy()


def flips(before, after, switched):
    assert before.shape == after.shape == switched.shape
    lost = before & ~after
    return dict(correct_to_wrong=int(lost.sum()), wrong_to_correct=int((~before & after).sum()),
                switches=int(switched.sum()), switches_and_wrong=int((switched & ~after).sum()),
                switches_correct_to_wrong=int((switched & lost).sum()))


def mask_metrics(metrics, pred, clean, routes, baseline_pred, baseline_routes, warm_risk):
    assert pred.shape == clean.shape == routes.shape == baseline_pred.shape == baseline_routes.shape
    assert pred.ndim == 2 and pred.shape[0] == len(metrics) == 4
    before, after, switched = baseline_pred == clean, pred == clean, routes != baseline_routes
    e0, *tail = metrics
    risk = [row['risk'] for row in tail]
    accuracy = [row['accuracy'] for row in tail]
    result = dict(e0_warm_risk=warm_risk, e0_risk=e0['risk'], e0_accuracy=e0['accuracy'],
                  tail_risk=float(np.mean(risk)), tail_accuracy=float(np.mean(accuracy)),
                  tail_worst_risk=max(risk), tail_worst_accuracy=min(accuracy),
                  tail_ok=max(risk) <= report.TAIL_R and min(accuracy) >= report.TAIL_ACC,
                  e0_protected=e0['accuracy'] >= report.BASE_ACC and e0['risk'] <= warm_risk + report.PROTECTION_MARGIN)
    for e, point in enumerate(metrics):
        assert point['n'] == pred.shape[1]
        result.update({f'e{e}_{key}': point[key] for key in ('n', 'risk', 'accuracy', 'attn_acc', 'attn_mass', 'nll')})
        result.update({f'e{e}_{key}': value for key, value in flips(before[e], after[e], switched[e]).items()})
    for name, subset in (('all', slice(None)), ('tail', slice(1, None))):
        result[name + '_n'] = int(before[subset].size)
        result.update({name + '_' + key: value for key, value in flips(before[subset], after[subset], switched[subset]).items()})
    return result


def read_c1(root, label, worlds, u):
    path = root / 'manifest.json'
    sha = u.sha(path)
    manifest = confirmation.checked_manifest(path, sha, u)
    assert manifest['kind'] == 'v5_qk_confirmation' and manifest['settings']['cohort'] == 'fresh'
    assert 'world.csv' in manifest['files']
    u.check_files(root, manifest['files'])
    with (root / 'world.csv').open(newline='') as handle:
        rows = [confirmation.read_row(row) for row in csv.DictReader(handle) if row['label'] == label]
    index = confirmation.exact_index(rows, worlds, (label,))
    for row in rows:
        assert (row['source'], row['data'], row['mode']) == ('q10a', 'v5fresh', 'gain')
        row['joint'] = confirmation.BOOL[row['joint']]
        assert row['joint'] == confirmation.confirmation(row)['joint']
    return index, manifest, dict(path=str(path), sha256=sha)


def read_endpoint(path, cfg, step, record, model):
    saved = torch.load(path, weights_only=False, map_location='cpu')
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == step, path
    assert saved['tokens'] == data.BATCH * step, path
    state = saved['model']
    assert state.keys() == STATE_KEYS and all(torch.isfinite(value).all() for value in state.values()), path
    model.load_state_dict(state, strict=True)
    assert runner.weights_hash(model) == saved['weights_sha256'] == record['weights_sha256'], path
    assert runner.weights_hash(model, canonical=True) == saved['canonical_sha256'] == record['canonical_sha256'], path
    return state


def check_replay(panel_name, step, metrics, scored, snapshots, recorded):
    idx, = np.flatnonzero(snapshots[panel_name + '_steps'] == step)
    for key, values in scored.items():
        np.testing.assert_array_equal(values, snapshots[f'{panel_name}_{key}'][idx],
                                      err_msg=f'{panel_name}, step {step}, {key}')
    for e, point in enumerate(metrics):
        expected = recorded[step, panel_name, e]
        assert point['n'] == expected['n']
        np.testing.assert_allclose([point[k] for k in report.STAT_FIELDS], [expected[k] for k in report.STAT_FIELDS],
                                   atol=1e-12, rtol=0, err_msg=f'{panel_name}, step {step}, function {e}')


@torch.no_grad()
def replay_world(raw_root, raw, dataset_root, dataset, dataset_sha, item, record, row, u):
    world, label = row['world'], row['label']
    dirname = f'w{world}_{label}'
    assert record['dir'] == dirname and row['stream'] == record['stream_sha256']
    assert row['warm_sha'] == record['warm_sha256']
    assert row['joint_sha'] == record['joint']['weights_sha256']
    assert row['joint_canonical_sha'] == record['joint']['canonical_sha256']
    relative = 'train/' + dirname
    folder = raw_root / relative
    names = ('config.json', 'metrics.json', 'metrics.csv', 'snapshots.npz',
             *(name + suffix for name, _ in ENDPOINTS for suffix in ('.pt', '_gate.npz')))
    files = {f'{relative}/{name}': raw['files'][f'{relative}/{name}'] for name in names}
    u.check_files(raw_root, files)
    assert files[f'{relative}/metrics.json'] == row['metrics_sha256']
    metrics_json = u.read(folder / 'metrics.json')
    cfg = u.read(folder / 'config.json')
    assert cfg == metrics_json['config'] and metrics_json['step'] == data.STEPS
    assert metrics_json['tokens'] == data.STEPS * data.BATCH
    arm = cfg['arm']
    assert (cfg['world'], cfg['data'], arm['label'], arm['mode'], arm['d'], arm['c']) == (
        world, row['data'], label, 'gain', row['d'], row['c'])
    assert arm['spec']['read'] == 'hard'
    assert cfg['warm_sha256'] == row['warm_sha'] == metrics_json['warm']['warm_sha256']
    assert cfg['data_manifest_sha256'] == row['data_manifest_sha256'] == dataset_sha
    filename = f'w{world}.npz'
    assert item['file'] == filename
    assert item['sha'] == dataset['files'][filename] == cfg['data_file_sha256'] == row['data_file_sha256']
    training, panels, stream = runner.read_world(dataset_root / filename, item['sha'], u)
    del training
    assert stream == cfg['stream_sha256'] == row['stream']

    warmed = core.Head(arm['d'], arm['c'], device='cpu', dtype=torch.float32)
    model = gain.Gain(warmed, arm['spec'], seed=cfg['seed'] + 700000, mode='gain').eval()
    states, grids = [], []
    for name, step in ENDPOINTS:
        stamp = record[name]
        assert metrics_json['checkpoints'][name] == stamp
        assert files[f'{relative}/{name}.pt'] == stamp['file_sha256']
        assert files[f'{relative}/{name}_gate.npz'] == stamp['gate_file_sha256']
        states.append(read_endpoint(folder / (name + '.pt'), cfg, step, stamp, model))
        with np.load(folder / (name + '_gate.npz'), allow_pickle=False) as grid:
            np.testing.assert_array_equal(grid['a_tokens'], 71 + np.arange(data.PAIR_WORDS))
            np.testing.assert_array_equal(grid['b_tokens'], 83 + np.arange(data.PAIR_WORDS))
            grids.append(grid['probabilities'])
    joint, final = states
    torch.testing.assert_close(joint['W'], (joint['Q0'] @ joint['K0'].T) / math.sqrt(model.width), atol=0, rtol=0)

    recorded = report.read_metrics(folder / 'metrics.csv')
    rows = []
    baseline = {}
    with np.load(folder / 'snapshots.npz', allow_pickle=False) as snapshots:
        for panel in runner.PANELS:
            for key in ('y', 'pos'):
                np.testing.assert_array_equal(snapshots[f'{panel}_{key}'], panels[panel][key])
        points, correctness = report.recount(snapshots, recorded)
        summary = report.run_metrics(points, correctness)
        assert summary['hit'] == row['hit'] and summary['restricted_k'] == row['restricted_k']
        assert row['joint'] == (summary['tail_joint_worst_risk'] <= report.TAIL_R
                                and summary['tail_joint_worst_accuracy'] >= report.TAIL_ACC)
        np.testing.assert_allclose([summary[key] for key in ('e0_warm_risk', 'e0_warm_accuracy', 'tail_joint_risk',
                                                           'tail_post_risk', 'old_held_joint_risk', 'old_held_post_risk')],
                                   [float(row[key]) for key in ('e0_warm_risk', 'e0_warm_accuracy', 'tail_joint_risk',
                                                                'tail_post_risk', 'old_held_joint_risk', 'old_held_post_risk')],
                                   atol=1e-12, rtol=0)
        for mask in MASKS:
            code = mask_label(mask)
            model.load_state_dict(combine(joint, final, mask), strict=True)
            if mask in (MASKS[0], MASKS[-1]):
                np.testing.assert_array_equal(runner.gate_grid(model), grids[mask[0]])
            for panel in PANELS:
                panel_metrics, scored = runner.score_panel(model, panels[panel], evaluate_fn=gain.evaluate)
                routes = hard_routes(model, panels[panel]['x'])
                if mask in (MASKS[0], MASKS[-1]):
                    check_replay(panel, ENDPOINTS[mask[0]][1], panel_metrics, scored, snapshots, recorded)
                if mask == MASKS[0]:
                    baseline[panel] = scored['pred'], routes
                warm = points[data.WARM, panel, 0]['risk']
                rows.append(dict(world=world, arm=label, panel=panel, mask=code, gate=mask[0], qk=mask[1], v=mask[2],
                                 hit=row['hit'], joint=row['joint'], **mask_metrics(panel_metrics, scored['pred'],
                                 panels[panel]['y'], routes, *baseline[panel], warm)))
    return rows, dict(world=world, stream_sha256=stream, data_sha256=item['sha'], files=files)


def summarize(rows, worlds):
    by_key = {(r['world'], r['panel'], r['mask']): r for r in rows}
    codes = tuple(map(mask_label, MASKS))
    assert len(by_key) == len(rows) and by_key.keys() == {(w, p, m) for w in worlds for p in PANELS for m in codes}
    draws = confirmation.bootstrap_indices(len(worlds))
    table, paired = [], []
    for panel in PANELS:
        for code in codes:
            selected = [by_key[w, panel, code] for w in sorted(worlds)]
            arm = selected[0]['arm']
            measures = ('e0_risk', 'e0_accuracy', 'tail_risk', 'tail_accuracy', 'tail_worst_risk', 'tail_worst_accuracy')
            count_fields = [f'{prefix}_{key}' for prefix in ('all', 'tail', 'e0', 'e1', 'e2', 'e3') for key in COUNTS]
            for subset in ('all', 'hit', 'joint'):
                keep = selected if subset == 'all' else [row for row in selected if row[subset]]
                table.append(dict(arm=arm, panel=panel, mask=code, subset=subset, worlds=len(keep),
                                  tail_ok_n=sum(row['tail_ok'] for row in keep),
                                  e0_protected_n=sum(row['e0_protected'] for row in keep),
                                  **{key + '_mean': float(np.mean([row[key] for row in keep])) if keep else None
                                     for key in measures},
                                  **{key + '_sum': sum(row[key] for row in keep) for key in count_fields}))
            for ref in ('m000', 'm111'):
                paired.append(dict(arm=arm, panel=panel, mask=code, reference=ref, metric='tail_risk',
                                   **confirmation.paired_stat([r['tail_risk'] for r in selected],
                                   [by_key[r['world'], panel, ref]['tail_risk'] for r in selected], draws, favor=-1)))
    return table, paired


def run(tag, c1, label):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert tag.isidentifier() and c1.isidentifier() and tag != c1 and label == 'route'
    _, _, worlds = confirmation.DESIGNS['fresh']
    analysis = u.ROOT / 'analysis'
    out = analysis / tag
    out.mkdir(parents=True, exist_ok=False)
    index, c1_manifest, c1_identity = read_c1(analysis / c1, label, worlds, u)
    raw_root = u.ROOT / 'v5/q10a'
    raw_path = raw_root / 'manifest.json'
    raw_sha = c1_manifest['sources']['q10a']['sha256']
    assert raw_path.resolve() == Path(c1_manifest['sources']['q10a']['path']).resolve()
    raw = confirmation.checked_manifest(raw_path, raw_sha, u)
    assert raw['kind'] == 'v5_qk_run' and raw['id'] == u.registry_id('v5/q10a')
    assert raw['steps'] == data.STEPS and raw['tokens_per_arm'] == data.BATCH * data.STEPS
    records = confirmation.exact_index([r for r in raw['records'] if r['label'] == label], worlds, (label,))
    dataset_root = u.ROOT / 'inputs/v5fresh'
    dataset_path = dataset_root / 'manifest.json'
    dataset_sha = c1_manifest['data']['sha256']
    assert dataset_path.resolve() == Path(c1_manifest['data']['path']).resolve()
    dataset = confirmation.checked_manifest(dataset_path, dataset_sha, u)
    assert dataset['kind'] == 'v5_qk_evidence' and dataset['id'] == raw['data_asset'] == u.registry_id('inputs/v5fresh')
    assert raw['data_manifest_sha256'] == dataset_sha
    assert (dataset['span'], dataset['batch'], dataset['warm'], dataset['mix'], dataset['review'],
            dataset['eval_rows'], dataset['noise']) == (45, data.BATCH, data.WARM, data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
    items = {r['world']: r for r in dataset['records']}
    assert len(items) == len(dataset['records']) and items.keys() == set(dataset['worlds'])
    runner.cpu_setup()
    rows, provenance = [], []
    for world in worlds:
        item = items[world]
        assert c1_manifest['data']['files'][item['file']] == item['sha']
        key = world, label
        replayed, checked = replay_world(raw_root, raw, dataset_root, dataset, dataset_sha, item,
                                         records[key], index[key], u)
        rows.extend(replayed)
        provenance.append(checked)
    summary, paired = summarize(rows, worlds)
    report.write_csv(out / 'masks.csv', rows)
    report.write_csv(out / 'by_arm.csv', summary)
    report.write_csv(out / 'paired.csv', paired)
    for path, sha in ((Path(c1_identity['path']), c1_identity['sha256']), (raw_path, raw_sha), (dataset_path, dataset_sha)):
        assert u.sha(path) == sha
    src = out / 'src'
    src.mkdir()
    sources = {}
    for name in (__file__, runner.__file__, core.__file__, gain.__file__, gain.latent.__file__, data.__file__,
                 report.__file__, confirmation.__file__, u.__file__):
        source = Path(name).resolve()
        sources[source.name] = u.sha(source)
        shutil.copyfile(source, src / source.name)
        assert u.sha(src / source.name) == sources[source.name]
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), numpy=np.__version__,
                    analysis='Frozen endpoint recombination diagnostic on CPU with one thread. No optimizer updates.',
                    masks='Bits are gate, Q/K gains, V in that order. 0 denotes step 768; 1 denotes step 896.',
                    baseline='Per-example flips and hard route switches compare to m000 on the same panel and world.',
                    switches_and_wrong='Changed route and currently incorrect, including examples already incorrect at m000.',
                    protection='E0 accuracy >= .98 and risk <= the same panel warm E0 risk + .02.',
                    tail='Equal weight for E1–E3. Tail pass requires worst risk <= .10 and worst accuracy >= .95.',
                    strata='Hit and joint are unchanged C1 old_seen world flags, also used for old_held summaries.',
                    interval='95% percentile of paired world mean differences, mask minus reference. All 30 worlds, shared draws.',
                    bootstrap_seed=confirmation.SEED, bootstrap_draws=confirmation.DRAWS)
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_recombine', c1=c1_identity, raw=dict(path=str(raw_path), sha256=raw_sha),
                     dataset=dict(path=str(dataset_path), sha256=dataset_sha), worlds=provenance,
                     sources=sources, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('c1')
    cli.add_argument('label')
    args = cli.parse_args()
    run(args.tag, args.c1, args.label)
