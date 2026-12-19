"""Compare private QK clock policies under matched mixed review on CPU."""
import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import qk_data as data
import qk_gain as gain
import qk_review as review
import qk_report as report
import qk_run as qr


ARMS = ('original', 'global', 'active', 'post', 'fixed', 'reset', 'random')
SCHEDULES = ('blocked', 'spread')
TAIL_COUNTS = (128, 80, 48)
CUT = .95
GRID = tuple(range(qr.JOINT + 16, data.STEPS + 1, 16))
FIELDS = ('x', 'y', 'clean', 'noise', 'e', 'idx')
METRICS = ('nll', 'risk', 'accuracy')


def curricula(public, pair_e, held, aliases, rng):
    """Construct complete changed records, then permute only the two replacement slots."""
    labels = rng.permutation(np.repeat((1, 2, 3), TAIL_COUNTS))
    changed = {key: public[key][:, :2].reshape(len(labels), *public[key].shape[2:]).copy() for key in FIELDS}
    cues = np.empty(len(labels), dtype=np.int64)
    members = {}
    for e, count in enumerate(TAIL_COUNTS, 1):
        positions = np.flatnonzero(labels == e)
        seen = data.pool(dict(pair_e=pair_e, pair_held=held), e, False)
        cues[positions] = rng.permutation(np.resize(rng.permutation(seen), count))
        members[e] = positions
    a, b = np.divmod(cues, data.PAIR_WORDS)
    changed['x'][:, 42], changed['x'][:, 43] = a + 71, b + 83
    _, clean = data.select_rows(changed['x'], aliases, labels)
    changed['clean'][:] = clean
    changed['e'][:] = labels
    changed['y'][~changed['noise']] = clean[~changed['noise']]
    np.testing.assert_array_equal(pair_e.ravel()[cues], labels)
    assert not held.ravel()[cues].any()

    blocked = np.concatenate([members[e] for e in rng.permutation((1, 2, 3))]).reshape(data.REVIEW, 2)
    spread = np.column_stack((rng.permutation(members[1]), rng.permutation(np.r_[members[2], members[3]])))
    swap = rng.integers(2, size=data.REVIEW).astype(bool)
    spread[swap] = spread[swap, ::-1]
    original_rows = np.arange(qr.JOINT * data.BATCH, data.STEPS * data.BATCH).reshape(data.REVIEW, data.BATCH)
    np.testing.assert_array_equal(labels[blocked[:, 0]], labels[blocked[:, 1]])
    np.testing.assert_array_equal((labels[spread] == 1).sum(1), 1)
    result = {}
    for name, order in zip(SCHEDULES, (blocked, spread), strict=True):
        inverse = np.argsort(order.ravel())
        np.testing.assert_array_equal(order.ravel()[inverse], np.arange(len(labels)))
        rows = {key: public[key].copy() for key in FIELDS}
        rows['original_row'] = original_rows.copy()
        rows['original_row'][:, :2] = original_rows[:, :2].ravel()[order]
        for key in FIELDS:
            rows[key][:, :2] = changed[key][order]
            np.testing.assert_array_equal(rows[key][:, 2:], public[key][:, 2:])
            replacement = rows[key][:, :2].reshape(changed[key].shape)
            np.testing.assert_array_equal(replacement[inverse], changed[key])
        np.testing.assert_array_equal(np.bincount(rows['e'][:, :2].ravel(), minlength=4), (0, *TAIL_COUNTS))
        result[name] = rows
    return result


def initialize(model, state, arm):
    if arm == 'global':
        review.set_branch(model, 'q_only', CUT)
    if arm == 'reset':
        review.reset_qk_momentum(state)


@torch.no_grad()
def permitted_routes(model, x, y, arm, rng):
    mask = torch.ones(gain.ROUTES, dtype=torch.bool, device=x.device)
    if arm == 'fixed':
        mask.zero_()
    elif arm in ('active', 'post', 'random'):
        log_gate, logits, _ = gain.latent.predict_all(model, x)
        scores = log_gate
        if arm == 'post':
            target = y[:, None, None].expand(-1, gain.ROUTES, 1)
            log_y = logits.log_softmax(-1).gather(-1, target).squeeze(-1)
            scores = (log_gate + log_y).softmax(-1)
        mask = torch.bincount(scores.argmax(-1), minlength=gain.ROUTES) > 0
        if arm == 'random':
            count = int(mask[1:].sum())
            mask.zero_()
            mask[rng.permutation(np.arange(1, gain.ROUTES))[:count]] = True
    mask[0] = False
    return mask


def qk_state(model, state):
    return (model.Q, model.K, state.Q_m, state.K_m, state.Q_v, state.K_v, state.qk_steps)


def train_update(model, state, x, y, rates, arm, rng):
    before = [value.detach().clone() for value in qk_state(model, state)]
    start = perf_counter()
    permitted = permitted_routes(model, x, y, arm, rng)
    rates = dict(rates, lr_q=tuple(rate if use else 0. for rate, use in zip(rates['lr_q'], permitted.tolist(), strict=True)))
    update = gain.step(model, state, x, y, **rates)
    elapsed = perf_counter() - start
    increment = state.qk_steps - before[-1]
    active = increment.bool()
    assert ((increment == 0) | (increment == 1)).all() and not (active & ~permitted).any()
    if arm in ('active', 'post', 'random', 'fixed'):
        review.exact(active, torch.as_tensor(rates['lr_q']).ne(0))
    for value, original in zip(qk_state(model, state), before, strict=True):
        review.exact(value[~active], original[~active])
    row = qr.record_update(update, elapsed, rates, parameters=gain.PARAMETERS)
    return dict(**row, permitted_qk=permitted.numpy(), qk_clock_increment=increment.numpy(),
                qk_active=active.numpy())


def measure(model, panels, step, names):
    return {name: qr.score_panel(model, panels[name], evaluate_fn=gain.evaluate) for name in names}


def panel_metrics(metrics):
    public, *tail = metrics
    return dict(**{f'public_{key}': public[key] for key in METRICS},
                **{f'tail_{key}': float(np.mean([row[key] for row in tail])) for key in METRICS},
                tail_worst_risk=max(row['risk'] for row in tail),
                tail_worst_accuracy=min(row['accuracy'] for row in tail))


def summarize(points, panels, arrays):
    joint, final = points[qr.JOINT], points[data.STEPS]
    result = {}
    for name in qr.PANELS:
        for mark, endpoint in (('joint', joint), ('post', final)):
            result.update({f'{name}_{mark}_{key}': value for key, value in panel_metrics(endpoint[name][0]).items()})
        clean = panels[name]['y']
        before, after = (endpoint[name][1]['pred'] == clean for endpoint in (joint, final))
        for group, selected in (('public', slice(0, 1)), ('tail', slice(1, None)), ('all', slice(None))):
            counts = report.transition_counts(before[selected], after[selected])
            result.update({f'{name}_{group}_{key}': value for key, value in counts.items()})
    curve = [panel_metrics(points[step]['old_seen'][0]) for step in GRID]
    result.update({f'old_seen_tail_{key}_area': float(np.mean([row[f'tail_{key}'] for row in curve])) for key in METRICS})
    public_joint = result['old_seen_joint_public_risk']
    result['old_seen_public_peak_rise'] = max([public_joint, *(row['public_risk'] for row in curve)]) - public_joint
    q, k, a, b, gate, v = arrays['delta_norm'].transpose(1, 0, 2)
    qk = np.sqrt(q**2 + k**2)
    result.update({f'qk_clock_increment_{i}': int(n) for i, n in enumerate(arrays['qk_clock_increment'].sum(0))})
    result.update({f'qk_moving_updates_{i}': int(np.count_nonzero(qk[:, i])) for i in range(gain.ROUTES)})
    result.update({f'qk_path_norm_{i}': float(norm) for i, norm in enumerate(qk.sum(0))})
    return dict(**result, effective_private_updates=int(np.count_nonzero(qk[:, 1:])),
                private_clock_updates=int(arrays['qk_clock_increment'][:, 1:].sum()),
                gate_path_norm=float(np.sqrt((a**2 + b**2 + gate**2).sum(1)).sum()),
                value_path_norm=float(v[:, 0].sum()),
                condition_clock_increment=int(arrays['condition_steps'][-1] - arrays['condition_steps'][0] + 1),
                value_clock_increment=int(arrays['value_steps'][-1] - arrays['value_steps'][0] + 1),
                review_mean_train_loss=float(arrays['loss'].mean()), review_step_seconds=float(arrays['step_seconds'].sum()))


def save_checkpoint(path, model, state, identity):
    qr.checkpoint(path, model, state, data.STEPS, identity, lambda p, payload: torch.save(payload, p))
    stamp = dict(weights_sha256=qr.weights_hash(model), canonical_sha256=qr.weights_hash(model, canonical=True))
    saved = review.read_checkpoint(path, identity, stamp, data.STEPS)
    cfg = identity['source_config']
    cfg = dict(cfg, arm=dict(cfg['arm'], spec=identity['effective_spec']))
    reopened, optimizer = review.restore(saved, cfg)
    review.exact(reopened.state_dict(), model.state_dict())
    review.exact(optimizer.state_dict(), state.state_dict())
    return stamp


def branch(dest, identity, cfg, joint, initial, panels, xy, seed, u):
    arm = identity['arm']
    model, state = review.restore(joint, cfg)
    initialize(model, state, arm)
    rng = np.random.default_rng([seed, identity['world'], 1])
    points = {qr.JOINT: initial}
    updates = []
    x, y = xy
    for offset, step in enumerate(range(qr.JOINT + 1, data.STEPS + 1)):
        rates = qr.learning_rates(step, cfg['warm'], cfg['arm'])
        updates.append(train_update(model, state, x[offset], y[offset], rates, arm, rng))
        if step in GRID:
            names = qr.PANELS if step == data.STEPS else qr.PANELS[:1]
            points[step] = measure(model, panels, step, names)
    for name in review.recombine.FROZEN:
        review.exact(getattr(model, name), joint['model'][name])
    arrays = {key: np.stack([row[key] for row in updates]) for key in updates[0]}
    review.exact(state.qk_steps, joint['optimizer']['qk_steps'] + torch.from_numpy(arrays['qk_clock_increment'].sum(0)))
    result = summarize(points, panels, arrays)
    for name in ('condition', 'value'):
        key = name + '_steps'
        result[name + '_clock_increment'] = int((state.state_dict()[key] - joint['optimizer'][key]).item())
    dest.mkdir(parents=True)
    metadata = dict(**identity, source_config=cfg, initial_step=qr.JOINT,
                    initial_weights_sha256=joint['weights_sha256'], effective_spec=model.spec)
    u.save(dest / 'config.json', metadata)
    path = dest / 'final.pt'
    stamp = save_checkpoint(path, model, state, metadata)
    traces = {}
    for name in qr.PANELS:
        observations = [(step, by_panel[name][1]) for step, by_panel in points.items() if name in by_panel]
        traces[name + '_steps'] = np.asarray([step for step, _ in observations])
        traces[name + '_y'] = panels[name]['y']
        traces[name + '_pos'] = panels[name]['pos']
        for key in review.RAW_FIELDS:
            traces[f'{name}_{key}'] = np.stack([row[key] for _, row in observations])
    steps = np.arange(qr.JOINT + 1, data.STEPS + 1)
    np.savez_compressed(dest / 'trace.npz', step=steps, tokens=steps * data.BATCH,
                        parameters=gain.PARAMETERS, **arrays, **traces)
    return dict(**identity, **result, **stamp, checkpoint_sha256=u.sha(path))


def run(tag, config_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u
    import util

    cfg = u.read(config_path)
    assert tag.isidentifier() and cfg.keys() == {'source', 'label', 'worlds', 'seed'}
    source_tag, label, worlds, seed = (cfg[key] for key in ('source', 'label', 'worlds', 'seed'))
    assert source_tag.isidentifier() and label.isidentifier()
    assert len(worlds) == len(set(worlds)) > 0
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    source_rel = 'v5/' + source_tag
    review.strict_assets(u, out, [u.registry_id(source_rel)], 'source_access.json')
    source = review.Archive(u, source_rel, 'v5_qk_run')
    source.check(['config.json'])
    source_cfg = u.read(source.root / 'config.json')
    assert (source.manifest['steps'], source.manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
    data_name = source_cfg['data']
    assert data_name.isidentifier() and set(worlds) <= set(source_cfg['worlds'])
    data_rel = 'inputs/' + data_name
    review.strict_assets(u, out, [u.registry_id(data_rel)], 'data_access.json')
    dataset = review.Archive(u, data_rel, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(dataset.manifest[key] for key in fields) == (
        45, data.BATCH, data.WARM, data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
    arm, = (item for item in source_cfg['arms'] if item['label'] == label)
    review.recipe(arm, source_cfg['warm'])
    records = review.recombine.confirmation.exact_index(
        [r for r in source.manifest['records'] if r['world'] in worlds and r['label'] == label], worlds, (label,))
    items = {item['world']: item for item in dataset.manifest['records']}
    assert len(items) == len(dataset.manifest['records']) and items.keys() == set(dataset.manifest['worlds'])
    qr.cpu_setup()
    prefix_bank = sys.modules[gain.latent.PrefixRouter.__module__]
    modules = (review, review.recombine, review.recombine.confirmation, review.core, data, gain,
               gain.latent, qr, report, prefix_bank, prefix_bank.learn, u, util)
    code = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]
    hashes = {str(path): u.sha(path) for path in code}
    src = out / 'src'
    src.mkdir()
    for path in code:
        shutil.copyfile(path, src / path.name)
    u.save(out / 'config.json', cfg)
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), numpy=np.__version__,
                    threads=torch.get_num_threads(), arms=ARMS, schedules=SCHEDULES, tail_counts=TAIL_COUNTS,
                    global_cut=CUT, evaluation_steps=GRID,
                    exposure='The two changed records per batch are permuted as units. Uncorrupted labels follow the new function. Archived noisy redraws follow their original records.',
                    random='Each update ranks the three private routes uniformly. The rank stream is shared across schedules within a world. Subset size comes from the current prior winners.',
                    area='Equal mean of the eight post-joint old_seen evaluations, equally weighted over rare functions. Peak public risk includes joint as the reference.',
                    movement='Effective private updates count route-step pairs with nonzero combined QK displacement. Clock increments are counted separately. Step time includes mask construction and the optimizer step.')
    u.save(out / 'environment.json', settings)
    rows = []
    for world in worlds:
        item = items[world]
        saved_cfg, joint, _final, training, panels, archived, recorded, *_ = review.load_world(
            source, dataset, source_cfg, arm, records[world, label], item)
        model, _ = review.restore(joint, saved_cfg)
        initial = measure(model, panels, qr.JOINT, qr.PANELS)
        for name, (metrics, raw_scores) in initial.items():
            review.recombine.check_replay(name, qr.JOINT, metrics, raw_scores, archived, recorded)
        with np.load(dataset.root / item['file'], allow_pickle=False) as raw:
            public = {key: raw['train_' + key][qr.JOINT:] for key in FIELDS}
            for key, tensor in zip(('x', 'y', 'e'), training[:3], strict=True):
                np.testing.assert_array_equal(public[key], tensor[qr.JOINT:].numpy())
            schedules = curricula(public, raw['pair_e'], raw['pair_held'], raw['alias_to_place'],
                                   np.random.default_rng([seed, world, 0]))
        folder = out / 'runs' / f'w{world}'
        for schedule, examples in schedules.items():
            dest = folder / schedule
            dest.mkdir(parents=True)
            path = dest / 'curriculum.npz'
            np.savez_compressed(path, **examples)
            stream = u.digest(*(examples[key] for key in (*FIELDS, 'original_row')))
            xy = tuple(torch.from_numpy(examples[key]).long() for key in ('x', 'y'))
            for policy in ARMS:
                identity = dict(source=source_tag, label=label, world=world, data=data_name, arm=policy,
                                schedule=schedule, curriculum_sha256=u.sha(path), curriculum_stream_sha256=stream,
                                archived_stream_sha256=saved_cfg['stream_sha256'])
                rows.append(branch(dest / policy, identity, saved_cfg, joint, initial, panels, xy, seed, u))
        print(world, 'cadence complete', flush=True)
    report.write_csv(out / 'rows.csv', rows)
    assert all(u.sha(path) == u.sha(src / path.name) == hashes[str(path)] for path in code)
    inputs = dict(source=source.identity(), dataset=dataset.identity())
    u.save(out / 'inputs.json', inputs)
    u.seal(out, dict(kind='v5_qk_cadence', config=cfg, inputs=inputs, sources=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(args.tag, args.config)
