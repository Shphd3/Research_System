"""Cache frozen QK support and route outcomes for the Q50 cue reversal."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import multiprocessing as mp
import sys
from time import perf_counter

import numpy as np
import torch

import qk_credit as credit


s, profile, base, data, qr = credit.s, credit.profile, credit.base, credit.data, credit.qr
PAIR_COUNT, ROUTES, WORDS = credit.PAIR_COUNT, credit.ROUTES, credit.WORDS
MARKS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
DOSE, QUERY_ROWS, QUERY_SEED = 16, 16, 121854
STATUSES = ('both', 'primary', 'witness', 'none')
CONDITIONS = tuple(product((False, True), STATUSES, STATUSES))
CHANGES = {'both': (True, True, True), 'primary': (True, False, False),
           'witness': (False, True, False), 'none': (False, False, False)}
CUE_PANELS = ('taught', 'witness', 'test')
PANELS = tuple(product(CUE_PANELS, range(2))) + (('stable', 0), ('old_tail', 1), ('old_tail', 2), ('old_tail', 3))
AXES = dict(world=(), pi=('pair', 'route'), hidden=('pair', 'feature'),
            shuffled_hidden=('pair', 'feature'), function=('pair', 'feature'),
            historical_count=('pair',), count=('mark', 'pair'), total=('condition', 'mark', 'pair', 'route'),
            correct=('condition', 'panel', 'pair', 'route'), nll_sum=('condition', 'panel', 'pair', 'route'),
            eval_n=('panel', 'pair'), query_ids=('panel', 'query'), query_logp=('condition', 'panel', 'query', 'route'))


def condition_rules(rules):
    """Return changed rules in [condition, taught/witness/test, group] order."""
    rows = []
    for same, first, second in CONDITIONS:
        action = np.asarray(s.actual_rules(rules, same))
        rows.append(np.asarray([CHANGES[first], CHANGES[second]]).T * action)
    return np.asarray(rows, dtype=np.uint8)


def legacy_conditions(concordant):
    broad = ('both', 'both') if concordant else ('both', 'primary')
    local = ('primary', 'primary') if concordant else ('primary', 'both')
    return broad, local


def author_task(train_x, original, old_eval, offline, aliases, digest):
    """Change only the offline targets on one shared stream and panel grid."""
    witnesses, tests = s.witness_pairs(old_eval, offline)
    groups = offline['rules']
    cues = np.asarray((offline['taught'], witnesses, tests))
    for side in np.divmod(cues.ravel(), WORDS):
        assert np.unique(side).size == cues.size
    assert not np.isin(data.pair_ids(train_x.numpy()), tests).any()
    historical = np.bincount(data.pair_ids(train_x[:qr.JOINT].numpy()).ravel(), minlength=PAIR_COUNT)
    np.testing.assert_array_equal(historical, offline['historical_counts'])
    assert (historical[cues[:2]] > 0).all() and not historical[tests].any()

    mask, redraw = s.noise_draw(offline)
    np.testing.assert_array_equal(np.where(mask, redraw, offline['clean']), original[1].numpy())
    x, baseline, steps, slots = s.make_stream(original, offline, witnesses, tests, aliases, DOSE, mask, redraw)
    words = x.numpy()
    assert words.shape == (128, 64, 45)
    tables = data.table_keys(words)
    np.testing.assert_array_equal(tables, data.table_keys(original[0].numpy()))
    ids = data.pair_ids(words)
    counts = np.bincount(ids.ravel(), minlength=PAIR_COUNT)
    np.testing.assert_array_equal(counts[cues], [[128, 128], [16, 16], [0, 0]])

    views = s.evaluation_inputs(train_x, old_eval, offline, tests)
    for g, rule in enumerate(groups):
        witness = views['test', rule].copy()
        base.set_cues(witness, witnesses[g])
        np.testing.assert_array_equal(witness[:, :42], views['test', rule][:, :42])
        np.testing.assert_array_equal(witness[:, 44:], views['test', rule][:, 44:])
        assert (data.pair_ids(witness) == witnesses[g]).all()
        views['witness', rule] = witness
    keys = tuple((panel, groups[g] if panel in CUE_PANELS else g) for panel, g in PANELS)
    views = {key: views[key] for key in keys}
    base.check_table_disjoint(words, {key: (view, None) for key, view in views.items()})
    for view in views.values():
        assert view.shape == (data.EVAL_ROWS, 45) and np.unique(data.table_keys(view)).size == data.EVAL_ROWS

    rules = condition_rules(groups)
    rule_lookup = np.zeros((len(CONDITIONS), PAIR_COUNT), dtype=np.uint8)
    rule_lookup[:, cues[:2]] = rules[:, :2]
    train_rules = rule_lookup[:, ids]
    train_clean = np.stack([data.select_rows(words, aliases, row)[1] for row in train_rules])
    observed = np.where(mask, redraw, train_clean).astype(original[1].numpy().dtype)
    background = ~np.isin(ids, cues[:2])
    np.testing.assert_array_equal(train_clean[:, background], np.broadcast_to(offline['clean'][background], train_clean[:, background].shape))
    np.testing.assert_array_equal(observed[:, background], np.broadcast_to(original[1].numpy()[background], observed[:, background].shape))
    np.testing.assert_array_equal(observed[:, mask], np.broadcast_to(redraw[mask], observed[:, mask].shape))

    eval_rules = np.empty((len(CONDITIONS), len(PANELS)), dtype=np.uint8)
    for p, (panel, group) in enumerate(PANELS):
        eval_rules[:, p] = rules[:, CUE_PANELS.index(panel), group] if panel in CUE_PANELS else group
    targets = np.stack([np.stack([data.select_rows(view, aliases, rule)[1]
                                  for view, rule in zip(views.values(), row, strict=True)]) for row in eval_rules])

    legacy = []
    for same, concordant in product((False, True), repeat=2):
        if not same and not concordant:
            other, outcomes, other_steps, other_slots = x, baseline, steps, slots
        else:
            other, outcomes, other_steps, other_slots = s.make_stream(
                original, offline, witnesses, tests, aliases, DOSE, mask, redraw,
                concordant=concordant, same_action=same)
        torch.testing.assert_close(other, x, atol=0, rtol=0)
        np.testing.assert_array_equal(other_steps, steps)
        np.testing.assert_array_equal(other_slots, slots)
        for orientation, ((y, clean, target_rules), statuses) in enumerate(zip(outcomes, legacy_conditions(concordant), strict=True)):
            c = CONDITIONS.index((same, *statuses))
            np.testing.assert_array_equal(train_rules[c], target_rules)
            np.testing.assert_array_equal(train_clean[c], clean)
            np.testing.assert_array_equal(observed[c], y.numpy())
            stream_sha = digest(words, y.numpy())
            assert stream_sha == digest(words, observed[c])
            legacy_views = {key: view for key, view in views.items() if key[0] != 'witness'}
            legacy_targets = s.evaluation_targets(legacy_views, old_eval, groups, aliases, orientation,
                                                  concordant=concordant, same_action=same)
            for key, (_, rule, target) in legacy_targets.items():
                p = keys.index(key)
                assert eval_rules[c, p] == rule
                np.testing.assert_array_equal(targets[c, p], target)
            legacy.append(dict(condition=c, concordant=concordant, orientation=orientation, stream_sha256=stream_sha))

    audit = dict(rules=groups, cue_pairs=cues.tolist(), aliases_sha256=digest(aliases),
                 historical_input_sha256=digest(train_x[:qr.JOINT].numpy()), review_input_sha256=digest(words),
                 review_tables_sha256=digest(tables), redraw_mask_sha256=digest(mask), redraw_values_sha256=digest(redraw),
                 taught_slots=offline['slots'].tolist(), witness_steps=(steps + 1).tolist(), witness_slots=slots.tolist(),
                 conditions=[dict(stream_sha256=digest(words, y), clean_sha256=digest(clean),
                                  train_rule_sha256=digest(rule), eval_clean_sha256=digest(target), eval_rules=panel_rules.tolist())
                             for y, clean, rule, target, panel_rules in zip(observed, train_clean, train_rules, targets, eval_rules, strict=True)],
                 evaluation=[dict(key=list(key), input_sha256=digest(view), table_sha256=digest(data.table_keys(view)),
                                  pair_ids_sha256=digest(data.pair_ids(view))) for key, view in views.items()],
                 legacy=legacy)
    return x, observed, views, targets, historical, audit


@torch.no_grad()
def accumulate(model, x, observed, old_prior, marks=MARKS):
    """Read each input batch once and apply the original sequential credit update."""
    states = [credit.CreditState(PAIR_COUNT) for _ in observed]
    counts, totals = [], []

    def record():
        shared = states[0].count
        for state in states[1:]:
            assert torch.equal(state.count, shared)
        counts.append(shared.numpy().copy())
        totals.append(np.stack([state.total.numpy() for state in states]))

    record()
    for step, (words, answers) in enumerate(zip(x, observed.swapaxes(0, 1), strict=True), 1):
        ids = credit.pair_ids(words)
        prior, branches = profile.read_branches(model, words)
        torch.testing.assert_close(prior, old_prior[ids])
        for state, answer in zip(states, answers, strict=True):
            state.update(ids, branches, torch.from_numpy(answer).long())
        if step in marks:
            record()
    count, total = np.stack(counts), np.stack(totals, axis=1)
    np.testing.assert_array_equal(count.sum(-1), np.asarray(marks) * x.shape[1])
    np.testing.assert_allclose(total.sum(-1), np.broadcast_to(count, total.shape[:-1]), atol=0, rtol=2e-7)
    return count, total


def query_draw(world, shape):
    rng = np.random.default_rng([world, QUERY_SEED])
    mask = rng.random(shape) < data.NOISE
    return mask, rng.integers(data.COLORS, size=shape, dtype=np.uint8)


@torch.no_grad()
def panel_statistics(ids, branches, clean, noisy, query_rows=QUERY_ROWS):
    """Aggregate route outcomes after the frozen branch read, with shared cue counts."""
    pair = ids.numpy()
    scores = branches.double().numpy()
    prediction = branches.argmax(-1).numpy()
    n = np.bincount(pair, minlength=PAIR_COUNT)
    correct = np.zeros((len(clean), PAIR_COUNT, ROUTES), dtype=np.float64)
    nll = np.zeros_like(correct)
    for c, target in enumerate(clean):
        truth = np.broadcast_to(target[:, None], prediction.shape)
        np.add.at(correct[c], pair, prediction == truth)
        np.add.at(nll[c], pair, data.expected_nll(scores, truth))
    logp = branches[:query_rows].log_softmax(-1).numpy()
    query_logp = logp[np.arange(query_rows)[None, :, None], np.arange(ROUTES)[None, None, :], noisy[..., None]]
    return correct, nll, n, pair[:query_rows], query_logp


def evaluate(cache, targets, world, digest):
    clean_queries = targets[:, :, :QUERY_ROWS]
    mask, redraw = query_draw(world, clean_queries.shape[1:])
    noisy = np.where(mask, redraw, clean_queries)
    columns = []
    for p, (_, branches, _, ids, _) in enumerate(cache.values()):
        columns.append(panel_statistics(ids, branches, targets[:, p], noisy[:, p]))
    correct, nll, n, ids, logp = zip(*columns, strict=True)
    arrays = dict(correct=np.stack(correct, axis=1), nll_sum=np.stack(nll, axis=1), eval_n=np.stack(n),
                  query_ids=np.stack(ids), query_logp=np.stack(logp, axis=1))
    np.testing.assert_array_equal(arrays['eval_n'].sum(-1), np.full(len(PANELS), data.EVAL_ROWS))
    audit = dict(mask_sha256=digest(mask), redraw_sha256=digest(redraw),
                 noisy_targets_sha256=[digest(row) for row in noisy])
    return arrays, audit


@torch.no_grad()
def study_world(model, train_x, panels, pairs, aliases, world, digest):
    start = perf_counter()
    model.requires_grad_(False)
    fingerprint = qr.weights_hash(model)
    assert MARKS == s.MARKS
    original, old_eval, offline = profile.make_task(train_x, panels, pairs, aliases, world)
    x, observed, views, targets, historical, audit = author_task(train_x, original, old_eval, offline, aliases, digest)
    authored = perf_counter()
    tables, history = s.selection_tables(model, train_x[:qr.JOINT], world, digest)
    prior, geometry = credit.prepare_geometry(model, tables)
    cache = credit.evaluation_cache(model, views, prior)
    cached = perf_counter()
    count, total = accumulate(model, x, observed, prior)
    counted = perf_counter()
    evaluation, query_audit = evaluate(cache, targets, world, digest)
    arrays = dict(world=np.asarray(world, dtype=np.int64), pi=geometry.pi.numpy(),
                  **{name: geometry.features[name].numpy() for name in credit.FEATURES},
                  historical_count=historical, count=count, total=total, **evaluation)
    assert arrays.keys() == AXES.keys()
    assert qr.weights_hash(model) == fingerprint and all(p.grad is None for p in model.parameters())
    four = profile.ar.forward_mac(model, 'probability', diagnostic=False)
    hard = profile.ar.forward_mac(model, 'hard', diagnostic=False)
    audit.update(world=world, joint_weights_sha256=fingerprint, exact_joint_evaluation=True, history=history,
                 geometry_sha256=digest(arrays['pi'], *(arrays[name] for name in credit.FEATURES)),
                 branch_sha256=[digest(entry[1].numpy()) for entry in cache.values()], query_noise=query_audit,
                 cost=dict(train_forward_mac=x.shape[0] * x.shape[1] * four,
                           eval_forward_mac=sum(len(view) for view in views.values()) * (four + hard),
                           history_gate_mac=history['history_gate_mac'],
                           geometry_gate_mac=PAIR_COUNT * model.gate.head.weight.numel(),
                           array_payload_bytes=sum(array.nbytes for array in arrays.values())),
                 timing=dict(author_seconds=authored - start, cache_seconds=cached - authored,
                             credit_seconds=counted - cached, outcome_seconds=perf_counter() - counted,
                             wall_seconds=perf_counter() - start))
    return arrays, audit


def process_world(tag, expected, cfg, record, item, points, primary):
    import universal as u

    source_tag, dataset_tag = base.ARCHIVES[tag]
    source, dataset = base.dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = base.AnalysisArchive(u, tag)
    assert (archive.sha, source.sha, dataset.sha) == expected
    model, _, training, panels, path, joint_sha = base.load_joint(archive, source, dataset, cfg, record, item, points, primary)
    with np.load(path, allow_pickle=False) as raw:
        pairs = {key: raw[key] for key in ('class_a', 'class_b', 'pair_e', 'pair_held', 'pair_perm')}
        arrays, audit = study_world(model, training[0], panels, pairs, raw['alias_to_place'], record['world'], u.digest)
    audit['joint_file_sha256'] = joint_sha
    return arrays, audit, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def array_schema(arrays):
    sizes = dict(pair=PAIR_COUNT, route=ROUTES, feature=credit.WIDTH, mark=len(MARKS),
                 condition=len(CONDITIONS), panel=len(PANELS), query=QUERY_ROWS)
    result = {}
    for key, axes in AXES.items():
        value = arrays[key]
        shape = tuple(sizes[axis] for axis in axes)
        assert value.shape == shape and not value.dtype.hasobject, key
        result[key] = dict(axes=axes, shape=shape, dtype=str(value.dtype))
    return result


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive
    assert args.workers > 0 and len(args.worlds) == len(set(args.worlds))
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, cfg, records, items, points, primary, receipt_sha = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    st = base.st
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = base.sc.copy_sources(out, u, (sys.modules[__name__], credit, s, profile, base, profile.ar,
                                                  profile.agg, base.dose, st, qr, profile.report, data, st.core, st.gain,
                                                  st.latent, st.prior, prefix, prefix.learn,
                                                  sys.modules[st.TopKSAE.__module__], u, util))
    expected = archive.sha, source.sha, dataset.sha
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    audits, schema = {}, None
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'), initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(process_world, args.archive, expected, cfg, records[w], items[w], points[w], primary[w]): w
                for w in args.worlds}
        for job in as_completed(jobs):
            world = jobs.pop(job)
            arrays, audit, inputs = job.result()
            assert arrays['world'].item() == audit['world'] == world
            current = array_schema(arrays)
            if schema is None:
                schema = current
            assert schema == current
            for role, checked in inputs.items():
                parent = upstream[role]
                assert (checked['path'], checked['sha256']) == (str(parent.path), parent.sha)
                for name, digest in checked['files'].items():
                    assert digest == parent.manifest['files'][name]
                    if role != 'analysis':
                        assert digest == archive.manifest['inputs'][role]['files'][name]
                    parent.used[name] = digest
            filename = f'w{world}.npz'
            with (out / filename).open('xb') as handle:
                np.savez_compressed(handle, **arrays)
            audit.update(file=filename, sha256=u.sha(out / filename))
            audits[world] = audit
            progress.write(json.dumps(dict(world=world, status='complete', sha256=audit['sha256'])) + '\n')
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], device='cpu', threads_per_worker=1,
                    torch=str(torch.__version__), numpy=np.__version__, condition=CONDITIONS, panels=PANELS,
                    marks=MARKS, fields=schema, dose=DOSE, witness_steps=s.WITNESS_STEPS,
                    query_rows=QUERY_ROWS, query_seed_offset=QUERY_SEED, noise=data.NOISE,
                    support='Sequential likelihood credit from the observed review targets. The frozen branch read is shared over conditions.',
                    evaluation='Correct counts use clean targets. NLL sums use the exact redraw distribution. Both use frozen route logits.',
                    separation='Use query_logp only on fitting worlds, as noisy-answer supervision. Inference receives visible features and its review support. Condition IDs, panel IDs, cue roles, query answers and evaluation outcomes are offline.',
                    accounting='Forward MACs cover shared branch reads and the evaluation hard check. Scalar credit and scoring work is recorded in elapsed time.')
    for name, value in (('inputs', inputs), ('settings', settings), ('world_audit', [audits[w] for w in args.worlds])):
        u.save(out / f'{name}.json', value)
    base.sc.verify_sources(out, u, paths, hashes)
    for audit in audits.values():
        assert u.sha(out / audit['file']) == audit['sha256']
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_cue_cache', settings=settings, inputs=inputs, sources=hashes, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=base.ARCHIVES, default='q30cheap')
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=2)
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
