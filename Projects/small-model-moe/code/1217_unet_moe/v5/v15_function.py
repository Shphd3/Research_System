"""Protect mixed-phase prediction gradients during V15 common-only review."""
import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import v15_protect as p


exchange, match, branch, cost = p.exchange, p.match, p.branch, p.cost
trainer, report, nr, nt = p.trainer, p.report, p.nr, p.nt
MIX, END, BATCH, LENGTH, DOCUMENTS = p.MIX, p.END, p.BATCH, p.LENGTH, p.DOCUMENTS
ARMS = ('vps7', 'vds7')
GRAD_STEPS = range(121, 129)
RATE_POLICIES = tuple(p.RATE_POLICIES)
INTERVENTIONS = ('old_ffn', 'shuffled', 'pooled', 'common_random', 'rare_within')
POLICIES = (*RATE_POLICIES, *INTERVENTIONS)
GROUPS = {'old_ffn': 4, 'shuffled': 4, 'pooled': 1, 'common_random': 1, 'rare_within': 1}
AXES = ('model', 'arm', 'policy', 'document', 'bucket')


def trainables(model):
    named = nt.trainables(model)
    assert named.keys() == set(exchange.WEIGHTS)
    return tuple(named[key] for key in exchange.WEIGHTS)


def flatten(tensors):
    return torch.cat([tensor.detach().reshape(-1).double() for tensor in tensors])


def sample_controls(rare, cluster, rng):
    """Preserve the rare cluster counts and draw the same number of common positions."""
    rare_cluster = cluster[rare]
    n = rare_cluster.numel()
    order = torch.randperm(n, generator=rng).to(cluster.device)
    common = (~rare).nonzero(as_tuple=True)[0]
    assert n <= len(common), 'Count-matched common control requires enough common positions'
    chosen = torch.randperm(len(common), generator=rng)[:n].to(cluster.device)
    return rare_cluster[order], common[chosen]


def batch_gradients(logits, y, cluster, tail_vocab, params, rng):
    """Differentiate summed objectives on this batch's graph, without writing .grad."""
    logits = logits.flatten(0, 1)
    y, cluster = y.flatten(), cluster.detach().flatten()
    rare = tail_vocab[y]
    shuffled, common = sample_controls(rare, cluster, rng)
    ids = rare.nonzero(as_tuple=True)[0]
    labels = cluster[ids]
    counts = {key: [0] * width for key, width in GROUPS.items()}
    grads = {key: logits.new_zeros((width, sum(t.numel() for t in params)), dtype=torch.float64)
             for key, width in GROUPS.items()}
    backward = {key: [0] * width for key, width in GROUPS.items()}
    if not len(ids):
        return grads, counts, backward
    ce = torch.nn.functional.cross_entropy(logits, y, reduction='none')
    jobs = []
    for key, grouping in (('old_ffn', labels), ('shuffled', shuffled)):
        counts[key] = torch.bincount(grouping, minlength=4).tolist()
        for group, n in enumerate(counts[key]):
            if n:
                jobs.append((key, group, ce[ids[grouping == group]].sum()))
    assert counts['old_ffn'] == counts['shuffled']
    rare_logits = logits.index_select(0, ids)
    gold = rare_logits.gather(1, y[ids, None]).squeeze(1)
    within = (rare_logits[:, tail_vocab].logsumexp(-1) - gold).sum()
    jobs.extend((('common_random', 0, ce[common].sum()), ('rare_within', 0, within)))
    for key in ('common_random', 'rare_within', 'pooled'):
        counts[key][0] = len(ids)
    for i, (key, group, loss) in enumerate(jobs):
        grad = torch.autograd.grad(loss, params, retain_graph=i + 1 < len(jobs), materialize_grads=True)
        grads[key][group] = flatten(grad)
        backward[key][group] += 1
    grads['pooled'][0] = grads['old_ffn'].sum(0)
    return grads, counts, backward


def orthonormal_rows(rows):
    assert rows.dtype == torch.float64 and rows.device.type == 'cpu' and torch.isfinite(rows).all()
    _, singular, vh = torch.linalg.svd(rows, full_matrices=False)
    cutoff = singular[:1] * (max(rows.shape) * torch.finfo(rows.dtype).eps)
    basis = vh[singular > cutoff].contiguous()
    torch.testing.assert_close(basis @ basis.T, torch.eye(len(basis), dtype=rows.dtype), rtol=0, atol=1e-12)
    return basis, singular


def collect_projections(model, arm, calibration, stream, tail_vocab, seed, dest, digest):
    params = trainables(model)
    device = tail_vocab.device
    rng = torch.Generator(device='cpu').manual_seed(seed)
    arrays, counts, backwards = {}, {}, {}
    totals = {key: torch.zeros(width, flatten(params).numel(), dtype=torch.float64, device=device)
              for key, width in GROUPS.items()}
    counts = {key: np.zeros(width, dtype=np.int64) for key, width in GROUPS.items()}
    backwards = {key: np.zeros_like(value) for key, value in counts.items()}
    timings = []
    model.train()
    with torch.autocast(device_type=device.type, enabled=False):
        for step, inputs, targets, keep, exposure in stream:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            x, y = nt.ids(inputs, device), nt.ids(targets, device)
            assert np.asarray(keep).all() and y.numel() == exposure['inputs'] == exposure['answers']
            ctx, features = trainer.make_features(model, x, arm['view'], *calibration)
            logits = model.predict(ctx, features)['logits'].squeeze(-2)
            assert logits.dtype == torch.float32 and logits.shape == (*y.shape, tail_vocab.numel())
            cluster = ctx.scores.detach().argmax(-1)
            assert ctx.scores.shape == (*y.shape, 4)
            grads, batch_counts, calls = batch_gradients(logits, y, cluster, tail_vocab, params, rng)
            assert sum(batch_counts['old_ffn']) == exposure['tails'] == exposure['tail_targets_present']
            for key in INTERVENTIONS:
                totals[key].add_(grads[key])
                counts[key] += batch_counts[key]
                backwards[key] += calls[key]
            end.record()
            end.synchronize()
            timings.append(dict(step=step, inputs=y.numel(), cuda_seconds=begin.elapsed_time(end) / 1000,
                                counts=batch_counts, backward_calls=calls))
            del ctx, features, logits, grads
    assert [row['step'] for row in timings] == list(GRAD_STEPS)
    assert sum(row['inputs'] for row in timings) == len(GRAD_STEPS) * BATCH * LENGTH
    assert all(param.grad is None for param in params)
    bases, audit = {}, {}
    started = perf_counter()
    for key in INTERVENTIONS:
        populated = counts[key] > 0
        means = totals[key].cpu()[populated] / torch.from_numpy(counts[key][populated])[:, None]
        basis, singular = orthonormal_rows(means)
        bases[key] = basis.to(device)
        for field, value in (('mean', means.numpy()), ('basis', basis.numpy()), ('singular', singular.numpy()),
                             ('count', counts[key]), ('backward_calls', backwards[key])):
            arrays[f'{key}/{field}'] = value
        audit[key] = dict(count=counts[key].tolist(), backward_calls=backwards[key].tolist(),
                          empty_rows=np.flatnonzero(~populated).tolist(), rank=len(basis), singular=singular.tolist(),
                          gradient_sha256=digest(means.numpy()), basis_sha256=digest(basis.numpy()))
    svd_seconds = perf_counter() - started
    np.savez_compressed(dest / 'projections.npz', **arrays, weights=exchange.WEIGHTS,
                        sizes=[param.numel() for param in params], steps=list(GRAD_STEPS))
    return bases, dict(groups=audit, batches=timings, cuda_seconds=sum(row['cuda_seconds'] for row in timings),
                       svd_and_transfer_seconds=svd_seconds)


@torch.no_grad()
def project_write(params, before, basis):
    delta = flatten(params) - before
    removed = basis.T @ (basis @ delta)
    if len(basis):
        projected = before + (delta - removed)
        for param, value in zip(params, projected.split([param.numel() for param in params]), strict=True):
            param.copy_(value.reshape_as(param))
    residual = (basis @ (flatten(params) - before)).norm()
    return torch.stack((delta.norm(), removed.norm(), residual))


def replay(model, optimizer, forward, stream, start, trace, cut, device, basis):
    params = trainables(model)
    rows = []
    clocks = start['group_steps'].copy()
    elapsed = start['optimizer_seconds']
    with torch.autocast(device_type=device.type, enabled=False):
        for step, inputs, targets, keep, exposure in stream:
            assert step == MIX + len(rows) + 1
            archived = trace[step - 1]
            assert int(archived['step']) == step and archived['phase'] == 'review'
            assert all(exposure[key] == int(archived[key]) for key in nr.EXPOSURES)
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            wall = perf_counter()
            begin.record()
            before = flatten(params)
            update = trainer.train_step(model, optimizer, forward, nt.ids(inputs, device), nt.ids(targets, device),
                                        torch.as_tensor(keep, device=device), cut)
            norms = project_write(params, before, basis)
            end.record()
            end.synchronize()
            seconds = begin.elapsed_time(end) / 1000
            wall = perf_counter() - wall
            ce, grad, top1 = (float(update[key]) for key in ('loss', 'norm', 'top1_sum'))
            proposed, removed, residual = norms.tolist()
            assert all(math.isfinite(value) for value in (ce, grad, top1, proposed, removed, residual, seconds, wall))
            assert int(update['admitted']) == exposure['answers'] and not update['skip_gain']
            if step == MIX + 1:
                assert (ce, grad, top1) == tuple(float(archived[key]) for key in ('ce', 'grad_norm', 'top1_nll_sum'))
            for key in clocks:
                clocks[key] += 1
            trainer.group_clocks(optimizer, clocks)
            elapsed += seconds
            rows.append(dict(step=step, review_step=step - MIX, **exposure, ce=ce, grad_norm=grad,
                             top1_nll_sum=top1, top1_nll=top1 / exposure['answers'], step_seconds=seconds,
                             step_wall_seconds=wall, proposed_norm=proposed, removed_norm=removed,
                             removed_ratio=removed / proposed if proposed else 0., rounded_span_residual=residual,
                             **{f'{group}_adam_step': clock for group, clock in clocks.items()}))
    assert len(rows) == END - MIX
    return rows, elapsed, clocks


def open_prior(u, tag, runs, upstream):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    sha, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_v15_protect'
    u.check_files(root, manifest['files'])
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings'] and settings['arms'] == list(ARMS)
    assert settings['rate_policies'] == p.RATE_POLICIES and settings['policy_order'] == list(p.POLICIES)
    assert settings['sums_axes'] == list(AXES) and settings['stream'] == runs[0]['stream']
    assert (settings['mix_step'], settings['end_step'], settings['batch']) == (MIX, END, BATCH)
    assert settings['calibration_rows'] == [0, p.CALIBRATION] and settings['test_rows'] == [p.CALIBRATION, DOCUMENTS]
    assert manifest['runs'] == {source['tag']: source['provenance'] for source in runs}
    assert manifest['upstream'] == upstream
    assert manifest['files']['access.json'] == manifest['access_sha256']
    assert u.read(root / 'verification.json') == manifest['verification']
    for name, digest in manifest['sources'].items():
        assert manifest['files']['src/' + Path(name).name] == digest
    counts, masks = runs[0]['counts'], runs[0]['masks']
    expected = dict(model=[source['tag'] for source in runs], lm=[source['cfg']['lm'] for source in runs],
                    arm=ARMS, policy=p.POLICIES, buckets=nr.BUCKETS, axes=AXES, counts=counts,
                    line=masks['line'], index=masks['index'], step=[MIX, *([END] * (len(p.POLICIES) - 1))])
    with np.load(root / 'document_sums.npz', allow_pickle=False) as saved:
        assert set(saved.files) == expected.keys() | {'sums'}
        for key, value in expected.items():
            assert saved[key].dtype == np.asarray(value).dtype, key
            np.testing.assert_array_equal(saved[key], value, err_msg=key)
        sums = saved['sums']
    assert sums.shape == (len(runs), len(ARMS), len(p.POLICIES), *counts.shape) and sums.dtype == np.float64
    assert np.isfinite(sums).all() and (sums >= 0).all() and not sums[..., counts == 0].any()
    assert u.sha(path) == sha
    return root, manifest, dict(path=str(path), sha256=sha, document_sums_sha256=manifest['files']['document_sums.npz']), sums[:, :, :len(RATE_POLICIES)].copy()


def study_arm(u, engine, telemetry, dest, source, arm, base, calibration, mixed, review, held, tail_vocab,
              totals, prior_root, prior, reused, emit):
    tag, label, cfg = source['tag'], arm['label'], source['cfg']
    view, masks, device = arm['view'], source['masks'], held.device
    assert arm.keys() == trainer.V15_FIELDS and arm['compatibility'] == exchange.ARMS[label]
    dest.mkdir(parents=True)

    def member(name):
        return branch.member(source, f'{label}/{name}')

    trace_path = member('trace.csv')
    _, clocks, writing = report.trace_metrics(trace_path, cfg, arm, totals)
    report.budget_row(source['root'], source['manifest'], u, cfg, arm, totals, clocks, writing,
                      dict(model=tag, lm=cfg['lm']))
    trace = nr.csv_rows(trace_path)
    finish = u.read(member('finish.json'))
    start, mix_sha = branch.archived_stage(u, source, arm, 'mix.pt', MIX, totals, clocks, finish)
    final, final_sha = branch.archived_stage(u, source, arm, 'final.pt', END, totals, clocks, finish)
    assert final['progress'] == finish['progress']
    past = prior['verification'][tag][label]
    assert (past['mix_sha256'], past['archived_final_sha256']) == (mix_sha, final_sha)
    assert past['policies']['ordinary']['archived_state_exact'] is True
    archived = report.read_documents(member('document_sums.npz'), cfg['eval_steps'], source['counts'], masks, 1)['top1']
    with np.load(member('top1_positions.npz'), allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['steps'], [MIX, END])
        positions = saved['top1']
    assert positions.shape == (2, DOCUMENTS, LENGTH) and positions.dtype == np.float32
    corners = archived[[cfg['eval_steps'].index(step) for step in (MIX, END)]]
    np.testing.assert_array_equal(nr.document_sums(positions, masks), corners)
    np.testing.assert_array_equal(reused[[0, -1]], corners)

    def build():
        return trainer.build_arm(base, arm, calibration[1], cfg['seed'])

    def score(model):
        before = engine.fingerprint(model)
        started = perf_counter()
        with torch.autocast(device_type=device.type, enabled=False):
            loss = trainer.evaluate(exchange.FrozenReader(model, view, calibration).eval(), held, BATCH)['top1']
        torch.cuda.synchronize(device)
        assert loss.shape == (DOCUMENTS, LENGTH) and loss.dtype == np.float32 and np.isfinite(loss).all()
        assert engine.fingerprint(model) == before
        return loss, nr.document_sums(loss, masks), perf_counter() - started

    model, optimizer = p.fork(build, start)
    cost.verify_budget(model, LENGTH, view, calibration[2], u.read(member('budget.json')))
    trainer.assert_checkpoint_equal(engine.snapshot(trainer.checkpoint_state(model, optimizer)), start)
    before = engine.fingerprint(model)
    telemetry.load_rng(start['rng'])
    bases, gradient_audit = collect_projections(model, arm, calibration, mixed, tail_vocab, cfg['seed'], dest, u.digest)
    assert engine.fingerprint(model) == before
    loss, sums, seconds = score(model)
    np.testing.assert_array_equal(loss, positions[0])
    np.testing.assert_array_equal(sums, reused[0])
    audit = dict(mix_sha256=mix_sha, archived_final_sha256=final_sha, gradients=gradient_audit,
                 projections_sha256=u.sha(dest / 'projections.npz'), reused={'frozen': dict(score_seconds=seconds)}, policies={})
    del model, optimizer, loss
    for rate in match.RATES[1:]:
        policy = match.rate_policy(rate)
        prefix = f'models/{tag}/{label}/{policy}'
        checkpoint = f'{prefix}/final.pt'
        stamp = prior['files'][checkpoint]
        assert u.sha(prior_root / checkpoint) == stamp == past['policies'][policy]['checkpoint_sha256']
        saved = torch.load(prior_root / checkpoint, map_location='cpu', weights_only=False)
        assert (saved['config'], saved['arm'], saved['references'], saved['source']) == (cfg, arm, source['refs'], source['provenance'])
        rates = {key: value * rate for key, value in arm['lr'].items()}
        assert (saved['policy'], saved['rate'], saved['lr'], saved['mix_sha256']) == (policy, rate, rates, mix_sha)
        progress = saved['progress']
        assert progress['step'] == END and progress['group_steps'] == dict.fromkeys(rates, END)
        np.testing.assert_array_equal([progress[key] for key in nr.EXPOSURES], totals[END])
        relative = f'{prefix}/trace.csv'
        rows = nr.csv_rows(report.member(prior_root, prior, relative))
        match.check_prior_trace(rows, trace, rates, ordinary=policy == 'ordinary')
        assert all(float(rows[0][key]) == float(trace[MIX][key]) for key in ('ce', 'grad_norm', 'top1_nll_sum'))
        report.close(progress['optimizer_seconds'], start['progress']['optimizer_seconds'] + sum(float(row['step_seconds']) for row in rows))
        model, optimizer = build()
        match.scaled_groups(optimizer, rates)
        trainer.restore_checkpoint(model, optimizer, saved)
        trainer.group_clocks(optimizer, progress['group_steps'])
        assert engine.fingerprint(model) == past['policies'][policy]['fingerprint']
        audit['reused'][policy] = dict(checkpoint_sha256=stamp, trace_sha256=prior['files'][relative])
        if policy == 'ordinary':
            trainer.assert_checkpoint_equal(saved, final)
            loss, sums, seconds = score(model)
            np.testing.assert_array_equal(loss, positions[1])
            np.testing.assert_array_equal(sums, reused[-1])
            audit['reused'][policy]['score_seconds'] = seconds
        del model, optimizer, saved

    panels = list(reused)
    for policy in INTERVENTIONS:
        model, optimizer = p.fork(build, start)
        assert {group['name']: group['lr'] for group in optimizer.param_groups} == arm['lr']
        telemetry.load_rng(start['rng'])
        model.train()
        forward = exchange.FrozenReader(model, view, calibration)
        rows, seconds, steps = replay(model, optimizer, forward, review, start['progress'], trace, arm['cut'], device, bases[policy])
        assert engine.fingerprint(model.model) == source['fingerprint']
        progress = dict(step=END, optimizer_seconds=seconds, group_steps=steps,
                        **dict(zip(nr.EXPOSURES, map(int, totals[END]), strict=True)))
        metadata = dict(config=cfg, arm=arm, references=source['refs'], source=source['provenance'], progress=progress,
                        policy=policy, rate=1., lr=arm['lr'], mix_sha256=mix_sha, projections_sha256=audit['projections_sha256'])
        folder = dest / policy
        restored, sha = match.save_verified(u, engine, telemetry, folder, build, model, optimizer, arm['lr'], metadata)
        del forward, model, optimizer
        nr.write_csv(folder / 'trace.csv', rows)
        loss, sums, score_seconds = score(restored)
        assert engine.fingerprint(restored.model) == source['fingerprint']
        panels.append(sums)
        np.savez_compressed(folder / 'scores.npz', sums=sums, top1=loss)
        audit['policies'][policy] = dict(checkpoint_sha256=sha, score_sha256=u.sha(folder / 'scores.npz'),
                                        review_cuda_seconds=sum(row['step_seconds'] for row in rows), score_seconds=score_seconds)
        u.save(folder / 'verification.json', audit['policies'][policy])
        emit('policy_complete', model=tag, arm=label, policy=policy)
        del restored, loss
    u.save(dest / 'verification.json', audit)
    return np.stack(panels), audit


def fit_matches(calibration, counts):
    common = nr.BUCKETS.index('common')
    support = int(counts[:, common].sum())
    assert support > 0
    means = calibration[..., common].mean(0).sum(-1) / support
    rates = means[:len(RATE_POLICIES)]
    detail = {f'{key}_common_nll': float(value) for key, value in zip(RATE_POLICIES, rates, strict=True)}
    return {key: dict(common_n=support, target_nll=float(target), **detail, **match.bracket(match.RATES, rates, target))
            for key, target in zip(INTERVENTIONS, means[len(RATE_POLICIES):], strict=True)}


def differences(test, matches):
    panel = {key: test[:, i] for i, key in enumerate(POLICIES)}
    excess = {}
    for key in POLICIES[1:]:
        yield (key, 'frozen', 'nll_difference'), panel[key] - panel['frozen']
    for key, bracket in matches.items():
        yield (key, 'ordinary', 'nll_difference'), panel[key] - panel['ordinary']
        if bracket['matched']:
            left, right = (panel[match.rate_policy(bracket[name])] for name in ('left_rate', 'right_rate'))
            weight = bracket['right_weight']
            excess[key] = (1 - weight) * (panel[key] - left) + weight * (panel[key] - right)
            yield (key, 'interpolated_ordinary', 'nll_difference'), excess[key]
    for left, right in (('old_ffn', 'shuffled'), ('old_ffn', 'pooled'), ('shuffled', 'pooled')):
        if left in excess and right in excess:
            yield (left, right, 'matched_excess_difference'), excess[left] - excess[right]


def paired_rows(test, counts, matches, *, draws=nr.DRAWS):
    pending = iter(differences(test, matches))
    while batch := list(islice(pending, report.CONTRAST_BATCH)):
        keys, delta = zip(*batch, strict=True)
        labels = (dict(policy=key, reference=ref, contrast=contrast, bucket=bucket)
                  for key, ref, contrast in keys for bucket in nr.BUCKETS)
        stats = nr.bootstrap(np.stack(delta, axis=2), counts, seed=nr.SEED, draws=draws)
        yield from (dict(**label, **stat) for label, stat in zip(labels, stats, strict=True))


def summary(identity, sums, counts):
    totals = sums.sum(axis=-2)
    for a, arm in enumerate(ARMS):
        for j, policy in enumerate(POLICIES):
            for k, bucket in enumerate(nr.BUCKETS):
                n = int(counts[:, k].sum())
                value = float(totals[a, j, k])
                yield dict(**identity, arm=arm, policy=policy, bucket=bucket, n=n, nll_sum=value,
                           nll=value / n if n else None,
                           delta_vs_mix=float((value - totals[a, 0, k]) / n) if n else None)


def write_results(out, runs, sums):
    masks, counts = runs[0]['masks'], runs[0]['counts']
    tags, lms = [s['tag'] for s in runs], [s['cfg']['lm'] for s in runs]
    cal, test = slice(0, p.CALIBRATION), slice(p.CALIBRATION, None)
    matched, paired, models, pooled = [], [], [], []
    for i, arm in enumerate(ARMS):
        matches = fit_matches(sums[:, i, :, cal], counts[cal])
        matched.extend(dict(arm=arm, policy=key, **row) for key, row in matches.items())
        paired.extend(dict(arm=arm, **row) for row in paired_rows(sums[:, i, :, test], counts[test], matches))
    for split, part in (('all', slice(None)), ('calibration', cal), ('test', test)):
        for i, (tag, lm) in enumerate(zip(tags, lms, strict=True)):
            models.extend(summary(dict(model=tag, lm=lm, split=split, n_models=1), sums[i, :, :, part], counts[part]))
        pooled.extend(summary(dict(model='pooled', lm='pooled', split=split, n_models=len(runs)),
                              sums[:, :, :, part].mean(0), counts[part]))
    for name, rows in (('model_summary', models), ('pooled', pooled), ('matches', matched), ('paired', paired)):
        nr.write_csv(out / f'{name}.csv', rows)
    np.savez_compressed(out / 'document_sums.npz', sums=sums, counts=counts, model=tags, lm=lms, arm=ARMS,
                        policy=POLICIES, step=[MIX, *([END] * (len(POLICIES) - 1))], axes=AXES,
                        buckets=nr.BUCKETS, line=masks['line'], index=masks['index'])


def run(name, tags, prior_tag):
    import engine
    import probe_capture
    import sae_collect
    import telemetry
    import universal as u

    names = (name, prior_tag, *tags)
    assert len(tags) == 4 and len(set(names)) == len(names)
    assert all(tag.isidentifier() and tag != 'pooled' for tag in names)
    workspace = os.environ['CUBLAS_WORKSPACE_CONFIG']
    assert workspace == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    corpus = 'inputs/dclm_extra'
    assert {sae_collect.corpus_path(u.read(u.ROOT / 'analysis' / tag / 'config.json')) for tag in tags} == {corpus}
    flags = [arg for asset in (corpus, *nt.ASSETS[1:]) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = exchange.copy_sources(u, out)
    for filename in (__file__, p.__file__, match.__file__, branch.__file__, branch.mass.__file__, match.nat_review.__file__):
        path = Path(filename).resolve()
        hashes[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    upstream = {}
    runs = [report.open_run(u, tag, upstream) for tag in tags]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    root, prior, binding, reused = open_prior(u, prior_tag, runs, upstream)
    live = {Path(path).name: digest for path, digest in hashes.items()}
    assert all(live[Path(path).name] == digest for path, digest in prior['sources'].items())
    cfg, masks = reference['cfg'], reference['masks']
    assert sae_collect.corpus_path(cfg) == corpus
    assert (cfg['mix'], cfg['mix'] + cfg['review'], cfg['batch'], cfg['test_rows']) == (MIX, END, BATCH, DOCUMENTS)
    assert nt.data.SPAN == LENGTH and masks['all'].shape == (DOCUMENTS, LENGTH)
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    corpus_root = u.ROOT / corpus
    train, index, groups = (np.load(corpus_root / f'{field}.npy', mmap_mode='r', allow_pickle=False)
                            for field in ('train', 'train_index', 'groups'))
    lo, hi = reference['stream']['train']['span']
    stream = list(nt.data.updates(train[lo:hi], groups, cfg))
    mixed, review = stream[GRAD_STEPS.start - 1:MIX], stream[MIX:]
    assert [step for step, *_ in mixed] == list(GRAD_STEPS)
    assert [step for step, *_ in review] == list(range(MIX + 1, END + 1))
    np.testing.assert_array_equal(match.nat_review.steps_and_counts(mixed + review), np.diff(totals, axis=0)[GRAD_STEPS.start - 1:])
    lo, hi = reference['stream']['test']['span']
    held_rows, held_index = train[lo:hi], index[lo:hi]
    assert held_rows.shape == (DOCUMENTS, LENGTH + 1) and held_rows.dtype == np.uint16
    np.testing.assert_array_equal(held_index, masks['index'])
    np.testing.assert_array_equal(np.arange(lo, hi), masks['line'])
    assert u.digest(held_rows, held_index) == reference['stream']['test']['sha256']
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held, tail_vocab = nt.ids(held_rows, device), torch.as_tensor(groups > 1, device=device)
    selected = {arm['label']: arm for arm in cfg['arms'] if arm['label'] in ARMS}
    assert selected.keys() == set(ARMS)
    views = {arm['view'] for arm in selected.values()}
    pieces = {piece for view in views for piece in view.split('+')}
    panels, verification = [], {}
    with (out / 'progress.jsonl').open('x', buffering=1, encoding='utf-8') as progress:
        def emit(event, **fields):
            message = json.dumps(dict(event=event, **fields), allow_nan=False)
            progress.write(message + '\n')
            print(message, flush=True)

        for i, source in enumerate(runs):
            tag, model_cfg = source['tag'], source['cfg']
            assets = out / 'assets' / tag
            assets.mkdir(parents=True)
            dclm, sae_dir, spec, inputs = sae_collect.assets(u, model_cfg, assets)
            assert dclm == corpus_root and spec == source['model'] and inputs == source['refs']['inputs']
            base = probe_capture.load_model(spec).eval().requires_grad_(False)
            assert engine.fingerprint(base) == source['fingerprint'] and groups.shape == (base.vocab,)
            basis, statistics = cost.load_calibration(branch.member(source, 'features.npz'), views, device)
            encoders = nt.load_encoders(sae_dir, spec, model_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
            panel, verification[tag] = [], {}
            for j, label in enumerate(ARMS):
                sums, audit = study_arm(u, engine, telemetry, out / 'models' / tag / label, source, selected[label],
                    base, (basis, statistics, encoders), mixed, review, held, tail_vocab, totals, root, prior, reused[i, j], emit)
                panel.append(sums)
                verification[tag][label] = audit
                emit('arm_complete', model=tag, arm=label)
            assert engine.fingerprint(base) == source['fingerprint']
            panels.append(np.stack(panel))
            del base, encoders, basis, statistics
    write_results(out, runs, np.stack(panels))
    u.save(out / 'verification.json', verification)
    settings = dict(command=[sys.executable, *sys.argv], prior=binding, corpus=corpus, stream=reference['stream'],
                    arms=ARMS, policy_order=POLICIES, rate_policies=p.RATE_POLICIES, sums_axes=AXES,
                    gradient_steps=list(GRAD_STEPS), weight_order=exchange.WEIGHTS, calibration_rows=[0, p.CALIBRATION],
                    test_rows=[p.CALIBRATION, DOCUMENTS], torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device), dtype='float32',
                    deterministic=True, tf32=False, cublas_workspace=workspace,
                    gradients='Use the MIX checkpoint and original steps 121–128. Full vocabulary CE by rare target and detached old FFN query top1. Shuffle rare IDs within each batch. Pooled reuses the four rare sums. Sample equally many common targets without replacement within each batch. Rare within uses only tail vocabulary logits. CPU shuffle and common sampling share one generator seeded by source config seed.',
                    projection='Average each nonempty summed gradient in FP64. Retain singular values above max(matrix shape) times FP64 epsilon times the leading singular value. Project the actual Adam displacement in FP64 and round once to parameter dtype. Preserve optimizer moments and clocks.',
                    matching='Use pooled common NLL over the first 512 held documents to choose the first adjacent rate bracket. Freeze endpoint interpolation for paired estimates on the remaining 1536 documents. Report unmatched brackets explicitly.',
                    bootstrap=dict(seed=nr.SEED, draws=nr.DRAWS, batch=nr.DRAW_BATCH, unit='paired test documents with fixed models'))
    u.save(out / 'settings.json', settings)
    for source in runs:
        path = Path(source['provenance']['path'])
        assert u.sha(path) == source['provenance']['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(path) == source['provenance']['sha256']
    u.check_files(root, prior['files'])
    assert u.sha(Path(binding['path'])) == binding['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in hashes.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    for tag, arms in verification.items():
        for label, audit in arms.items():
            folder = out / 'models' / tag / label
            assert u.sha(folder / 'projections.npz') == audit['projections_sha256']
            for key, record in audit['policies'].items():
                assert u.sha(folder / key / 'final.pt') == record['checkpoint_sha256']
                assert u.sha(folder / key / 'scores.npz') == record['score_sha256']
    u.seal(out, dict(kind='v5_v15_function', prior=binding, runs={s['tag']: s['provenance'] for s in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha, settings=settings, verification=verification))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--prior', required=True)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.prior)


if __name__ == '__main__':
    main()
