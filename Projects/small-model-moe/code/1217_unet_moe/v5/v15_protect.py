"""Test selective V15 review writes while Adam clocks and moments still advance."""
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

import review_match as match
import v15_exchange as exchange


branch, cost = match.branch, exchange.cost
trainer, report, nr, nt = exchange.trainer, exchange.report, exchange.nr, exchange.nt
MIX, END, BATCH, LENGTH, DOCUMENTS = exchange.MIX, exchange.END, exchange.BATCH, exchange.LENGTH, exchange.DOCUMENTS
CALIBRATION = match.CALIBRATION
RATE_POLICIES = {match.rate_policy(rate): rate for rate in match.RATES}
INTERVENTIONS = {
    'hold_D': ('hold', ('D',)),
    'hold_delta': ('hold', ('delta',)),
    'hold_both': ('hold', ('D', 'delta')),
    'hold_gate': ('hold', exchange.GROUPS['gate']),
    'hold_B': ('hold', ('B',)),
    'center_D': ('center', ('D',)),
    'center_delta': ('center', ('delta',)),
    'center_both': ('center', ('D', 'delta')),
}
POLICIES = (*RATE_POLICIES, *INTERVENTIONS)


@torch.no_grad()
def protect_writes(params, before, action):
    """Project actual Adam displacements. Adam moments still train on every step."""
    for key, old in before.items():
        param = params[key]
        if action == 'hold':
            param.copy_(old)
            assert torch.equal(param, old), key
        else:
            increment = param - old
            param.copy_(old + (increment - increment.mean(dim=0, keepdim=True)))
            residual = (param - old).double().mean(dim=0).abs()
            scale = old.abs().amax(dim=0) + increment.abs().amax(dim=0)
            assert (residual <= 4 * torch.finfo(param.dtype).eps * scale).all(), key


def review_step(model, optimizer, forward, x, y, valid, cut, action, keys):
    params = nt.trainables(model)
    before = {key: params[key].detach().clone() for key in keys}
    update = trainer.train_step(model, optimizer, forward, x, y, valid, cut)
    protect_writes(params, before, action)
    return update


def fork(build, saved):
    model, optimizer = build()
    trainer.restore_checkpoint(model, optimizer, saved)
    trainer.group_clocks(optimizer, saved['progress']['group_steps'])
    return model, optimizer


def replay(model, optimizer, forward, stream, start, trace, cut, device, policy, assess):
    action, keys = INTERVENTIONS[policy] if policy in INTERVENTIONS else (None, ())
    rows = []
    clocks = start['group_steps'].copy()
    elapsed = start['optimizer_seconds']
    with torch.autocast(device_type=device.type, enabled=False):
        for step, inputs, targets, keep, exposure in stream:
            assert step == MIX + 1 + len(rows)
            archived = trace[step - 1]
            assert int(archived['step']) == step and archived['phase'] == 'review'
            assert all(exposure[key] == int(archived[key]) for key in nr.EXPOSURES)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            wall_start = perf_counter()
            begin.record()
            update = review_step(model, optimizer, forward, nt.ids(inputs, device), nt.ids(targets, device),
                                 torch.as_tensor(keep, device=device), cut, action, keys)
            end.record()
            end.synchronize()
            seconds = begin.elapsed_time(end) / 1000
            wall = perf_counter() - wall_start
            ce, norm, top1 = (float(update[key]) for key in ('loss', 'norm', 'top1_sum'))
            assert all(math.isfinite(value) and value >= 0 for value in (ce, norm, top1, seconds, wall))
            assert int(update['admitted']) == exposure['answers'] and not update['skip_gain']
            top1_mean = top1 / exposure['answers']
            if policy == 'ordinary' or step == MIX + 1:
                assert (ce, norm, top1, top1_mean) == tuple(float(archived[key]) for key in
                       ('ce', 'grad_norm', 'top1_nll_sum', 'top1_nll')), (policy, step)
            for group in clocks:
                clocks[group] += 1
            trainer.group_clocks(optimizer, clocks)
            elapsed += seconds
            rows.append(dict(step=step, review_step=step - MIX, **exposure, ce=ce, grad_norm=norm,
                             top1_nll_sum=top1, top1_nll=top1_mean, step_seconds=seconds, step_wall_seconds=wall,
                             **{f'{group}_adam_step': clock for group, clock in clocks.items()}))
            if policy == 'ordinary':
                assess(model, step)
    assert len(rows) == END - MIX
    return rows, elapsed, clocks


def arm_study(u, engine, telemetry, dest, source, arm, base, calibration, stream, held, totals, emit):
    cfg, masks, counts = (source[key] for key in ('cfg', 'masks', 'counts'))
    _, stats, encoders = calibration
    tag, label, view = source['tag'], arm['label'], arm['view']
    assert arm.keys() == trainer.V15_FIELDS and arm['compatibility'] == exchange.ARMS[label]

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
    assert start['weights'].keys() == final['weights'].keys() == set(exchange.WEIGHTS)
    archived = report.read_documents(member('document_sums.npz'), cfg['eval_steps'], counts, masks, 1)['top1']
    marks = dict(zip(cfg['eval_steps'], archived, strict=True))
    with np.load(member('top1_positions.npz'), allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['steps'], [MIX, END])
        expected = raw['top1']
    assert expected.dtype == np.float32 and expected.shape == (2, DOCUMENTS, LENGTH)
    report.close(nr.document_sums(expected, masks), np.stack([marks[MIX], marks[END]]))

    def build():
        return trainer.build_arm(base, arm, stats, cfg['seed'])

    def score(model):
        fingerprint = engine.fingerprint(model)
        start_time = perf_counter()
        with torch.autocast(device_type=held.device.type, enabled=False):
            loss = trainer.evaluate(exchange.FrozenReader(model, view, calibration).eval(), held, BATCH)['top1']
        torch.cuda.synchronize(held.device)
        assert loss.shape == masks['all'].shape and loss.dtype == np.float32 and np.isfinite(loss).all()
        assert engine.fingerprint(model) == fingerprint
        return loss, nr.document_sums(loss, masks), perf_counter() - start_time

    reproduced_steps = []

    def assess(model, step):
        if step in marks and step != END:
            _, sums, _ = score(model)
            np.testing.assert_array_equal(sums, marks[step], err_msg=f'{label}/{step}')
            reproduced_steps.append(step)
            model.train()

    def audit_corner(loss, sums, index, step):
        checks = exchange.audit_corner(loss, sums, expected[index], marks[step], counts)
        np.testing.assert_array_equal(loss, expected[index], err_msg=f'{label}/{step} positions')
        np.testing.assert_array_equal(sums, marks[step], err_msg=f'{label}/{step} documents')
        return checks

    model, optimizer = fork(build, start)
    cost.verify_budget(model, LENGTH, view, encoders, u.read(member('budget.json')))
    trainer.assert_checkpoint_equal(engine.snapshot(trainer.checkpoint_state(model, optimizer)), start)
    telemetry.load_rng(start['rng'])
    loss, frozen, seconds = score(model)
    panels = {'frozen': frozen}
    audit = dict(mix_sha256=mix_sha, archived_final_sha256=final_sha,
                 frozen=dict(**audit_corner(loss, frozen, 0, MIX), score_seconds=seconds, updates=0), policies={})
    emit('policy_complete', model=tag, arm=label, policy='frozen')
    del model, optimizer, loss

    # Require exact ordinary reproduction before the scaled and protected runs.
    for policy in ('ordinary', *(name for name in POLICIES if name not in ('ordinary', 'frozen'))):
        model, optimizer = fork(build, start)
        scale = 1. if policy in INTERVENTIONS else RATE_POLICIES[policy]
        rates = {group: lr * scale for group, lr in arm['lr'].items()}
        match.scaled_groups(optimizer, rates)
        telemetry.load_rng(start['rng'])
        model.train()
        torch.cuda.reset_peak_memory_stats(held.device)
        rows, seconds, group_steps = replay(model, optimizer, exchange.FrozenReader(model, view, calibration),
                                            stream, start['progress'], trace, arm['cut'], held.device, policy, assess)
        peak = torch.cuda.max_memory_allocated(held.device)
        assert engine.fingerprint(model.model) == source['fingerprint']
        if policy == 'ordinary':
            trainer.assert_checkpoint_equal(engine.snapshot(trainer.checkpoint_state(model, optimizer)), final)
            assert reproduced_steps == [step for step in cfg['eval_steps'] if MIX < step < END]
        if policy in INTERVENTIONS and INTERVENTIONS[policy][0] == 'hold':
            params = nt.trainables(model)
            for key in INTERVENTIONS[policy][1]:
                torch.testing.assert_close(params[key].detach().cpu(), start['weights'][key], atol=0, rtol=0)
        progress = dict(step=END, optimizer_seconds=seconds, group_steps=group_steps,
                        **dict(zip(nr.EXPOSURES, map(int, totals[END]), strict=True)))
        metadata = dict(config=cfg, arm=arm, references=source['refs'], source=source['provenance'],
                        progress=progress, policy=policy, rate=scale, lr=rates, mix_sha256=mix_sha)
        folder = dest / policy
        restored, digest = match.save_verified(u, engine, telemetry, folder, build, model, optimizer, rates, metadata)
        del model, optimizer
        nr.write_csv(folder / 'trace.csv', rows)
        loss, sums, score_seconds = score(restored)
        assert engine.fingerprint(restored.model) == source['fingerprint']
        panels[policy] = sums
        record = dict(checkpoint_sha256=digest, fingerprint=engine.fingerprint(restored),
                      review_cuda_seconds=sum(row['step_seconds'] for row in rows), score_seconds=score_seconds,
                      peak_review_allocated_bytes=peak, updates=len(rows))
        if policy == 'ordinary':
            record.update(audit_corner(loss, sums, 1, END), archived_state_exact=True,
                          archived_eval_steps=[MIX, *reproduced_steps, END])
        audit['policies'][policy] = record
        emit('policy_complete', model=tag, arm=label, policy=policy)
        del restored, loss
    return np.stack([panels[policy] for policy in POLICIES]), audit


def fit_matches(calibration_panel, calibration_counts):
    """Fix every bracket using only pooled common-token calibration loss."""
    bucket = nr.BUCKETS.index('common')
    support = int(calibration_counts[:, bucket].sum())
    assert support > 0
    means = calibration_panel[..., bucket].mean(axis=0).sum(axis=-1) / support
    losses = means[:len(RATE_POLICIES)]
    detail = {f'{policy}_common_nll': float(loss) for policy, loss in zip(RATE_POLICIES, losses, strict=True)}
    return {policy: dict(common_n=support, target_nll=float(means[POLICIES.index(policy)]), **detail,
                         **match.bracket(match.RATES, losses, means[POLICIES.index(policy)]))
            for policy in INTERVENTIONS}


def differences(test_panel, matches):
    panel = {policy: test_panel[:, i] for i, policy in enumerate(POLICIES)}
    mix = panel['frozen']
    for policy in POLICIES:
        if policy != 'frozen':
            yield (policy, 'frozen'), panel[policy] - mix
    for policy, bracket in matches.items():
        yield (policy, 'ordinary'), panel[policy] - panel['ordinary']
        if bracket['matched']:
            left, right = (panel[match.rate_policy(bracket[key])] for key in ('left_rate', 'right_rate'))
            weight = bracket['right_weight']
            delta = (1 - weight) * (panel[policy] - left) + weight * (panel[policy] - right)
            yield (policy, 'interpolated_ordinary'), delta


def paired_rows(test_panel, counts, matches, *, draws=nr.DRAWS):
    pending = iter(differences(test_panel, matches))
    while batch := list(islice(pending, report.CONTRAST_BATCH)):
        comparisons, deltas = zip(*batch, strict=True)
        metadata = (dict(policy=policy, reference=reference, bucket=bucket)
                    for policy, reference in comparisons for bucket in nr.BUCKETS)
        stats = nr.bootstrap(np.stack(deltas, axis=2), counts, seed=nr.SEED, draws=draws)
        yield from (dict(**key, **stat) for key, stat in zip(metadata, stats, strict=True))


def summary_rows(identity, panel, arms, counts):
    support = counts.sum(axis=0)
    totals = panel.sum(axis=-2)
    for i, arm in enumerate(arms):
        for j, policy in enumerate(POLICIES):
            for k, bucket in enumerate(nr.BUCKETS):
                n, total = int(support[k]), float(totals[i, j, k])
                yield dict(**identity, arm=arm, policy=policy, bucket=bucket, n=n, nll_sum=total,
                           nll=total / n if n else None,
                           delta_vs_mix=float((total - totals[i, 0, k]) / n) if n else None)


def write_results(out, runs, sums, arms):
    masks, counts = runs[0]['masks'], runs[0]['counts']
    tags = [source['tag'] for source in runs]
    lms = [source['cfg']['lm'] for source in runs]
    matches = [fit_matches(sums[:, i, :, :CALIBRATION], counts[:CALIBRATION]) for i in range(len(arms))]
    nr.write_csv(out / 'matches.csv', [dict(arm=arm, policy=policy, **row)
                                     for arm, block in zip(arms, matches, strict=True) for policy, row in block.items()])
    nr.write_csv(out / 'paired.csv', [dict(arm=arm, **row) for i, arm in enumerate(arms)
                                     for row in paired_rows(sums[:, i, :, CALIBRATION:], counts[CALIBRATION:], matches[i])])
    model_rows, pooled_rows = [], []
    for split, part in (('all', slice(None)), ('calibration', slice(0, CALIBRATION)), ('test', slice(CALIBRATION, None))):
        for i, (tag, lm) in enumerate(zip(tags, lms, strict=True)):
            identity = dict(model=tag, lm=lm, split=split, n_models=1)
            model_rows.extend(summary_rows(identity, sums[i, :, :, part], arms, counts[part]))
        identity = dict(model='pooled', lm='pooled', split=split, n_models=len(runs))
        pooled_rows.extend(summary_rows(identity, sums[:, :, :, part].mean(axis=0), arms, counts[part]))
    nr.write_csv(out / 'model_summary.csv', model_rows)
    nr.write_csv(out / 'pooled.csv', pooled_rows)
    axes = ['model', 'arm', 'policy', 'document', 'bucket']
    np.savez_compressed(out / 'document_sums.npz', sums=sums, counts=counts, model=tags, lm=lms, arm=arms,
                        policy=POLICIES, step=[MIX if p == 'frozen' else END for p in POLICIES], axes=axes,
                        buckets=nr.BUCKETS, line=masks['line'], index=masks['index'])
    return axes


def run(name, tags, arms):
    import engine
    import probe_capture
    import sae_collect
    import telemetry
    import universal as u

    assert name.isidentifier() and len(tags) == len(set(tags)) == 4
    assert all(tag.isidentifier() and tag not in (name, 'pooled') for tag in tags)
    assert len(arms) == len(set(arms)) > 0 and set(arms) <= exchange.ARMS.keys()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    preflight = {sae_collect.corpus_path(u.read(u.ROOT / 'analysis' / tag / 'config.json')) for tag in tags}
    assert preflight == {'inputs/dclm_extra'}
    corpus, = preflight
    flags = [arg for asset in (corpus, *nt.ASSETS[1:]) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = exchange.copy_sources(u, out)
    for filename in (__file__, match.__file__, branch.__file__, branch.mass.__file__, match.nat_review.__file__):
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
    cfg, masks = reference['cfg'], reference['masks']
    assert sae_collect.corpus_path(cfg) == corpus
    assert (cfg['mix'], cfg['mix'] + cfg['review'], cfg['batch'], cfg['test_rows']) == (MIX, END, BATCH, DOCUMENTS)
    assert nt.data.SPAN == LENGTH and masks['all'].shape == (DOCUMENTS, LENGTH)
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    corpus_root = u.ROOT / corpus
    train, index, groups = (np.load(corpus_root / f'{key}.npy', mmap_mode='r', allow_pickle=False)
                            for key in ('train', 'train_index', 'groups'))
    lo, hi = reference['stream']['train']['span']
    stream = list(nt.data.updates(train[lo:hi], groups, cfg))[MIX:]
    assert [step for step, *_ in stream] == list(range(MIX + 1, END + 1))
    np.testing.assert_array_equal(match.nat_review.steps_and_counts(stream), np.diff(totals, axis=0)[MIX:])
    lo, hi = reference['stream']['test']['span']
    held_rows, held_index = train[lo:hi], index[lo:hi]
    assert held_rows.shape == (DOCUMENTS, LENGTH + 1) and held_rows.dtype == np.uint16
    np.testing.assert_array_equal(held_index, masks['index'])
    np.testing.assert_array_equal(masks['line'], np.arange(lo, hi))
    assert u.digest(held_rows, held_index) == reference['stream']['test']['sha256']

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = nt.ids(held_rows, device)
    selected = {arm['label']: arm for arm in cfg['arms'] if arm['label'] in arms}
    assert selected.keys() == set(arms)
    views = {arm['view'] for arm in selected.values()}
    pieces = {piece for view in views for piece in view.split('+')}
    values, verification = [], {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **fields):
            message = json.dumps(dict(event=event, **fields), allow_nan=False)
            progress.write(message + '\n')
            print(message, flush=True)

        for source in runs:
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
            for label in arms:
                sums, verification[tag][label] = arm_study(u, engine, telemetry, out / 'models' / tag / label,
                    source, selected[label], base, (basis, statistics, encoders), stream, held, totals, emit)
                panel.append(sums)
                emit('arm_complete', model=tag, arm=label)
            assert engine.fingerprint(base) == source['fingerprint']
            values.append(np.stack(panel))
            del base, encoders, basis, statistics
    axes = write_results(out, runs, np.stack(values), arms)
    u.save(out / 'verification.json', verification)
    settings = dict(command=[sys.executable, *sys.argv], corpus=corpus, stream=reference['stream'], arms=arms,
                    rate_policies=RATE_POLICIES, interventions=INTERVENTIONS, policy_order=POLICIES,
                    mix_step=MIX, end_step=END, batch=BATCH, sums_axes=axes,
                    calibration_rows=[0, CALIBRATION], test_rows=[CALIBRATION, DOCUMENTS],
                    training='Each branch restores MIX weights, AdamW and RNG. All nonzero policies replay the same common-only review. Hold and center change parameter writes after Adam. Moments and clocks advance normally.',
                    matching='First adjacent bracket in rate order using pooled calibration common-token NLL. Freeze its weight for paired test-document NLL differences. Unbracketed targets get no interpolated contrast.',
                    scoring='Original FP32 Top1, FP64 document sums. Pooled NLL weights documents by bucket tokens and models equally. Paired signs are policy minus reference.',
                    timing='CUDA step events include the write intervention. Evaluation is timed separately.',
                    bootstrap=dict(seed=nr.SEED, draws=nr.DRAWS, batch=nr.DRAW_BATCH),
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), dtype='float32', deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    for source in runs:
        path = Path(source['provenance']['path'])
        assert u.sha(path) == source['provenance']['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(path) == source['provenance']['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in hashes.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    for tag, by_arm in verification.items():
        for arm, audit in by_arm.items():
            for policy, record in audit['policies'].items():
                assert u.sha(out / 'models' / tag / arm / policy / 'final.pt') == record['checkpoint_sha256']
    u.seal(out, dict(kind='v5_v15_protect', runs={source['tag']: source['provenance'] for source in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha,
                     settings=settings, verification=verification))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--arms', nargs='+', choices=tuple(exchange.ARMS), required=True)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.arms)


if __name__ == '__main__':
    main()
