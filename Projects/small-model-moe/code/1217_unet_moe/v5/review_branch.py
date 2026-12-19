"""Replay common-only review with one change to the training loss per branch."""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

import review_mass as mass
from nat_review import exact
from review_mass import member, nr, nt, report, trainer, v06


MIX, END = 128, 192
BRANCHES = ('ordinary', 'within', 'mass', 'observed')
STEPS = dict(frozen=MIX, **dict.fromkeys(BRANCHES, END))


def observe_labels(support, target, valid):
    """Extend a review-only vocabulary using the current supervised targets."""
    labels = target[valid].unique()
    support[labels] = True


def conditional_loss(logits, target, valid, support):
    """Select supervised rows before gathering targets from the restricted softmax."""
    scores = logits[valid].masked_fill(~support, -torch.inf)
    return -scores.log_softmax(-1).gather(-1, target[valid].unsqueeze(-1)).mean()


def mass_loss(logits, valid, common):
    scores = logits[valid]
    scores = scores - scores.detach().amax(-1, keepdim=True)
    common_log_mass = scores[:, common].logsumexp(-1)
    tail_log_mass = scores[:, ~common].logsumexp(-1)
    delta = tail_log_mass - common_log_mass
    return torch.logaddexp(delta, torch.zeros_like(delta)).mean()


def restricted_step(model, optimizer, forward, x, y, valid, policy, support):
    optimizer.zero_grad(set_to_none=True)
    logits = forward(x)['logits'].squeeze(-2)
    assert logits.dtype == torch.float32 and logits.ndim == y.ndim + 1
    loss = mass_loss(logits, valid, support) if policy == 'mass' else conditional_loss(logits, y, valid, support)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(list(nt.trainables(model).values()), 1., foreach=False,
                                         error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=loss.detach(), norm=norm.detach())


def paired_rows(panels, counts, draws):
    """Use identical document draws across all contrasts and four fixed models."""
    blocks, keys = [], []
    for (arm, policy), current in panels.items():
        if policy == 'frozen':
            continue
        references = ('frozen',) if policy == 'ordinary' else ('frozen', 'ordinary')
        for base in references:
            blocks.append(current - panels[arm, base])
            keys.extend(dict(arm=arm, policy=policy, base_policy=base, metric=metric, bucket=bucket)
                        for metric in mass.METRICS for bucket in nr.BUCKETS)
    delta = np.concatenate(blocks, axis=1).transpose(0, 2, 1, 3)
    return [dict(key, **stat) for key, stat in zip(keys, nr.bootstrap(delta, counts, draws=draws), strict=True)]


def archived_stage(u, source, arm_cfg, filename, step, totals, clocks, finish):
    relative = f"{arm_cfg['label']}/{filename}"
    path = member(source, relative)
    digest = source['manifest']['files'][relative]
    assert u.sha(path) == digest == finish['checkpoints'][filename]
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert (saved['config'], saved['arm'], saved['references']) == (source['cfg'], arm_cfg, source['refs'])
    progress = saved['progress']
    assert progress['step'] == step and progress['group_steps'] == dict.fromkeys(arm_cfg['lr'], step)
    assert [progress[key] for key in nr.EXPOSURES] == totals[step].tolist()
    report.close(progress['optimizer_seconds'], clocks[step, 0])
    return saved, digest


def replay(model, optimizer, forward, stream, mix_progress, policy, common, device, archived_trace, cut):
    observed = torch.zeros_like(common)
    support = observed if policy == 'observed' else common
    rows = []
    optimizer_seconds = mix_progress['optimizer_seconds']
    clocks = mix_progress['group_steps'].copy()
    with torch.autocast(device_type=device.type, enabled=False):
        for step, inputs, targets, keep, exposure in stream:
            begin = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            begin.record()
            x, y = nt.ids(inputs, device), nt.ids(targets, device)
            valid = torch.as_tensor(keep, device=device)
            if policy == 'ordinary':
                update = trainer.train_step(model, optimizer, forward, x, y, valid, cut)
            else:
                if policy == 'observed':
                    observe_labels(support, y, valid)
                update = restricted_step(model, optimizer, forward, x, y, valid, policy, support)
            finish.record()
            finish.synchronize()
            seconds = begin.elapsed_time(finish) / 1000
            optimizer_seconds += seconds
            for group in clocks:
                clocks[group] += 1
            trainer.group_clocks(optimizer, clocks)
            ce, norm = float(update['loss']), float(update['norm'])
            assert math.isfinite(ce) and math.isfinite(norm)
            if policy == 'ordinary':
                archived = archived_trace[step - 1]
                assert ce == float(archived['ce']) and norm == float(archived['grad_norm']), step
            size = len(common) if policy == 'ordinary' else int(support.sum())
            rows.append(dict(step=step, review_step=step - MIX, **exposure, ce=ce, grad_norm=norm,
                             label_set_size=size, step_seconds=seconds,
                             **{f'{group}_adam_step': clock for group, clock in clocks.items()}))
    return rows, optimizer_seconds, clocks, observed


def save_branch(u, engine, telemetry, dest, build, model, optimizer, metadata, observed):
    dest.mkdir(parents=True)
    path = dest / 'final.pt'
    payload = dict(**trainer.checkpoint_state(model, optimizer), **metadata, rng=telemetry.store_rng('cuda'))
    if metadata['policy'] == 'observed':
        payload['observed_support'] = observed
    payload = engine.snapshot(payload)
    torch.save(payload, path)
    digest = u.sha(path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    exact({k: v for k, v in saved.items() if k != 'rng'}, {k: v for k, v in payload.items() if k != 'rng'})
    restored, opt = build()
    trainer.restore_checkpoint(restored, opt, saved)
    trainer.group_clocks(opt, metadata['progress']['group_steps'])
    trainer.assert_checkpoint_equal(trainer.checkpoint_state(restored, opt), trainer.checkpoint_state(model, optimizer))
    assert engine.fingerprint(restored) == engine.fingerprint(model) and u.sha(path) == digest
    return restored.eval(), digest


def branch_arm(u, engine, telemetry, dest, source, arm_cfg, base, calibration, stream, held, groups,
               totals, run_summary, device, options):
    cfg, masks, counts = (source[key] for key in ('cfg', 'masks', 'counts'))
    basis, statistics, encoders = calibration
    label, view = arm_cfg['label'], arm_cfg['view']
    assert arm_cfg['mode'] in v06.SINGLE
    finish = u.read(member(source, f'{label}/finish.json'))
    assert finish['reload_matches'] is True
    trace_path = member(source, f'{label}/trace.csv')
    _, clocks, _ = report.trace_metrics(trace_path, cfg, arm_cfg, totals)
    trace = nr.csv_rows(trace_path)
    start, mix_sha = archived_stage(u, source, arm_cfg, 'mix.pt', MIX, totals, clocks, finish)
    final, final_sha = archived_stage(u, source, arm_cfg, 'final.pt', END, totals, clocks, finish)
    assert final['progress'] == finish['progress']
    archived = report.read_documents(member(source, f'{label}/document_sums.npz'), cfg['eval_steps'],
                                     counts, masks, 1)['top1']
    logged = nr.read_summary(member(source, f'{label}/summary.csv'))
    for step in (MIX, END):
        for bucket in nr.BUCKETS:
            key = label, step, bucket
            assert logged[key] == run_summary[key]

    def build():
        return trainer.build_arm(base, arm_cfg, statistics, cfg['seed'])

    def context(model, x):
        return trainer.make_features(model, x, view, basis, statistics, encoders)

    def score(model):
        fingerprint = engine.fingerprint(model)
        result = mass.score_panel(lambda x: model.top1(*context(model, x)), held, masks, groups, device)
        assert engine.fingerprint(model) == fingerprint
        return result

    def audit(replay_nll, step):
        expected = archived[cfg['eval_steps'].index(step)]
        result = mass.verify_top1(replay_nll, expected, counts, logged, label, step, 1)
        np.testing.assert_array_equal(replay_nll, expected)
        return result

    def fork():
        model, optimizer = build()
        trainer.restore_checkpoint(model, optimizer, start)
        trainer.group_clocks(optimizer, start['progress']['group_steps'])
        return model, optimizer

    model, optimizer = fork()
    frozen, replay_nll = score(model.eval())
    verification = dict(mix_sha256=mix_sha, archived_final_sha256=final_sha, frozen=audit(replay_nll, MIX))
    panels = {(label, 'frozen'): frozen}
    del model, optimizer
    common = torch.as_tensor(groups <= 1, device=device)
    base_parameters = dict(base.named_parameters())
    for policy in BRANCHES:
        model, optimizer = fork()
        telemetry.load_rng(start['rng'])
        model.train()
        rows, seconds, group_steps, observed = replay(model, optimizer, lambda x: model.predict(*context(model, x)),
                                                      stream, start['progress'], policy, common, device, trace,
                                                      arm_cfg['cut'])
        assert [row['step'] for row in rows] == list(range(MIX + 1, END + 1))
        assert all(torch.equal(p, base_parameters[name]) for name, p in model.model.named_parameters()
                   if not p.requires_grad)
        if policy == 'ordinary':
            current = engine.snapshot(trainer.checkpoint_state(model, optimizer))
            trainer.assert_checkpoint_equal(current, final)
        progress = dict(step=END, optimizer_seconds=seconds, group_steps=group_steps,
                        **{key: int(value) for key, value in zip(nr.EXPOSURES, totals[END], strict=True)})
        metadata = dict(config=cfg, arm=arm_cfg, references=source['refs'], progress=progress, policy=policy,
                        options=options, source=source['provenance'], mix_sha256=mix_sha)
        folder = dest / policy
        restored, digest = save_branch(u, engine, telemetry, folder, build, model, optimizer, metadata, observed)
        del model, optimizer
        nr.write_csv(folder / 'trace.csv', rows)
        sums, replay_nll = score(restored)
        panels[label, policy] = sums
        verification[policy] = dict(checkpoint_sha256=digest, fingerprint=engine.fingerprint(restored))
        if policy == 'ordinary':
            verification[policy].update(audit(replay_nll, END), archived_state_exact=True)
        del restored
    return panels, verification


def copy_sources(u, out, telemetry):
    hashes = mass.copy_sources(u, out)
    for filename in (__file__, trainer.v09.__file__, telemetry.__file__):
        path = Path(filename).resolve()
        hashes[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return hashes


def write_results(out, runs, by_model, draws):
    counts, masks = runs[0]['counts'], runs[0]['masks']
    model_rows = []
    for source, panel in zip(runs, by_model, strict=True):
        model_rows.extend(mass.summary_rows(dict(model=source['tag'], lm=source['cfg']['lm'], n_models=1),
                                            panel, counts, STEPS))
    panels = {key: np.stack([panel[key] for panel in by_model]) for key in by_model[0]}
    pooled = {key: values.mean(0) for key, values in panels.items()}
    pooled_rows = mass.summary_rows(dict(model='pooled', lm='pooled', n_models=len(runs)), pooled, counts, STEPS)
    for filename, rows in (('model_summary.csv', model_rows), ('summary.csv', pooled_rows)):
        nr.write_csv(out / filename, [dict(('policy' if key == 'stage' else key, value)
                                           for key, value in row.items()) for row in rows])
    nr.write_csv(out / 'paired.csv', paired_rows(panels, counts, draws))
    np.savez_compressed(out / 'document_sums.npz', sums=np.stack(list(panels.values()), axis=1), counts=counts,
                        model=[source['tag'] for source in runs], lm=[source['cfg']['lm'] for source in runs],
                        arm=[arm for arm, _ in panels], policy=[policy for _, policy in panels],
                        step=[STEPS[policy] for _, policy in panels], metrics=mass.METRICS, buckets=nr.BUCKETS,
                        line=masks['line'], index=masks['index'])


def run(args):
    import engine
    import probe_capture
    import sae_collect
    import telemetry
    import universal as u

    assert all(name.isidentifier() for name in (args.name, *args.runs, *args.arms))
    assert len(args.runs) == len(set(args.runs)) == 4 and not {args.name, 'pooled'}.intersection(args.runs)
    assert len(args.arms) == len(set(args.arms)) > 0 and args.draws > 0
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*nt.ASSETS, *(f'analysis/{tag}' for tag in args.runs))
    flags = [field for asset in assets for field in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = copy_sources(u, out, telemetry)
    upstream = {}
    runs = [report.open_run(u, tag, upstream) for tag in args.runs]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    cfg = reference['cfg']
    assert (cfg['mix'], cfg['review'], cfg['batch'], cfg['test_rows']) == (MIX, END - MIX, mass.BATCH, 2048)
    arms = {arm['label']: arm for arm in cfg['arms']}
    selected = [arms[label] for label in args.arms]
    assert all(arm['mode'] in v06.SINGLE for arm in selected)
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], reference['masks'])
    dclm = u.ROOT / 'inputs/dclm'
    train, groups = (np.load(dclm / name, mmap_mode='r', allow_pickle=False) for name in ('train.npy', 'groups.npy'))
    lo, hi = reference['stream']['train']['span']
    train_stream = list(nt.data.updates(train[lo:hi], groups, cfg))
    stream = train_stream[MIX:]
    lo, hi = reference['stream']['test']['span']
    held = train[lo:hi]
    assert u.digest(held, reference['masks']['index']) == reference['stream']['test']['sha256']

    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    views = {arm['view'] for arm in selected}
    pieces = {piece for view in views for piece in view.split('+')}
    options = vars(args)
    by_model, verification = [], {}
    for source in runs:
        tag, source_cfg = source['tag'], source['cfg']
        dest = out / 'models' / tag
        dest.mkdir(parents=True)
        root, sae_dir, spec, inputs = sae_collect.assets(u, source_cfg, dest)
        assert root == dclm and spec == source['model'] and inputs == source['refs']['inputs']
        base = probe_capture.load_model(spec).eval().requires_grad_(False)
        assert engine.fingerprint(base) == source['fingerprint'] and groups.shape == (base.vocab,)
        basis, statistics = mass.load_calibration(member(source, 'features.npz'), views, device)
        encoders = nt.load_encoders(sae_dir, spec, source_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
        logged = nr.read_summary(member(source, 'summary.csv'))
        panel, verification[tag] = {}, {}
        for arm in selected:
            label = arm['label']
            measured, audit = branch_arm(u, engine, telemetry, dest / label, source, arm, base,
                                         (basis, statistics, encoders), stream, held, groups, totals, logged,
                                         device, options)
            panel.update(measured)
            verification[tag][label] = audit
            print(tag, label, 'review branches verified', flush=True)
        assert engine.fingerprint(base) == source['fingerprint']
        del base, encoders
        by_model.append(panel)
    write_results(out, runs, by_model, args.draws)
    u.save(out / 'verification.json', verification)
    settings = dict(options=options, command=[sys.executable, *sys.argv], torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    dtype='float32', deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], stream=reference['stream'],
                    steps=STEPS, bootstrap_seed=nr.SEED, bootstrap_draws=args.draws, bootstrap_batch=nr.DRAW_BATCH,
                    bootstrap='Average document sums across four fixed models, resample paired documents, and divide by sampled bucket token count. Percentile 95% intervals omit zero-support draws.',
                    objectives=dict(ordinary='Full-vocabulary CE', within='Common-conditional CE',
                                    mass='Negative log common-class probability',
                                    observed='Conditional CE over cumulative supervised review labels including the current batch'),
                    training='Each branch restores MIX trainables, AdamW and RNG. All inputs stay visible. Losses average the exact original supervised positions.',
                    scoring='All original held documents and vocabulary classes. FP32 replay matches archived document sums exactly. Reported metrics use the review_mass FP64 decomposition.',
                    sums_axes=['model', 'arm_policy', 'metric', 'document', 'bucket'])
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
    u.seal(out, dict(kind='v5_review_branch', runs={source['tag']: source['provenance'] for source in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha,
                     settings=settings, verification=verification))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--runs', nargs=4, required=True)
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--draws', type=int, default=nr.DRAWS)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
