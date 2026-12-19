"""Replay V18 review with protected writes and common-loss-matched rate controls."""
import argparse
from itertools import combinations, islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import v15_protect as protect
import v18_exchange as exchange


match, branch = protect.match, protect.branch
native = exchange.exchange
trainer, report, nr, nt, cost = exchange.trainer, exchange.report, exchange.nr, exchange.nt, exchange.cost
ARMS, TREATED, CONTROL = exchange.ARMS, exchange.TREATED, exchange.CONTROL
MIX, END, BATCH, LENGTH, DOCUMENTS = exchange.MIX, exchange.END, exchange.BATCH, exchange.LENGTH, exchange.DOCUMENTS
CALIBRATION = protect.CALIBRATION
RATES = (0., .03125, .0625, .125, .25, .375, .5, .625, .75, .875, 1.)
RATE_POLICIES = {match.rate_policy(rate): rate for rate in RATES}
INTERVENTIONS = {'hold_theta': ('theta',), 'hold_B': ('B',), 'hold_gate': native.GROUPS['gate'],
                 'hold_theta_B': ('theta', 'B')}
DEPLOY = 'deploy_restore_theta'
FIT = 'fit_lr'
SELECTIVE = (*INTERVENTIONS, DEPLOY)
COMMON = nr.BUCKETS.index('common')
CAL = slice(0, CALIBRATION)
TEST = slice(CALIBRATION, DOCUMENTS)


def deployment_weights(mix, final):
    """Use the U14 coalition with only theta taken from mix."""
    groups = exchange.ARM_GROUPS[TREATED]
    mask = (1 << len(groups)) - 1 - (1 << groups.index('theta'))
    return exchange.exchange_weights(exchange.split_weights(mix, groups), exchange.split_weights(final, groups),
                                     groups, mask)


def common_mean(sums, counts):
    n = int(counts[:, COMMON].sum())
    assert n > 0
    return float(sums[:, :, COMMON].mean(axis=0).sum() / n)


def fit_matches(calibration, counts):
    """Use absolute common NLL, including each reference arm's own frozen origin."""
    means = {key: common_mean(values, counts) for key, values in calibration.items()}
    fits = {}
    for policy in SELECTIVE:
        target = means[TREATED, policy]
        for arm in ARMS:
            levels = [means[arm, name] for name in RATE_POLICIES]
            bracket = match.bracket(RATES, levels, target)
            rate = None
            if bracket['matched']:
                left, right, weight = (bracket[key] for key in ('left_rate', 'right_rate', 'right_weight'))
                rate = left + weight * (right - left)
            fits[policy, arm] = dict(target_nll=target, common_n=int(counts[:, COMMON].sum()), **bracket,
                                     interpolated_rate=rate,
                                     **{f'{name}_common_nll': level for name, level in
                                        zip(RATE_POLICIES, levels, strict=True)})
    return fits


def interpolated_panel(panel, arm, bracket):
    left, right = (panel[arm, match.rate_policy(bracket[key])] for key in ('left_rate', 'right_rate'))
    w = bracket['right_weight']
    return (1 - w) * left + w * right


def contrasts(panel, matches):
    def difference(left, right):
        return (*left, *right), panel[left] - panel[right]

    for arm, policy in panel:
        if policy != 'frozen':
            yield difference((arm, policy), (arm, 'frozen'))
    for policy in ('frozen', 'ordinary'):
        yield difference((TREATED, policy), (CONTROL, policy))
    for policy in SELECTIVE:
        left = (TREATED, policy)
        for arm in ARMS:
            yield difference(left, (arm, 'ordinary'))
            if arm == CONTROL:
                yield difference(left, (arm, 'frozen'))
            bracket = matches[policy, arm]
            if bracket['matched']:
                yield (*left, arm, 'interpolated_ordinary'), panel[left] - interpolated_panel(panel, arm, bracket)
            if policy == 'hold_theta' and (arm, FIT) in panel:
                yield difference(left, (arm, FIT))
    for left, right in combinations(SELECTIVE, 2):
        yield difference((TREATED, left), (TREATED, right))
    if all((arm, FIT) in panel for arm in ARMS):
        yield difference((TREATED, FIT), (CONTROL, FIT))


def paired_rows(panel, counts, matches, *, draws=nr.DRAWS):
    pending = iter(contrasts(panel, matches))
    while batch := list(islice(pending, report.CONTRAST_BATCH)):
        labels, values = zip(*batch, strict=True)
        stats = nr.bootstrap(np.stack(values, axis=2), counts, seed=nr.SEED, draws=draws)
        keys = (dict(arm=arm, policy=policy, reference_arm=base, reference_policy=reference, bucket=bucket)
                for arm, policy, base, reference in labels for bucket in nr.BUCKETS)
        yield from (dict(**key, **stat) for key, stat in zip(keys, stats, strict=True))


def exact_corner(loss, sums, expected, archived, counts):
    audit = native.audit_corner(loss, sums, expected, archived, counts)
    np.testing.assert_array_equal(loss, expected)
    np.testing.assert_array_equal(sums, archived)
    return audit


def audit_trace_row(row, expected, arm, policy):
    for key, value in row.items():
        if key not in ('step_seconds', 'step_wall_seconds'):
            actual = '' if value is None else str(value)
            assert actual == expected[key], (arm, policy, row['step'], key, actual, expected[key])


class ArmReplay:
    def __init__(self, u, engine, telemetry, dest, source, arm, base, calibration, stream, held, totals):
        self.u, self.engine, self.telemetry = u, engine, telemetry
        self.dest, self.source, self.arm, self.base = dest, source, arm, base
        self.calibration, self.stream, self.held, self.totals = calibration, stream, held, totals
        self.cfg, self.masks, self.counts = (source[key] for key in ('cfg', 'masks', 'counts'))
        self.label, self.view = arm['label'], arm['view']

        def member(name):
            return branch.member(source, f'{self.label}/{name}')

        trace_path = member('trace.csv')
        _, clocks, writing = report.trace_metrics(trace_path, self.cfg, arm, totals)
        self.trace = nr.csv_rows(trace_path)
        report.budget_row(source['root'], source['manifest'], u, self.cfg, arm, totals, clocks, writing,
                          dict(model=source['tag'], lm=self.cfg['lm']))
        finish = u.read(member('finish.json'))
        self.start, self.mix_sha = branch.archived_stage(u, source, arm, 'mix.pt', MIX, totals, clocks, finish)
        self.final, self.final_sha = branch.archived_stage(u, source, arm, 'final.pt', END, totals, clocks, finish)
        assert self.final['progress'] == finish['progress']
        groups = exchange.ARM_GROUPS[self.label]
        for checkpoint in (self.start, self.final):
            exchange.split_weights(checkpoint['weights'], groups)
            if self.label == TREATED:
                assert checkpoint['weights']['theta'].shape == (4,)
        self.budget = u.read(member('budget.json'))
        archived = report.read_documents(member('document_sums.npz'), self.cfg['eval_steps'], self.counts, self.masks, 1)
        logged = nr.read_summary(member('summary.csv'))
        run_logged = nr.read_summary(branch.member(source, 'summary.csv'))
        assert all(run_logged[key] == row for key, row in logged.items())
        list(report.recount(logged, self.cfg['eval_steps'], self.label, archived, source['native']['top1'][0],
                            self.counts, 1, totals, clocks, dict(model=source['tag'], lm=self.cfg['lm'])))
        self.marks = dict(zip(self.cfg['eval_steps'], archived['top1'], strict=True))
        with np.load(member('top1_positions.npz'), allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw['steps'], (MIX, END))
            positions = raw['top1']
        assert positions.shape == (2, DOCUMENTS, LENGTH) and positions.dtype == np.float32
        self.positions = dict(zip((MIX, END), positions, strict=True))
        np.testing.assert_array_equal(nr.document_sums(positions, self.masks), np.stack([self.marks[MIX], self.marks[END]]))

    def build(self):
        return trainer.build_arm(self.base, self.arm, self.calibration[1], self.cfg['seed'])

    def score(self, model, overrides=None):
        with torch.autocast(device_type=self.held.device.type, enabled=False):
            reader = native.FrozenReader(model, self.view, self.calibration).eval()
            return native.measure(reader, {} if overrides is None else overrides, self.held, self.masks, self.engine)

    def frozen(self):
        model, optimizer = protect.fork(self.build, self.start)
        trainer.assert_checkpoint_equal(self.engine.snapshot(trainer.checkpoint_state(model, optimizer)), self.start)
        cost.verify_budget(model, LENGTH, self.view, self.calibration[2], self.budget)
        loss, sums, timing = self.score(model)
        audit = exact_corner(loss, sums, self.positions[MIX], self.marks[MIX], self.counts)
        return sums, dict(rate=0., step=MIX, updates=0, review_cuda_seconds=0., review_wall_seconds=0.,
                          score_seconds=timing['seconds'], checkpoint_sha256=self.mix_sha, origin='archived_mix', **audit)

    def replay(self, model, optimizer, policy):
        action, keys = ('hold', INTERVENTIONS[policy]) if policy in INTERVENTIONS else (None, ())
        forward = native.FrozenReader(model, self.view, self.calibration)
        device = self.held.device
        rows, checks = [], []
        seconds = self.start['progress']['optimizer_seconds']
        model.train()
        with torch.autocast(device_type=device.type, enabled=False):
            for step, x, y, keep, exposure in self.stream:
                expected = self.trace[step - 1]
                assert step == MIX + 1 + len(rows) == int(expected['step']) and expected['phase'] == 'review'
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                started = perf_counter()
                begin.record()
                update = protect.review_step(model, optimizer, forward, nt.ids(x, device), nt.ids(y, device),
                                             torch.as_tensor(keep, device=device), self.arm['cut'], action, keys)
                end.record()
                end.synchronize()
                elapsed, wall = begin.elapsed_time(end) / 1000, perf_counter() - started
                seconds += elapsed
                clocks = dict.fromkeys(self.arm['lr'], step)
                trainer.group_clocks(optimizer, clocks)
                totals = dict(zip(nr.EXPOSURES, map(int, self.totals[step]), strict=True))
                row = trainer.trace_row(step, MIX, exposure, totals, update, elapsed, wall)
                assert all(int(expected[key]) == row[key] for key in nr.EXPOSURES)
                assert row['admitted'] == exposure['answers'] and not row['gain_skipped']
                if policy == 'ordinary' or step == MIX + 1:
                    audit_trace_row(row, expected, self.label, policy)
                rows.append(dict(**row, review_step=step - MIX,
                                 **{f'{name}_adam_step': clock for name, clock in clocks.items()}))
                if policy == 'ordinary' and MIX < step < END and step in self.marks:
                    _, sums, _ = self.score(model)
                    np.testing.assert_array_equal(sums, self.marks[step])
                    checks.append(step)
                    model.train()
        assert len(rows) == END - MIX
        for key in keys:
            torch.testing.assert_close(model.get_parameter(key).detach().cpu(), self.start['weights'][key], atol=0., rtol=0.)
        return rows, dict(step=END, optimizer_seconds=seconds, group_steps=clocks, **totals), checks

    def run_policy(self, policy, rate):
        model, optimizer = protect.fork(self.build, self.start)
        trainer.assert_checkpoint_equal(self.engine.snapshot(trainer.checkpoint_state(model, optimizer)), self.start)
        rates = {name: lr * rate for name, lr in self.arm['lr'].items()}
        match.scaled_groups(optimizer, rates)
        self.telemetry.load_rng(self.start['rng'])
        rows, progress, checks = self.replay(model, optimizer, policy)
        assert self.engine.fingerprint(model.model) == self.source['fingerprint']
        state = self.engine.snapshot(trainer.checkpoint_state(model, optimizer))
        if rate == 1. and policy not in INTERVENTIONS:
            trainer.assert_checkpoint_equal(state, self.final)
        if rate == 0.:
            torch.testing.assert_close(state['weights'], self.start['weights'], atol=0., rtol=0.)
        if policy == 'ordinary':
            assert checks == [step for step in self.marks if MIX < step < END]
            match.exact_rng(self.telemetry.store_rng('cuda'), self.final['rng'])
        metadata = dict(config=self.cfg, arm=self.arm, references=self.source['refs'], source=self.source['provenance'],
                        mix_sha256=self.mix_sha, archived_final_sha256=self.final_sha,
                        policy=policy, rate=rate, lr=rates, progress=progress)
        folder = self.dest / policy
        restored, digest = match.save_verified(self.u, self.engine, self.telemetry, folder, self.build,
                                                model, optimizer, rates, metadata)
        del model, optimizer
        nr.write_csv(folder / 'trace.csv', rows)
        loss, sums, timing = self.score(restored)
        record = dict(rate=rate, step=END, updates=len(rows), checkpoint_sha256=digest,
                      origin='review_replay', fingerprint=self.engine.fingerprint(restored),
                      review_cuda_seconds=sum(row['step_seconds'] for row in rows),
                      review_wall_seconds=sum(row['step_wall_seconds'] for row in rows), score_seconds=timing['seconds'])
        if policy == 'ordinary' or (policy == FIT and rate in (0., 1.)):
            step = MIX if rate == 0. else END
            record.update(exact_corner(loss, sums, self.positions[step], self.marks[step], self.counts),
                          archived_state_exact=rate == 1., archived_eval_steps=[*checks, step])
        return sums, record

    def deploy(self):
        final, optimizer = protect.fork(self.build, self.final)
        trainer.assert_checkpoint_equal(self.engine.snapshot(trainer.checkpoint_state(final, optimizer)), self.final)
        params = {key: value.detach() for key, value in nt.trainables(final).items()}
        mix = dict(params, theta=self.start['weights']['theta'].to(params['theta']))
        # This uses archived ordinary final weights after ordinary replay has passed parity.
        _, sums, timing = self.score(final, deployment_weights(mix, params))
        return sums, dict(rate=1., step=END, updates=0, review_cuda_seconds=0., review_wall_seconds=0.,
                          score_seconds=timing['seconds'], checkpoint_sha256=self.final_sha,
                          origin='archived_ordinary_with_mix_theta', u14_coalition='swap_011111')


def write_results(out, runs, panel, audit, matches):
    counts, masks = runs[0]['counts'], runs[0]['masks']
    pairs = list(panel)
    tags = [source['tag'] for source in runs]
    lms = [source['cfg']['lm'] for source in runs]
    splits = {'calibration': CAL, 'test': TEST}
    model_rows, pooled_rows = [], []
    for key in pairs:
        arm, policy = key
        timing = [audit[tag][arm][policy] for tag in tags]
        for field in ('rate', 'step', 'updates', 'origin'):
            assert all(row[field] == timing[0][field] for row in timing)
        shared = {field: timing[0][field] for field in ('rate', 'step', 'updates', 'origin')}
        for split, part in splits.items():
            own = panel[key][:, part]
            frozen = panel[arm, 'frozen'][:, part]
            n = counts[part].sum(axis=0)
            levels, deltas = own.sum(axis=1), (own - frozen).sum(axis=1)
            timing_fields = ('review_cuda_seconds', 'review_wall_seconds', 'score_seconds')
            for model in range(len(tags) + 1):
                pooled = model == len(tags)
                total = levels.mean(axis=0) if pooled else levels[model]
                delta = deltas.mean(axis=0) if pooled else deltas[model]
                runtime = {field: float(np.mean([row[field] for row in timing])) if pooled else timing[model][field]
                           for field in timing_fields}
                rows = pooled_rows if pooled else model_rows
                for b, bucket in enumerate(nr.BUCKETS):
                    rows.append(dict(model='pooled' if pooled else tags[model], lm='pooled' if pooled else lms[model],
                                     n_models=len(tags) if pooled else 1, arm=arm, policy=policy, split=split,
                                     bucket=bucket, **shared, **runtime, n=int(n[b]), nll_sum=float(total[b]),
                                     nll=float(total[b] / n[b]) if n[b] else None,
                                     delta_vs_frozen=float(delta[b] / n[b]) if n[b] else None))
    bracket_rows = []
    for (policy, arm), bracket in matches.items():
        actual = policy == 'hold_theta' and bracket['matched']
        held_target = common_mean(panel[TREATED, policy][:, TEST], counts[TEST])
        held_interpolation = (common_mean(interpolated_panel(panel, arm, bracket)[:, TEST], counts[TEST])
                              if bracket['matched'] else None)
        cal_actual = common_mean(panel[arm, FIT][:, CAL], counts[CAL]) if actual else None
        held_actual = common_mean(panel[arm, FIT][:, TEST], counts[TEST]) if actual else None
        bracket_rows.append(dict(policy=policy, reference_arm=arm, **bracket,
                                 fit_lr=bracket['interpolated_rate'] if actual else None,
                                 calibration_fit_nll=cal_actual,
                                 calibration_fit_residual=cal_actual - bracket['target_nll'] if actual else None,
                                 held_target_nll=held_target, held_interpolated_nll=held_interpolation,
                                 held_interpolated_residual=held_interpolation - held_target if bracket['matched'] else None,
                                 held_fit_nll=held_actual, held_fit_residual=held_actual - held_target if actual else None))
    test = {key: value[:, TEST] for key, value in panel.items()}
    for name, rows in (('model_summary', model_rows), ('pooled', pooled_rows), ('matches', bracket_rows),
                       ('paired', list(paired_rows(test, counts[TEST], matches)))):
        nr.write_csv(out / f'{name}.csv', rows)
    np.savez_compressed(out / 'document_sums.npz', sums=np.stack([panel[key] for key in pairs], axis=1),
                        counts=counts, model=tags, lm=lms, arm=[arm for arm, _ in pairs],
                        policy=[policy for _, policy in pairs], buckets=nr.BUCKETS,
                        step=[audit[tags[0]][arm][policy]['step'] for arm, policy in pairs],
                        split=np.repeat(('calibration', 'test'), (CALIBRATION, DOCUMENTS - CALIBRATION)),
                        line=masks['line'], index=masks['index'])
    np.savez_compressed(out / 'test_masks.npz', **masks)


def run(name, tags):
    import engine
    import probe_capture
    import sae_collect
    import telemetry
    import universal as u

    assert name.isidentifier() and len(tags) == len(set(tags)) == 4
    assert all(tag.isidentifier() and tag not in (name, 'pooled') for tag in tags)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    corpus = sae_collect.EXTRA_CORPUS
    assert {sae_collect.corpus_path(u.read(u.ROOT / 'analysis' / tag / 'config.json')) for tag in tags} == {corpus}
    flags = [arg for asset in (corpus, *nt.ASSETS[1:]) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = native.copy_sources(u, out)
    script = Path(__file__).resolve()
    for filename in (script, script.with_name('test_v18_protect.py'), exchange.__file__, protect.__file__,
                     match.__file__, branch.__file__, branch.mass.__file__, match.nat_review.__file__):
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
    cfg, masks, counts = (reference[key] for key in ('cfg', 'masks', 'counts'))
    assert sae_collect.corpus_path(cfg) == corpus
    assert (cfg['mix'], cfg['review'], cfg['batch'], cfg['test_rows']) == (MIX, END - MIX, BATCH, DOCUMENTS)
    assert nt.data.SPAN == LENGTH and masks['all'].shape == (DOCUMENTS, LENGTH)
    trainer.validate_config(cfg)
    selected = {arm['label']: arm for arm in cfg['arms']}
    for label in ARMS:
        arm = selected[label]
        assert arm.keys() == (trainer.V18_FIELDS if label == TREATED else trainer.V15_FIELDS)
        assert (arm['compatibility'], arm['query_power']) == ('relative', 2)
    assert selected[TREATED]['pair_route'] == 'past'
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    root = u.ROOT / corpus
    train, index, groups = (np.load(root / f'{field}.npy', mmap_mode='r', allow_pickle=False)
                            for field in ('train', 'train_index', 'groups'))
    lo, hi = reference['stream']['train']['span']
    assert [lo, hi] == [cfg['train_start'], cfg['train_start'] + BATCH * END]
    stream = [row for row in nt.data.updates(train[lo:hi], groups, cfg) if row[0] > MIX]
    assert [step for step, *_ in stream] == list(range(MIX + 1, END + 1))
    np.testing.assert_array_equal(match.nat_review.steps_and_counts(stream), np.diff(totals, axis=0)[MIX:])
    lo, hi = reference['stream']['test']['span']
    assert [lo, hi] == [cfg['test_start'], cfg['test_start'] + DOCUMENTS]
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
    views = {selected[label]['view'] for label in ARMS}
    pieces = {piece for view in views for piece in view.split('+')}

    def load(source, sae_dir):
        base = probe_capture.load_model(source['model']).eval().requires_grad_(False)
        assert engine.fingerprint(base) == source['fingerprint'] and groups.shape == (base.vocab,)
        path = branch.member(source, 'features.npz')
        assert u.sha(path) == source['refs']['features_sha256']
        basis, statistics = cost.load_calibration(path, views, device)
        encoders = (nt.load_encoders(sae_dir, source['model'], source['cfg'], device, u)
                    if pieces & trainer.DICTIONARY_VIEWS else {})
        return base, (basis, statistics, encoders)

    def study(source, label, base, calibration):
        dest = out / 'models' / source['tag'] / label
        return ArmReplay(u, engine, telemetry, dest, source, selected[label], base, calibration, stream, held, totals)

    values, audit, sae_dirs = {}, {}, {}
    with (out / 'progress.jsonl').open('x', buffering=1) as log:
        def record(source, arm, policy, result):
            tag = source['tag']
            sums, verification = result
            values.setdefault((arm, policy), []).append(sums)
            audit[tag][arm][policy] = verification
            message = json.dumps(dict(model=tag, arm=arm, policy=policy, **verification), allow_nan=False)
            log.write(message + '\n')
            print(message, flush=True)

        for source in runs:
            tag = source['tag']
            dest = out / 'assets' / tag
            dest.mkdir(parents=True)
            dclm, sae_dir, spec, inputs = sae_collect.assets(u, source['cfg'], dest)
            assert dclm == root and spec == source['model'] and inputs == source['refs']['inputs']
            sae_dirs[tag] = sae_dir
            base, calibration = load(source, sae_dir)
            audit[tag] = {label: {} for label in ARMS}
            for label in ARMS:
                current = study(source, label, base, calibration)
                record(source, label, 'frozen', current.frozen())
                record(source, label, 'ordinary', current.run_policy('ordinary', 1.))
                if label == TREATED:
                    record(source, label, DEPLOY, current.deploy())
                    for policy in INTERVENTIONS:
                        record(source, label, policy, current.run_policy(policy, 1.))
                for policy, rate in list(RATE_POLICIES.items())[1:-1]:
                    record(source, label, policy, current.run_policy(policy, rate))
                del current
            assert engine.fingerprint(base) == source['fingerprint']
            del base, calibration

        matches = fit_matches({key: np.stack([block[CAL] for block in blocks]) for key, blocks in values.items()}, counts[CAL])
        fitted = {label: matches['hold_theta', label]['interpolated_rate'] for label in ARMS
                  if matches['hold_theta', label]['matched']}
        u.save(out / 'rate_selection.json', {label: matches['hold_theta', label] for label in ARMS})
        if fitted:
            for source in runs:
                base, calibration = load(source, sae_dirs[source['tag']])
                for label, rate in fitted.items():
                    current = study(source, label, base, calibration)
                    record(source, label, FIT, current.run_policy(FIT, rate))
                    del current
                assert engine.fingerprint(base) == source['fingerprint']
                del base, calibration

    order = [(label, policy) for label in ARMS for policy in RATE_POLICIES]
    order.extend((TREATED, policy) for policy in SELECTIVE)
    order.extend((label, FIT) for label in fitted)
    panel = {key: np.stack(values[key]) for key in order}
    write_results(out, runs, panel, audit, matches)
    u.save(out / 'verification.json', audit)
    settings = dict(command=[sys.executable, *sys.argv], corpus=corpus, stream=reference['stream'], arms=ARMS,
                    mix_step=MIX, final_step=END, batch=BATCH, rate_policies=RATE_POLICIES, holds=INTERVENTIONS,
                    calibration_rows=[0, CALIBRATION], test_rows=[CALIBRATION, DOCUMENTS], fitted_rates=fitted,
                    replay='Restore each arm’s original mix weights, AdamW and RNG. All replay updates use the original common-only objective and stream. Holds restore parameter bytes after Adam while moments and clocks advance. The frozen grid point scores mix with zero updates.',
                    deployment='The theta restoration scores archived ordinary final with mix theta, equivalent to the U14 rollback coalition. It uses zero additional updates.',
                    matching='Use the first adjacent bracket in rate order at pooled absolute calibration common NLL. Interpolation of losses is a score reference. The actual fit_lr replays once at the interpolated scalar for hold_theta on each bracketed arm, even at a grid endpoint. Report fit minus target residuals. No extrapolation or held retuning.',
                    scoring='Original FP32 Top1 token NLL with FP64 document sums. Compare policy minus reference. Each arm’s drift uses its own frozen checkpoint.',
                    bootstrap=dict(seed=nr.SEED, draws=nr.DRAWS, batch=nr.DRAW_BATCH,
                                   interval='95% percentile, paired test documents shared across four fixed models and contrasts'),
                    sums_axes=['model', 'arm_policy', 'document', 'bucket'], torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    dtype='float32', tf32=False, deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    for source in runs:
        provenance = source['provenance']
        path = Path(provenance['path'])
        assert u.sha(path) == provenance['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(path) == provenance['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in hashes.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    for tag, arms in audit.items():
        for label, policies in arms.items():
            for policy, item in policies.items():
                if item['origin'] == 'review_replay':
                    assert u.sha(out / 'models' / tag / label / policy / 'final.pt') == item['checkpoint_sha256']
    u.seal(out, dict(kind='v5_v18_protect', runs={source['tag']: source['provenance'] for source in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha, settings=settings, verification=audit))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    args = parser.parse_args(argv)
    return run(args.name, args.runs)


if __name__ == '__main__':
    main()
