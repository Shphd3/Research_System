"""Apply independent lm_head policies at the factual pulse and during review."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import e115_train as e115
import e120_prepare as e120
import e125_route
import e129_continue as optimizer
import e131_pool as pool


base, u = e115.base, e115.u
AT = 2048
ARMS = ('X', 'Y', 'skip')
PAIRS = ('e120', 'e115')
MODES = ('native', 'coupled', 'beta', 'scale', 'dose', 'orient', 'floor')


def options(pairs, pulse, after, pulse_gain, gain, delay):
    assert pairs in PAIRS and 0 <= delay <= 2048
    for mode, value in ((pulse, pulse_gain), (after, gain)):
        assert mode in MODES and math.isfinite(value)
        if mode == 'native':
            assert value == 1.
        elif mode == 'beta':
            assert pool.BETA <= value < 1.
        else:
            assert value > 0.
    if 'beta' in (pulse, after):
        assert pulse == after == 'beta' and pulse_gain == gain and delay == 0
    return dict(target_parameter='lm_head.weight', delay=delay,
                pulse=dict(mode=pulse, gain=pulse_gain, threshold_step=AT),
                after=dict(mode=after, gain=gain, threshold_step=AT + 1 + delay),
                native_betas=list(optimizer.BETAS), eps=optimizer.EPS)


def fixed_last_indices(panel):
    fixed = panel['fixed_last']
    assert fixed.dtype == np.bool_ and fixed.shape == (e120.TOTAL_LIMIT,)
    selected = np.flatnonzero(fixed)
    np.testing.assert_array_equal(selected, np.arange(e120.MAIN_LIMIT))
    b = panel['prefixes'][fixed, 1]
    cross = panel['b_cross'][fixed]
    assert (panel['cue_bpe_width'][fixed] == 2).all()
    assert (b[:, 0, -1] == b[:, 1, -1]).all()
    assert (b[:, 0, -2] != b[:, 1, -2]).all()
    np.testing.assert_array_equal(cross[..., -2], b[:, ::-1, -2])
    np.testing.assert_array_equal(cross[..., -1], b[..., -1])
    np.testing.assert_array_equal(cross[..., :-2], b[..., :-2])
    return selected.tolist()


def pulse_update(native, mode, gain):
    if mode == 'native' or (mode == 'beta' and gain == pool.BETA):
        return native

    def apply(model, opt, pulse, *, lr=base.start.LR):
        weight = model.lm_head.weight
        rate = optimizer.head_group(model, opt)['lr']
        state = opt.state[weight]
        if mode == 'beta':
            previous = state['exp_avg_sq'].clone()
        receipt = native(model, opt, pulse, lr=lr)
        if mode == 'beta':
            pool.apply_beta(weight, state, previous, rate, gain, AT)
        else:
            optimizer.correct_head(weight, state, rate, mode, gain, delay=0)
        return receipt

    return apply


def review_update(native, mode, gain, delay):
    if mode == 'beta':
        return pool.corrected_iteration(native, site='head', rule='beta', mix=gain, delay=delay + 1, layers='all')
    return optimizer.corrected_iteration(native, mode, gain, delay + 1)


def snapshot_code(out):
    code = e115.snapshot_code(out)
    script = Path(__file__).resolve()
    modules = [Path(module.__file__).resolve() for module in (e120, optimizer, pool)] + [script]
    paths = [path for module in modules for path in (module, module.with_name(f'test_{module.name}'))]
    paths.extend(Path(module.__file__).resolve() for module in (optimizer.increment, e125_route))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def add_fixed_last_summary(out, indices):
    summary = u.read(out / 'summary.json')
    with np.load(out / 'contrasts.npz', allow_pickle=False) as raw:
        original = raw['D_B'][:, :, indices, :]
        crossed = raw['D_B_cross'][:, :, indices, :]
        values = dict(D_B=original, D_B_cross=crossed,
                      swap_even=(original + crossed) / 2, swap_odd=(original - crossed) / 2)
        means = {key: value.mean(axis=(2, 3)) for key, value in values.items()}
        metrics = raw['metric_names'].tolist()
    summary['fixed_last'] = dict(
        group_indices=indices, groups=len(indices), contexts_per_group=2, sites=2 * len(indices),
        intervention='Swap only the penultimate token. The final token, answer and original B orientation stay fixed.',
        estimates=[dict(local=row['local'], step=row['step'], tokens=row['tokens'], metrics={
            metric: {key: float(value[i, j]) for key, value in means.items()} for j, metric in enumerate(metrics)
        }) for i, row in enumerate(summary['estimates'])])
    u.save(out / 'summary.json', summary)


@contextmanager
def patched_engine(pairs, policy, pilot):
    native_apply = base.pulse.native.apply_pulse
    native_continue = base.continue_arm
    common = base.review.common
    native_iteration_for, native_seal = common.iteration_for, u.seal
    suffix = '_pilot' if pilot else ''
    fixed = None

    def open_panel(root):
        nonlocal fixed
        if pairs == 'e115':
            return e115.open_prepared(root)
        panel, evidence, summary = e120.open_prepared(root)
        fixed = fixed_last_indices(panel)
        return panel, evidence, summary

    def continue_arm(out, context, model, opt, bundle, active, tail, plan, arm, pulse_record):
        after = policy['after']
        mixed = review_update(native_iteration_for('mixed'), after['mode'], after['gain'], policy['delay'])

        def iteration_for(mode):
            return mixed if mode == 'mixed' else native_iteration_for(mode)

        with patch.object(common, 'iteration_for', iteration_for):
            return native_continue(out, context, model, opt, bundle, active, tail, plan, arm, pulse_record)

    def seal(out, metadata):
        settings = metadata['settings']
        assert metadata['kind'] == 'v5_e113_train' + suffix
        assert (tuple(settings['arms']), tuple(settings['variants']), settings['origin_step'], settings['pairs']) == (
            ARMS, e115.VARIANTS, AT, pairs)
        settings = dict(settings, intervention=policy)
        if pairs == 'e120':
            assert fixed is not None
            settings['fixed_last_group_indices'] = fixed
        e115.write_contrasts(out, settings)
        if pairs == 'e120':
            add_fixed_last_summary(out, fixed)
        u.save(out / 'settings.json', settings)
        for arm in ARMS:
            u.save(out / arm / 'settings.json', dict(settings, arm=arm, sources='../sources.json', code='../code.json'))
        native_seal(out, dict(metadata, kind='v5_e132_intervene' + suffix, settings=settings, summary='summary.json'))

    pulse = policy['pulse']
    with e115.scoring(), patch.object(base, 'ARMS', ARMS), \
            patch.object(base.prepare, 'open_prepared', open_panel), patch.object(base, 'snapshot_code', snapshot_code), \
            patch.object(base.pulse.native, 'apply_pulse', pulse_update(native_apply, pulse['mode'], pulse['gain'])), \
            patch.object(base, 'continue_arm', continue_arm), patch.object(u, 'seal', seal):
        yield


def run(tag, *, pairs='e120', pulse='native', after='native', pulse_gain=1., gain=1., delay=0, pilot=False):
    policy = options(pairs, pulse, after, pulse_gain, gain, delay)
    with patched_engine(pairs, policy, pilot):
        return base.run(tag, pairs, AT, pilot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--pairs', choices=PAIRS, default='e120')
    parser.add_argument('--pulse', choices=MODES, default='native')
    parser.add_argument('--after', choices=MODES, default='native')
    parser.add_argument('--pulse-gain', type=float, default=1.)
    parser.add_argument('--gain', type=float, default=1.)
    parser.add_argument('--delay', type=int, default=0)
    parser.add_argument('--pilot', action='store_true')
    args = vars(parser.parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
