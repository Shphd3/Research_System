"""Run the E113 training engine with the sealed E115 whole-cue cross."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import e113_train as base
import e115_prepare as prepare


pulse, u = base.pulse, base.u
VARIANTS = ('A', 'B', 'B_cross')
METRICS = ('nll', 'class_nll', 'within_nll')
KINDS = {False: 'v5_e115_train', True: 'v5_e115_train_pilot'}
_original_snapshot = base.snapshot_code


def evaluation_inputs(panel):
    """Validate the whole-cue replacement and preserve the original B site order."""
    a, b = panel['prefixes'].transpose(1, 0, 2, 3)
    cross = panel['b_cross']
    n, _, width = b.shape
    widths, pieces = panel['cue_bpe_width'], panel['cue_bpe']
    assert widths.shape == (n, 2) and (widths[:, 0] == widths[:, 1]).all()
    assert ((1 <= widths) & (widths <= min(width, prepare.pairs.MAX_CUE_BPE))).all()
    np.testing.assert_array_equal(panel['target_pos'], panel['prefix_start'] + width)
    np.testing.assert_array_equal(panel['cue_pos'], panel['prefix_start'] + panel['cue_offset'])
    np.testing.assert_array_equal(panel['cue_offset'], np.broadcast_to((width - widths)[:, None, :], (n, 2, 2)))
    np.testing.assert_array_equal(panel['b_cross_offset'], panel['cue_offset'][:, 1])
    expected = b.copy()
    for i, size in enumerate(widths[:, 0]):
        np.testing.assert_array_equal(a[i, :, -size:], pieces[i, :, :size])
        np.testing.assert_array_equal(b[i, :, -size:], pieces[i, :, :size])
        expected[i, :, -size:] = pieces[i, ::-1, :size]
    np.testing.assert_array_equal(cross, expected)
    assert (cross != b).any(axis=-1).all()
    y = panel['y']
    assert y.shape == (n,) and np.unique(y).size == n
    assert not (panel['prefixes'] == y[:, None, None, None]).any()
    assert not (cross == y[:, None, None]).any()
    orientation = panel['arm_context']
    assert orientation.shape == (n, 2)
    np.testing.assert_array_equal(np.sort(orientation, axis=1), np.broadcast_to([0, 1], (n, 2)))
    source = panel['source_row']
    assert source.shape == (n, 2, 2) and np.unique(source).size == source.size
    a_rows, b_rows = source.transpose(1, 0, 2)
    return np.stack((a, b, cross)), np.ones((3, n, 2), dtype=bool), np.stack((a_rows, b_rows, b_rows))


def open_prepared(root):
    panel, evidence, summary = prepare.open_prepared(root)
    evaluation_inputs(panel)
    return panel, evidence, summary


@contextmanager
def scoring():
    with patch.object(pulse, '_evaluation_inputs', evaluation_inputs), patch.object(pulse, 'VARIANTS', VARIANTS):
        yield


def measure(model, panel, groups):
    np.testing.assert_array_equal(np.asarray(groups)[panel['y']], panel['y_group'])
    with scoring():
        return pulse.measure(model, panel, groups)


def cross_contrasts(x, y, skip, *, metric='nll'):
    """Keep B's original orientation in both terms, even when the cue is swapped."""
    np.testing.assert_array_equal(skip['variant_names'], VARIANTS)
    result = pulse.contrasts(x, y, skip, metric=metric)
    assert result['valid'].all()
    _, original, crossed = result['D']
    return dict(D_B=original, D_B_cross=crossed,
                long_context=(original + crossed) / 2, last_word=(original - crossed) / 2)


def write_contrasts(out, settings):
    read = base.review.review.train.read_npz
    steps, tokens, estimates, series = [], [], [], []
    for local in settings['score_steps']:
        step, seen = base.start.coordinate(settings['origin_step'], local)
        x, y, skip = (read(out / arm / f'score_{local}.npz') for arm in ('X', 'Y', 'skip'))
        for scores in (x, y, skip):
            assert (scores['local'], scores['step'], scores['tokens']) == (local, step, seen)
        metrics = [cross_contrasts(x, y, skip, metric=metric) for metric in METRICS]
        series.append(metrics)
        steps.append(step)
        tokens.append(seen)
        estimates.append(dict(local=local, step=step, tokens=seen, metrics={
            metric: {name: float(value.mean()) for name, value in values.items()}
            for metric, values in zip(METRICS, metrics, strict=True)}))
    keys = series[0][0]
    filename = 'contrasts.npz'
    np.savez_compressed(out / filename, local=settings['score_steps'], step=steps, tokens=tokens, metric_names=METRICS,
                        **{key: np.stack([[metric[key] for metric in point] for point in series]) for key in keys})
    u.save(out / 'summary.json', dict(
        contrasts=dict(file=filename, sha256=u.sha(out / filename), axes=['checkpoint', 'metric', 'group', 'context']),
        orientation='For both B and B_cross, matched means the arm trained on the original B context. The target y and source row stay fixed.',
        contrast='H = skip NLL - matched NLL. W = skip NLL - other NLL. D = H - W.',
        decomposition=dict(long_context='(D_B + D_B_cross) / 2', last_word='(D_B - D_B_cross) / 2'),
        interpretation='The components describe responses that stay fixed or change sign under cue exchange. They do not assume additive word and context effects.',
        denominator=dict(groups=len(x['y']), contexts_per_group=2, sites=2 * len(x['y'])), estimates=estimates))


def snapshot_code(out):
    code = _original_snapshot(out)
    script = Path(__file__).resolve()
    modules = (script, Path(prepare.__file__).resolve(), Path(prepare.pairs.__file__).resolve())
    start = Path(base.start.__file__).resolve()
    paths = [path for module in modules for path in (module, module.with_name(f'test_{module.name}'))]
    paths.extend(start.with_name(name) for name in ('test_e110_start.py', 'test_e110_pulse.py', 'test_e102_facts.py'))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, pairs_tag, at, pilot):
    seal = u.seal

    def seal_e115(out, metadata):
        expected = 'v5_e113_train_pilot' if pilot else 'v5_e113_train'
        assert metadata['kind'] == expected and tuple(metadata['settings']['variants']) == VARIANTS
        write_contrasts(out, metadata['settings'])
        seal(out, dict(metadata, kind=KINDS[pilot], summary='summary.json'))

    with scoring(), patch.object(base.prepare, 'open_prepared', open_prepared), \
            patch.object(base, 'snapshot_code', snapshot_code), patch.object(u, 'seal', seal_e115):
        return base.run(tag, pairs_tag, at, pilot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--pairs', required=True)
    parser.add_argument('--at', type=int, required=True, choices=base.AT)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.pairs, args.at, args.pilot)


if __name__ == '__main__':
    main()
