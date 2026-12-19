"""Recount a rectangular panel of sealed E1 continuations across model starts."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import shutil
from textwrap import wrap
from xml.sax.saxutils import escape

import numpy as np

import e19_joint as joint


report = joint.report
PANELS = (('tail_first', 'Tail first', .05), ('common', 'Common', joint.JOINT_FIXED['common']),
          ('tail_seen', 'Tail repeated', joint.JOINT_FIXED['tail_seen']), ('all', 'All', joint.JOINT_FIXED['all']))
COLORS = ('#4C6076', '#3657B5', '#00796F')
DASHES = ('none', '9 5', '3 4')


def column_config(arm):
    return {key: value for key, value in arm['cfg'].items() if key not in ('lm', 'seed')}


def validate_groups(groups):
    assert len(groups) >= 2, 'at least two model starts are required'
    first = groups[0]
    assert len(first) >= 2
    roots = [group[0] for group in groups]
    assert len({arm['cfg']['lm'] for arm in roots}) == len(groups), 'duplicate model start'
    assert len({arm['refs']['base_fingerprint'] for arm in roots}) == len(groups), 'duplicate start fingerprint'
    def shared_inputs(arm):
        parent = report.trainer.parent_asset(arm['cfg'])
        return {key: value for key, value in arm['refs']['inputs'].items() if key != parent}

    shared = shared_inputs(roots[0])
    for group in groups:
        base = group[0]
        assert base['stream'] == first[0]['stream'], 'different training or evaluation stream'
        assert shared_inputs(base) == shared, 'different corpus bindings'
        for expected, arm in zip(first, group, strict=True):
            assert column_config(arm) == column_config(expected), (arm['tag'], 'column config')
            joint.same_design(base, arm)


def mean_curve(learning, n_documents):
    groups, starts = defaultdict(list), {}
    for row in learning:
        key = row['arm'], row['bucket']
        groups[(*key, row['step'])].append(row)
        if row['step'] == 0:
            starts[(*key, row['lm'])] = row['nll']
    for (arm, bucket, step), rows in groups.items():
        n, answers = rows[0]['n'], rows[0]['answers']
        baseline = [starts[(arm, bucket, row['lm'])] for row in rows]
        values = [row['nll'] for row in rows]
        yield dict(arm=arm, step=step, bucket=bucket, n_models=len(rows), n_documents=n_documents,
                   n=n, answers=answers, nll=float(np.mean(values)) if n else None,
                   reduction_nats=float(np.mean(np.subtract(baseline, values))) if n else None,
                   nll_min=min(values) if n else None, nll_max=max(values) if n else None,
                   start_nll_min=min(baseline) if n else None, start_nll_max=max(baseline) if n else None)


def paired_rows(effects, counts):
    for reference, run in combinations(range(len(effects)), 2):
        for row in joint.paired_statistics(effects[run], effects[reference], counts):
            yield dict(run_arm=run + 1, reference_arm=reference + 1, **row)


def summarize(groups, measure):
    validate_groups(groups)
    cfg = groups[0][0]['cfg']
    mix_index = cfg['eval_steps'].index(cfg['mix'])
    assert mix_index >= 3, 'last_three_mix requires three positive mixed checkpoints'
    columns = [report.nr.BUCKETS.index(bucket) for bucket in joint.BUCKETS]
    support = None
    learning, limits, per_model = [], [], []
    pooled = [None] * len(groups[0])
    for group in groups:
        base = group[0]
        for column, arm in enumerate(group):
            measured, sums, rows, costs = measure(arm)
            if support is None:
                support = measured
                counts = support['counts'][:, columns]
                answers = {step: cost['answers'] for step, cost in costs.items()}
            else:
                for key, expected in support.items():
                    assert measured[key].dtype == expected.dtype, (arm['tag'], key)
                    np.testing.assert_array_equal(measured[key], expected, err_msg=f"{arm['tag']} {key}")
                assert {step: cost['answers'] for step, cost in costs.items()} == answers, arm['tag']
            if column == 0:
                initial = sums[0].copy()
                reference_hits = None
            else:
                np.testing.assert_array_equal(sums[0], initial, err_msg=f"{arm['tag']} step zero")
            rows_limit, hits = joint.milestones(arm, rows, costs, joint.DEFAULT_MARGINS, base['tag'], reference_hits)
            if column == 0:
                reference_hits = hits
            identity = dict(arm=column + 1, lm=arm['cfg']['lm'])
            learning.extend(dict(**identity, **row) for row in rows)
            limits.extend(dict(**identity, **row) for row in rows_limit)
            effects = joint.document_effects(sums[..., columns], mix_index)
            totals, denominators = effects.sum(axis=0), counts.sum(axis=0)
            for i, effect in enumerate(joint.EFFECTS):
                for j, bucket in enumerate(joint.BUCKETS):
                    n = int(denominators[j])
                    per_model.append(dict(**identity, run=arm['tag'], effect=effect, bucket=bucket,
                                          n=n, n_documents=len(counts), nll=float(totals[i, j] / n) if n else None))
            if pooled[column] is None:
                pooled[column] = effects
            else:
                pooled[column] += effects
    pooled = [values / len(groups) for values in pooled]
    return dict(learning=learning, milestones=limits, paired=list(paired_rows(pooled, counts)),
                per_model=per_model, mean_curve=list(mean_curve(learning, len(counts))))


def render_svg(rows, mix, arms, labels):
    """Render the supplied mean-curve checkpoints as editable SVG text and paths."""
    assert len(arms) == len(set(arms)) == len(labels) == 3
    selected = {(row['arm'], row['bucket'], row['step']): row for row in rows
                if row['step'] <= mix and row['arm'] in arms}
    steps = sorted({step for _, _, step in selected})
    assert steps[0] == 0 and steps[-1] == mix
    answers = [selected[arms[0], 'all', step]['answers'] for step in steps]
    assert answers[0] == 0 and answers[-1] > 0
    legend = [wrap(label, width=23) for label in labels]
    assert all(legend)
    top = 110 + 20 * max(map(len, legend))
    height = top + 640
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" role="img">',
           '<title>Mean loss reduction across model starts</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="16" fill="#14283F">']

    def text(x, y, value, *, anchor='start', size=16):
        svg.append(f'<text x="{x:.3f}" y="{y:.3f}" text-anchor="{anchor}" '
                   f'font-size="{size}">{escape(str(value))}</text>')

    def line(x1, y1, x2, y2, color, dash='none'):
        svg.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" '
                   f'stroke="{color}" stroke-dasharray="{dash}"/>')

    def marker(x, y, color, style):
        if style == 0:
            svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="4" fill="{color}"/>')
        elif style == 1:
            svg.append(f'<rect x="{x - 4:.3f}" y="{y - 4:.3f}" width="8" height="8" fill="{color}"/>')
        else:
            svg.append(f'<path d="M{x:.3f},{y - 5:.3f} l5,5 -5,5 -5,-5 Z" fill="{color}"/>')

    text(48, 37, 'Mean loss reduction across model starts', size=27)
    text(48, 64, 'Reduction from step zero (nats per target). Higher is better.')
    for i, (lines, color, dash) in enumerate(zip(legend, COLORS, DASHES, strict=True)):
        x = 48 + i * 334
        line(x, 88, x + 40, 88, color, dash)
        marker(x + 20, 88, color, i)
        for j, label in enumerate(lines):
            text(x + 50, 94 + j * 20, label)
    for i, (bucket, title, threshold) in enumerate(PANELS):
        left, upper = 95 + (i % 2) * 523, top + (i // 2) * 290
        width, plot_height = 417, 185
        bottom = upper + plot_height
        series = [[selected[arm, bucket, step]['reduction_nats'] for step in steps] for arm in arms]
        values = [0., threshold, *(value for points in series for value in points)]
        low, high = min(values), max(values)
        pad = .08 * (high - low)
        low, high = low - pad, high + pad

        def y(value):
            return bottom - plot_height * (value - low) / (high - low)

        text(left, upper - 17, title, size=20)
        for tick in np.linspace(low, high, 5):
            level = y(tick)
            line(left, level, left + width, level, '#E1E8F0')
            text(left - 10, level + 5, f'{tick:.3f}', anchor='end')
        line(left, y(threshold), left + width, y(threshold), '#4C6076', '5 5')
        for fraction in (0., .25, .5, .75, 1.):
            x = left + fraction * width
            text(x, bottom + 24, f'{fraction * answers[-1] / 1e6:.3f}'.rstrip('0').rstrip('.'), anchor='middle')
        xs = [left + width * count / answers[-1] for count in answers]
        for style, (points, color, dash) in enumerate(zip(series, COLORS, DASHES, strict=True)):
            coords = list(zip(xs, map(y, points), strict=True))
            path = ' '.join(f'{x:.3f},{v:.3f}' for x, v in coords)
            svg.append(f'<polyline data-arm="{arms[style]}" data-bucket="{bucket}" points="{path}" '
                       f'fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
            for x, value in [*coords[:-1:max(1, (len(coords) - 1) // 5)], coords[-1]]:
                marker(x, value, color, style)
        text(left + width / 2, bottom + 52, 'Supervised training targets (millions)', anchor='middle')
    text(48, height - 31, 'Dashed horizontal lines show the reduction thresholds used for individual runs.')
    return '\n'.join([*svg, '</g>', '</svg>', ''])


def run(out_tag, tags, *, figure=None, plot_arms=None, labels=None):
    import universal as u

    names = [name for group in tags for name in group]
    assert out_tag.isidentifier() and all(name.isidentifier() for name in names)
    assert out_tag not in names and len(set(names)) == len(names)
    groups = [[report.open_arm(u, name) for name in group] for group in tags]
    inputs = {}
    training_counts = None

    def measure(arm):
        nonlocal training_counts
        root = arm['root']
        manifest_path = root / 'manifest.json'
        manifest = u.read(manifest_path)
        measurement = joint.read_measurements(arm)
        counts = [(int(row['step']), *(int(row[key]) for key in report.nr.EXPOSURES))
                  for row in report.nr.csv_rows(root / 'curves.csv') if row['bucket'] == 'all']
        if training_counts is None:
            training_counts = counts
        else:
            assert counts == training_counts, (arm['tag'], 'training counts')
        files = {name: manifest['files'][name] for name in ('curves.csv', 'document_sums.npz')}
        u.check_files(root, files)
        assert u.sha(manifest_path) == arm['manifest_sha256']
        inputs[arm['tag']] = dict(path=str(manifest_path), manifest_sha256=arm['manifest_sha256'], files=files)
        return measurement

    tables = summarize(groups, measure)
    mix = groups[0][0]['cfg']['mix']
    if figure is not None:
        arms = tuple(plot_arms) if plot_arms is not None else (1, 2, len(tags[0]))
        assert set(arms) <= set(range(1, len(tags[0]) + 1))
        assert figure.suffix == '.svg'
        svg = render_svg(tables['mean_curve'], mix, arms,
                         labels if labels is not None else [f'Arm {arm}' for arm in arms])
    out = u.ROOT / 'analysis' / out_tag
    out.mkdir(parents=True, exist_ok=False)
    if figure is not None:
        with figure.open('x', encoding='utf-8') as handle:
            handle.write(svg)
    for name, rows in tables.items():
        report.nr.write_csv(out / f'{name}.csv', rows)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e21_panel.py'),
             *(Path(module.__file__).resolve() for module in (joint, report, report.nr)))
    code = {}
    for path in paths:
        saved = src / path.name
        digest = u.sha(path)
        shutil.copyfile(path, saved)
        assert u.sha(saved) == digest
        code[str(saved.relative_to(out))] = digest
    u.save(out / 'source_hashes.json', dict(inputs=inputs, code=code))
    u.save(out / 'settings.json', dict(
        groups=tags, starts=[dict(lm=group[0]['cfg']['lm'], fingerprint=group[0]['refs']['base_fingerprint'])
                            for group in groups],
        mix=mix, margins=joint.DEFAULT_MARGINS, joint_fixed=joint.JOINT_FIXED,
        draws=joint.DRAWS, seed=joint.SEED, interval=.95,
        milestones='Apply E19 to each model start separately, with column 1 as its cost reference. '
                   'Wall time comes from the all bucket at each observed checkpoint.',
        mean_curve='Equal weight per model start. Reduction is step-zero NLL minus checkpoint NLL. '
                   'Minima and maxima are across starts. Counts describe one shared evaluation set.',
        paired='Later column minus earlier column. Average document loss sums across the fixed starts before '
               'resampling the shared documents. Each target count enters the denominator once. Intervals '
               'use the same seeded E19 draws for all contrasts and report zero-denominator draws. '
               'Effects use the last three mix observations, mix endpoint, final minus mix, and absolute final NLL.',
        figure=None if figure is None else dict(path=str(figure.resolve()), arms=arms, labels=labels)))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('--group', action='append', nargs='+', required=True)
    parser.add_argument('--figure', type=Path)
    parser.add_argument('--plot-arms', nargs=3, type=int)
    parser.add_argument('--labels', nargs=3)
    args = parser.parse_args(argv)
    return run(args.out, args.group, figure=args.figure, plot_arms=args.plot_arms, labels=args.labels)


if __name__ == '__main__':
    main()
