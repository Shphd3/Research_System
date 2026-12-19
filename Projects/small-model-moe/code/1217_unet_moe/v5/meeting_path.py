"""Audit one paired Q47 example and draw its credit routing computation."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from meeting_credit_gate import example_rows, read_bundle


STEM = '30_path'
WORLD, ORIENTATION, DOSE, STEP, GROUP_RULE = 173701, 0, 16, 16, 1
N = 384
TAUGHT, WITNESS, TEST = 109, 129, 39
RUNS = {'q47a': ('local', 'Keep the old rule'), 'q47b': ('broad', 'Switch location')}
ARMS = ('uncapped', 'capped')
CORRECT = {'q47a': (0, 384), 'q47b': (383, 383)}
SLOTS = ('taught_slots', 'witness_slots')
STEPS = tuple(range(1, STEP + 1))
TARGETS = (*(f'{STEM}.{ext}' for ext in ('svg', 'pdf', 'png')),
           *(f'{STEM}_{name}.csv' for name in ('example', 'weights', 'hashes')))


def cue(pair):
    a, b = divmod(pair, 12)
    return f'A{a:02d} B{b:02d}'


def selected_updates(updates, audit, dose):
    keep = (updates['world'].eq(WORLD) & updates['orientation'].eq(ORIENTATION)
            & updates['dose'].eq(DOSE) & updates['update'].between(1, STEP))
    rows = updates.loc[keep, ['update', 'batch_input_sha256', *SLOTS]]
    steps = rows.set_index('update', verify_integrity=True).loc[list(STEPS)].copy()
    for column in SLOTS:
        steps[column] = steps[column].map(lambda value: tuple(json.loads(value)))
        assert steps[column].map(len).isin((0, 2)).all(), column
    witness = dict(zip(dose['witness_steps'], dose['witness_slots'], strict=True))
    assert steps['taught_slots'].tolist() == [tuple(audit['taught_slots'][step - 1]) for step in STEPS]
    assert steps['witness_slots'].tolist() == [tuple(witness[step]) if step in witness else () for step in STEPS]
    return steps


def weight_rows(updates):
    """Unit-sum answer credit gives n units before any cue weighting."""
    left, right = (updates[run] for run in RUNS)
    pd.testing.assert_frame_equal(left, right)
    counts = tuple(int(left[name].map(len).sum()) // 2 for name in SLOTS)
    assert counts == (16, 2), counts
    return pd.DataFrame([
        dict(world=WORLD, orientation=ORIENTATION, dose=DOSE, update=STEP, group_rule=GROUP_RULE,
             pair=pair, cue=cue(pair), exposure=exposure, count=n, raw_mass=n, capped_mass=n / (1 + n))
        for pair, exposure, n in zip((TAUGHT, WITNESS), ('taught', 'witness'), counts, strict=True)
    ])


def checked_example(run, curves, mappings, evaluation):
    panel, condition = RUNS[run]
    rows = example_rows(run, curves, mappings, world=WORLD, group_rule=GROUP_RULE)
    rows = rows.set_index('arm', verify_integrity=True).loc[list(ARMS)].reset_index()
    assert (evaluation['panel'], evaluation['rule'], evaluation['n']) == (panel, 0 if panel == 'local' else GROUP_RULE, N)
    for column, value in (('world', WORLD), ('orientation', ORIENTATION), ('dose', DOSE), ('update', STEP),
                          ('group_rule', GROUP_RULE), ('panel', panel), ('rule', evaluation['rule']), ('n', N),
                          ('actual_rule', GROUP_RULE), ('taught_pair', TAUGHT), ('witness_pair', WITNESS), ('test_pair', TEST)):
        assert rows[column].eq(value).all(), (run, column)
    np.testing.assert_allclose(rows['accuracy'] * N, rows['correct'], atol=1e-10, rtol=0, err_msg=run)
    assert tuple(rows['correct']) == CORRECT[run], run
    return rows.assign(condition=condition, test_cue=cue(TEST))


def read_updates(root, run, manifest_hash):
    folder = Path('analysis') / run
    raw = (root / folder / 'manifest.json').read_bytes()
    assert sha256(raw).hexdigest() == manifest_hash, run
    relative = folder / 'updates.csv'
    contents = (root / relative).read_bytes()
    digest = sha256(contents).hexdigest()
    assert digest == json.loads(raw)['files']['updates.csv'], relative
    frame = pd.read_csv(BytesIO(contents), dtype={'batch_input_sha256': str})
    return frame, dict(run=run, file=relative.as_posix(), sha256=digest)


def load_sources(root):
    hashes, examples = [], []
    updates, identities = {}, {}
    for run in RUNS:
        curves, mappings, records, _, provenance = read_bundle(root, run)
        audit, = (record for record in records if record['world'] == WORLD)
        dose, = (entry for entry in audit['doses'] if entry['dose'] == DOSE)
        evaluation = audit['evaluation'][ORIENTATION][f'test/{GROUP_RULE}']
        identities[run] = (audit['joint_file_sha256'], audit['joint_weights_sha256'], dose['input_sha256'],
                           evaluation['input_sha256'])
        trace, update_hash = read_updates(root, run, provenance[0]['sha256'])
        updates[run] = selected_updates(trace, audit, dose)
        examples.append(checked_example(run, curves, mappings, evaluation))
        hashes.extend([*provenance, update_hash])
    first, second = identities.values()
    assert first == second, 'The paired conditions must share weights, training inputs and test inputs'
    source = Path(__file__).resolve()
    hashes.append(dict(run='figure', file=source.name, sha256=sha256(source.read_bytes()).hexdigest()))
    return dict(example=pd.concat(examples, ignore_index=True), weights=weight_rows(updates),
                hashes=pd.DataFrame(hashes))


def draw_computation(ax):
    from meeting_figures import BLUE, DARK, GRID, ORANGE, PALE, SLATE, TEAL, arrow, box

    ax.set(xlim=(0, 120), ylim=(0, 36))
    ax.set_axis_off()
    ax.text(0, 33, 'A   From observed answer to one retrieval', fontsize=16, weight='bold', va='center')

    box(ax, 0, 7, 21, 16, '', fill=PALE)
    ax.text(10.5, 19.4, 'Observed answer', ha='center', va='center', weight='bold', fontsize=13)
    ax.text(10.5, 16.2, 'Training only', ha='center', va='center', color=SLATE, fontsize=10.5)
    for expert, (x, color) in enumerate(zip((4.3, 8.4, 12.6, 16.7), (BLUE, TEAL, ORANGE, SLATE), strict=True)):
        ax.plot(x, 12.6, marker='o', ms=7.5, color=color)
        ax.text(x, 9.6, f'E{expert}', ha='center', va='center', fontsize=10, color=DARK)
    arrow(ax, (21.7, 15), (25.3, 15))
    box(ax, 26, 8.6, 23, 12.8, 'Answer credit\nNormalize expert likelihoods\nSum credit by cue to get S',
        fill='#E7EEF9', edge=BLUE, size=11.5)

    box(ax, 55, 19.5, 29, 8.5, 'Same cue\nKeep its sum S', fill=PALE, edge=BLUE, size=12)
    box(ax, 55, 1.2, 29, 13.2, 'Other cues\nS / (1 + count) for each cue\n× Cue similarity × Old route overlap',
        fill='#E1F2EB', edge=TEAL, size=11.5)
    ax.plot([49.7, 51.5], [15, 15], color=SLATE, lw=1.3)
    arrow(ax, (51.5, 15), (54.3, 23.75), color=BLUE)
    arrow(ax, (51.5, 15), (54.3, 7.8), color=TEAL)

    box(ax, 87, 25.1, 21, 5.9, 'Half of old route', fill=PALE, edge=GRID, size=11.5)
    ax.plot(97.5, 15, marker='o', ms=21, color=DARK, zorder=4)
    ax.text(97.5, 15, '+', color='white', ha='center', va='center', weight='bold', fontsize=15, zorder=5)
    arrow(ax, (84.7, 23.75), (95.9, 16.7), color=BLUE)
    arrow(ax, (84.7, 7.8), (95.9, 13.3), color=TEAL)
    arrow(ax, (97.5, 24.4), (97.5, 17.5))
    arrow(ax, (99.3, 15), (104.8, 15))
    box(ax, 105.5, 9.4, 14, 11.2, 'Top 1\nOne retrieval', fill='#E7EEF9', edge=BLUE, size=11.5, weight='bold')


def draw_weights(fig, weights):
    from meeting_figures import ORANGE, SLATE, TEAL, style_axis

    fig.text(.06, .423, 'B   How much credit can travel?', fontsize=16, weight='bold')
    fig.text(.06, .388, 'Before similarity weighting', fontsize=11, color=SLATE)
    for column, title, color, xpos, limit, ticks in (
        ('raw_mass', 'Full count', ORANGE, .144, 20, (0, 4, 8, 12, 16)),
        ('capped_mass', 'Capped', TEAL, .365, 1.23, (0, .25, .5, .75, 1)),
    ):
        ax = fig.add_axes((xpos, .132, .158, .193))
        ax.set_title(title, loc='left', color=color, fontsize=12, weight='bold', pad=9)
        ax.barh(range(len(weights)), weights[column], color=color, height=.27, zorder=3)
        ax.set(ylim=(1.53, -.53), xlim=(0, limit), xticks=ticks, yticks=range(len(weights)),
               yticklabels=weights['cue'] if column == 'raw_mass' else [])
        style_axis(ax)
        ax.tick_params(labelsize=10)
        for y, row in enumerate(weights.itertuples(index=False)):
            label = str(row.count) if column == 'raw_mass' else f'{row.count}/{1 + row.count}'
            ax.annotate(label, (getattr(row, column), y), xytext=(5, 0), textcoords='offset points',
                        va='center', color=color, fontsize=11, weight='bold')


def draw_results(fig, example):
    from meeting_figures import GRID, ORANGE, PALE, SLATE, TEAL, box

    fig.text(.57, .423, 'C   One new cue, two required answers', fontsize=16, weight='bold')
    fig.text(.57, .388, f'{cue(TEST)}   /   After {STEP} updates', fontsize=11, color=SLATE)
    ax = fig.add_axes((.57, .114, .37, .228), xlim=(-1, 59), ylim=(0, 22), frameon=False)
    ax.set_axis_off()
    rows = example.set_index(['run', 'arm'], verify_integrity=True)
    for x, label, color in ((30, 'Full count', ORANGE), (45, 'Capped', TEAL)):
        ax.text(x + 6, 19.4, label, color=color, ha='center', va='center', fontsize=12, weight='bold')
    for y, (run, (_, label)) in zip((10.3, 2.0), RUNS.items(), strict=True):
        ax.text(0, y + 3, label, va='center', fontsize=12)
        for x, arm, fill, color in ((30, 'uncapped', PALE, ORANGE), (45, 'capped', '#E1F2EB', TEAL)):
            row = rows.loc[run, arm]
            box(ax, x, y, 12, 6, f'{row.correct}/{row.n}', fill=fill, edge=GRID, color=color, size=13, weight='bold')


def plot(example, weights):
    from meeting_figures import caption, heading, plt

    fig = plt.figure(figsize=(15.6, 7.2))
    heading(fig, '30   Which examples should change another route?',
            'Learned experts are fixed   /   One development world   /   384 fresh tables per condition')
    draw_computation(fig.add_axes((.06, .469, .88, .36)))
    draw_weights(fig, weights)
    draw_results(fig, example)
    caption(fig, f'Illustrative paired example from world {WORLD}. The two conditions use the same inputs and different answer assignments.')
    return fig


def render(root, out):
    from meeting_figures import export

    root, out = root.resolve(), out.resolve()
    assert not out.is_relative_to(root), '--out must be outside the experiment root'
    for name in TARGETS:
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    tables = load_sources(root)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        export(plot(tables['example'], tables['weights']), stage, STEM, **tables)
        for name in TARGETS:
            (out / name).hardlink_to(stage / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    render(args.root, args.out)


if __name__ == '__main__':
    main()
