from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd
import pytest

import meeting_core as core


def test_dose_pairing_and_interaction_directions():
    values = {('aligned', 0): (300, .5), ('aligned', 64): (100, .8),
              ('permuted', 0): (310, .6), ('permuted', 64): (280, .5)}
    rows = pd.DataFrame([dict(world=w, mode=mode, count=count, restricted_k=steps + w,
                              tail_held_joint_accuracy=accuracy, warm_sha=f'warm{w}', stream=f'stream{w}')
                         for w in (2, 1) for (mode, count), (steps, accuracy) in values.items()])
    paired = core.paired_grid(rows, world=(1, 2), mode=core.MODES, count=(0, 64))
    raw, ci = core.contrasts(core.dose_deltas(paired), core.intervals(121827, (1, 2)))
    interaction = ci.set_index(['metric', 'contrast']).xs('aligned_minus_permuted_improvement', level='contrast')
    np.testing.assert_allclose(interaction.loc[core.STEPS, ['point', 'lower', 'upper']], [170.] * 3)
    np.testing.assert_allclose(interaction.loc[core.ACCURACY, ['point', 'lower', 'upper']], [.4] * 3)
    assert len(raw) == 12
    for invalid in (rows.iloc[1:], pd.concat([rows, rows.iloc[[0]]]), rows.assign(stream=range(len(rows)))):
        with pytest.raises(AssertionError):
            core.paired_grid(invalid, world=(1, 2), mode=core.MODES, count=(0, 64))


def test_grid_accepts_exact_single_dimension():
    rows = pd.DataFrame({'e': [3, 1, 2], 'risk': [.3, .1, .2]})
    expected = rows.iloc[[1, 2, 0]].reset_index(drop=True)
    pd.testing.assert_frame_equal(core.grid(rows, e=(1, 2, 3)), expected)
    for invalid in (rows.iloc[1:], rows.assign(e=[3, 1, 1]), rows.assign(e=[3, 1, 4])):
        with pytest.raises(AssertionError, match='Invalid grid'):
            core.grid(invalid, e=(1, 2, 3))


def test_failure_matrix_respects_most_selected_and_denominator():
    counts = (128, 0, 128, 128)
    rows = pd.DataFrame([dict(world=173510, step=768, panel='tail_held', arm='qonly', run=run,
                              e=e, branch=branch, n=384, accuracy=branch / 3,
                              gate_count=counts[branch], gate_fraction=counts[branch] / 384)
                         for run, e, branch in product(core.FAILURE_RUNS, range(1, 4), range(4))])
    matrix = core.failure_matrix(rows)
    assert matrix['most_selected'].sum() == 18
    assert not matrix.loc[matrix['branch'].eq(1), 'most_selected'].any()
    for bad in (rows.iloc[1:], pd.concat([rows, rows.iloc[[0]]]), rows.assign(n=383),
                rows.assign(gate_count=0), rows.assign(gate_fraction=.1)):
        with pytest.raises(AssertionError):
            core.failure_matrix(bad)


def test_csv_verification_and_output_guard(tmp_path):
    root = tmp_path / 'input'
    bundle = root / 'analysis' / 'test'
    bundle.mkdir(parents=True)
    data = b'world\n173501\n'
    digest = sha256(data).hexdigest()
    path = bundle / 'runs.csv'
    path.write_bytes(data)
    (bundle / 'manifest.json').write_text(json.dumps({'files': {'runs.csv': digest}}))
    inputs = core.SealedCSVs(root)
    frame = inputs.read('analysis/test')
    assert frame['world'].item() == 173501 and frame['input_csv_sha256'].item() == digest
    path.write_bytes(data + b'173502\n')
    with pytest.raises(AssertionError):
        inputs.read('analysis/test')
    with pytest.raises(AssertionError):
        core.render(root, root / 'output', ('10_dose',))
    out = tmp_path / 'output'
    out.mkdir()
    existing = out / '10_dose.svg'
    existing.write_text('prior figure')
    with pytest.raises(FileExistsError):
        core.render(root, out, ('10_dose',))
    assert existing.read_text() == 'prior figure'
