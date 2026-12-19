from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd
import pytest

import meeting_reversal as figures


def test_cue_status_uses_the_matching_group_and_counts_all_old_tail_slots():
    conditions = [(False, 'both', 'primary'), (True, 'primary', 'both')]
    hits = np.zeros((2, 1, len(conditions), 1, len(figures.PANELS)), dtype=int)
    hits[:, 0, :, 0, 4:6] = [[[3, 8], [7, 5]], [[1, 6], [9, 2]]]
    n = np.arange(10, 20)
    mask = figures.cell_mask(conditions, (4, 5), 'both')
    total, denom = figures.cell_totals(hits, mask, n)
    np.testing.assert_array_equal(total[:, 0, 0], [8, 3])
    assert denom == n[4] + n[5]
    hits[:, 0, :, 0, 7:] = [2, 3, 4]
    mask = figures.cell_mask(conditions, (7, 8, 9), 'overall')
    total, denom = figures.cell_totals(hits, mask, n)
    np.testing.assert_array_equal(total[:, 0, 0], [18, 18])
    assert denom == 2 * n[7:].sum()


def test_world_pass_checks_every_cell_before_pooling():
    hits = np.full((2, 1, 2, 2, 3), 95)
    hits[0, 0, 1, 1, 2] = 94
    stats = figures.strict_metrics(hits, np.full(3, 100))
    np.testing.assert_array_equal(stats['strict'][:, 0], [[True, False], [True, True]])
    np.testing.assert_array_equal(stats['conditions_passing'][:, 0], [[2, 1], [2, 2]])
    np.testing.assert_array_equal(stats['cells_passing'][:, 0], [[6, 5], [6, 6]])
    assert stats['min_accuracy'][0, 0, 1] == .94


def test_pair_effect_is_policy_minus_native_with_a_shared_denominator():
    pooled, paired = [], []
    for policy, bucket in product(('native', 'oracle', *figures.PAIR_ARMS), figures.BUCKETS):
        n = {'all': 20, 'common': 15, 'tail': 5}[bucket]
        delta = {'native': 0., 'oracle': -.5, 'ID': -.025}.get(policy, .0125)
        pooled.append(dict(scope='anchor', policy=policy, bucket=bucket, n=n, n_models=4,
                           model_token_count=4 * n, nll_sum=(2 + delta) * 4 * n, nll=2 + delta,
                           delta_vs_native=delta, nondeployable=policy in ('oracle', 'ID_displaced'),
                           switched=0, switch_fraction=0.))
        if policy != 'native':
            paired.append(dict(scope='anchor', policy=policy, reference_scope='anchor', reference='native',
                               bucket=bucket, n=n, n_models=4, n_models_negative=4 if delta < 0 else 0,
                               point=delta, lower=delta - .01, upper=delta + .01, valid_draws=4096, draws=4096))
    pooled, paired = pd.DataFrame(pooled), pd.DataFrame(paired)
    estimates = figures.pair_estimates(pooled, paired).set_index(['policy', 'bucket'])
    assert estimates.loc[('ID', 'tail'), 'point_millinats'] == -25.
    assert estimates.loc[('RX', 'all'), 'point_millinats'] == 12.5
    assert estimates.loc[('ID', 'tail'), 'model_token_count'] == 20
    assert not estimates.loc[('oracle', 'tail'), 'plotted']
    broken = paired.copy()
    broken.loc[broken['policy'].eq('ID'), 'point'] *= -1
    with pytest.raises(AssertionError, match='Paired policy minus native'):
        figures.pair_estimates(pooled, broken)


def test_sealed_member_rejects_wrong_hash(tmp_path):
    folder = tmp_path / 'analysis' / 'run'
    folder.mkdir(parents=True)
    raw = b'correct,n\n3,5\n'
    manifest = dict(kind='v5_qk_cue_exposure', files={'summary.csv': sha256(raw).hexdigest()})
    path = folder / 'manifest.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    table = folder / 'summary.csv'
    table.write_bytes(raw)
    reader = figures.SealedInputs(tmp_path)
    loaded = reader.manifest('run', manifest['kind'], sha256(path.read_bytes()).hexdigest())
    assert reader.csv('run', loaded, 'summary.csv')['correct'].item() == 3
    table.write_bytes(b'correct,n\n4,5\n')
    with pytest.raises(AssertionError, match='SHA-256 mismatch'):
        reader.csv('run', loaded, 'summary.csv')
    with pytest.raises(AssertionError, match='SHA-256 mismatch'):
        reader.manifest('run', manifest['kind'], '0' * 64)
