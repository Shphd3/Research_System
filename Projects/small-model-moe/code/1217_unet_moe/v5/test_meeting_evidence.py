from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

import meeting_evidence as evidence


COUNTS = dict(zip(evidence.BUCKETS, (12, 9, 3, 1, 2, 1, 1), strict=True))
LMS = {'run_a': 'A', 'run_b': 'B'}
ARMS, STEPS = ('context', 'linear'), (0, 128, 192)


def fixture_curves():
    models, curves = [], []
    for arm, step, bucket in evidence.curve_grid(ARMS, STEPS):
        n = COUNTS[bucket]
        delta = 5e-7 if step == 0 else {'context': -.25, 'linear': .25}[arm] * step / 128
        rows = []
        for i, (model, lm) in enumerate(LMS.items()):
            native = 2. + i + 1 / n
            loss = native + delta
            rows.append(dict(model=model, lm=lm, arm=arm, step=step, bucket=bucket, n=n, documents=1,
                             inputs=4096 * step, top1_nll_sum=n * loss, top1_nll=loss, native_nll=native,
                             top1_minus_native_nll=delta))
        models.extend(rows)
        curves.append(dict(rows[0], model='pooled', lm='pooled', n_models=2, native_nll=rows[0]['native_nll'] + .5,
                           top1_nll=rows[0]['top1_nll'] + .5, top1_nll_sum=rows[0]['top1_nll_sum'] + n * .5))
    return pd.DataFrame(models), pd.DataFrame(curves)


def test_recount_shared_token_denominator_and_reject_bad_counts():
    models, archived = fixture_curves()
    curves = evidence.recount(models, archived, LMS, ARMS, STEPS).set_index(evidence.KEYS)
    assert set(curves.index.get_level_values('arm')) == set(ARMS)
    assert len(curves) == len(ARMS) * len(STEPS) * len(COUNTS)
    row = curves.loc['context', 128, 'tail_seen']
    assert (row['n'], row['n_models'], row['native_nll'], row['top1_nll_sum'], row['top1_nll']) == (2, 2, 3., 5.5, 2.75)
    start = curves.loc['context', 0, 'tail_seen']
    assert start['native_nll'] == 3.
    assert start['top1_nll'] == pytest.approx(3. + 5e-7, abs=1e-12, rel=0)
    assert start['top1_minus_native_nll'] == pytest.approx(5e-7, abs=1e-12, rel=0)
    with pytest.raises(AssertionError, match='n_models'):
        evidence.recount(models, archived.assign(n_models=1), LMS, ARMS, STEPS)
    broken = models.copy()
    broken.loc[broken.index[-1], 'n'] += 1
    with pytest.raises(AssertionError, match='bucket counts'):
        evidence.recount(broken, archived, LMS, ARMS, STEPS)
    broken = archived.copy()
    broken.loc[broken.index[-1], 'top1_nll'] += .1
    with pytest.raises(AssertionError, match='top1_nll'):
        evidence.recount(models, broken, LMS, ARMS, STEPS)
    broken = models.copy()
    broken.loc[broken.index[-1], 'native_nll'] += .1
    with pytest.raises(AssertionError, match='native_nll'):
        evidence.recount(broken, archived, LMS, ARMS, STEPS)
    for per_model in (True, False):
        changed_models, changed_curves = models.copy(), archived.copy()
        changed = changed_models if per_model else changed_curves
        changed.loc[changed.index[-1], 'top1_minus_native_nll'] += .1
        with pytest.raises(AssertionError, match='top1_minus_native_nll'):
            evidence.recount(changed_models, changed_curves, LMS, ARMS, STEPS)


def test_margins_audit_both_endpoints_and_keep_arm_minus_base_sign():
    models, archived = fixture_curves()
    curves = evidence.recount(models, archived, LMS, ARMS, STEPS)
    spec = [('context', 'linear', 'Context vs. linear')]
    rows = [dict(arm='context', base='linear', metric='top1', reference_metric='top1', stage=stage,
                 bucket=bucket, n=n, n_models=2, point=point, lower=point - .125, upper=point + .125,
                 valid_draws=32, draws=32)
            for stage, point in (('mix', -.5), ('final', -.75)) for bucket, n in COUNTS.items()]
    paired = pd.DataFrame(rows)
    result = evidence.audited_margins(paired, curves, spec, 128, 192)
    assert result['plotted'].sum() == 3
    first = result.loc[result['plotted']].iloc[0]
    assert (first.point_millinats, first.lower_millinats, first.upper_millinats) == (-500., -625., -375.)
    with pytest.raises(AssertionError, match='Paired point'):
        evidence.audited_margins(paired.assign(point=-paired['point']), curves, spec, 128, 192)
    bad_final = paired.copy()
    bad_final.loc[bad_final['stage'].eq('final'), 'point'] = -.5
    with pytest.raises(AssertionError, match='Paired point'):
        evidence.audited_margins(bad_final, curves, spec, 128, 192)
    with pytest.raises(AssertionError):
        evidence.audited_margins(paired.assign(lower=paired['upper'] + 1), curves, spec, 128, 192)


def test_sealed_reader_rejects_wrong_manifest_and_member_hashes(tmp_path):
    bundle = tmp_path / 'analysis' / 'run'
    bundle.mkdir(parents=True)
    raw = b'n\n12\n'
    (bundle / 'curves.csv').write_bytes(raw)
    inputs = evidence.SealedInputs(tmp_path)
    manifest = {'files': {'curves.csv': sha256(raw).hexdigest()}}
    assert inputs.csv('run', manifest, 'curves.csv')['n'].tolist() == [12]
    (bundle / 'curves.csv').write_bytes(b'n\n13\n')
    with pytest.raises(AssertionError, match='SHA-256 mismatch'):
        inputs.csv('run', manifest, 'curves.csv')
    (bundle / 'manifest.json').write_bytes(b'{"kind":"v5_v06_report"}')
    with pytest.raises(AssertionError, match='SHA-256 mismatch'):
        inputs.manifest('run', 'v5_v06_report', '0' * 64)
    assert inputs.hashes[0]['file'] == Path('analysis/run/curves.csv').as_posix()


def test_replay_checks_logged_ce_difference_and_selected_ce_error():
    cost = pd.DataFrame([dict(run='run_a', lm='A', arm='context', replay_step=129,
                              replay_ce=2.001, original_step_ce=2., replay_minus_original_ce=.001, max_ce_abs=1e-6)])
    evidence.audit_cost(cost, {'run_a': 'A'}, ARMS, 128)
    with pytest.raises(AssertionError, match='Replay CE difference'):
        evidence.audit_cost(cost.assign(replay_minus_original_ce=-.001), {'run_a': 'A'}, ARMS, 128)
    with pytest.raises(AssertionError, match='Top1 replay CE mismatch'):
        evidence.audit_cost(cost.assign(max_ce_abs=.01), {'run_a': 'A'}, ARMS, 128)
