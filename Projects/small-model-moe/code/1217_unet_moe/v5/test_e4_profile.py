import pytest
import torch

import e4_profile as profile


def row(step, layer='', admitted=0, *, private=0, phase='mix'):
    return dict(step=str(step), phase=phase, probe_layer=str(layer), probe_admitted=str(admitted),
                inputs='16', answers='8', step_cuda_seconds='.25', step_wall_seconds='.5',
                factual_l0_eligible_private=str(private))


def test_probe_layer_and_backward_class_budget():
    trace = [row(1, 0, 3), row(2, 1, 1), row(3, 2), row(4, 0, phase='review'),
             row(5, 1, 2, phase='review')]
    reps, steps = profile.sample_steps(trace, dict(mode='split'), 3)
    assert steps == {1, 2, 3, 4}
    counts = {step: dict(matrix_attention_flops=step * 100) for step in steps}
    rows = list(profile.budget_rows('run', trace, reps, counts))
    assert [item['update_flops'] for item in rows] == [100, 200, 300, 400, 200]
    assert rows[-1]['cumulative_flops'] == 1200 and rows[-1]['representative_step'] == 2
    mix, review, total = profile.phase_rows('run', rows)
    assert [item['update_flops'] for item in (mix, review, total)] == [600, 600, 1200]
    assert total['inputs'] == 80 and total['answers'] == 40 and total['update_cuda_seconds'] == 1.25


def test_no_probe_profiles_two_steps_and_first_private_write():
    rows = [row(1), row(2), row(3, private=1), row(4, private=2)]
    reps, steps = profile.sample_steps(rows, dict(mode='split', path_only=True), 1)
    assert reps == {(-1, False): 1} and steps == {1, 2, 3}
    assert profile.sample_steps(rows, dict(mode='continuous'), 1)[1] == {1, 2}


def test_transfer_counts_separate_training_costs_and_sample_first_teacher_per_layer():
    trace = []
    for step, supervised in enumerate((0, 0, 0, 16, 7, 16, 0, 7, 16), 1):
        fields = row(step, phase='mix' if step <= 6 else 'review')
        fields.update({f'factual_l{i}_eligible_private': str(int(step == 3 and i == 0)) for i in range(3)})
        trace.append(dict(fields, transfer_supervised=str(supervised), transfer_layer=str((step - 1) % 3),
                          transfer_clock=str(int(step >= 4))))
    cfg = dict(mode='split', path_only=True, transfer_method='last')
    representatives, sampled = profile.sample_steps(trace, cfg, 3)
    assert representatives == {(-1, 0): 1, (-1, 16): 4, (-1, 7): 5}
    assert type(profile.update_class(trace[0])[1]) is int
    assert sampled == {1, 2, 3, 4, 5, 6}
    counts = {1: 100, 2: 100, 3: 100, 4: 180, 5: 140, 6: 180}
    measured = {step: dict(matrix_attention_flops=count, matrix_attention_by_operator={'aten.mm': count})
                for step, count in counts.items()}
    profile.check_sample_classes(trace, representatives, measured)
    rows = list(profile.budget_rows('e7', trace, representatives, measured))
    assert [r['representative_step'] for r in rows] == [1, 1, 1, 4, 5, 4, 1, 5, 4]
    assert [r['transfer_supervised'] for r in rows] == [0, 0, 0, 16, 7, 16, 0, 7, 16]
    assert [r['transfer_layer'] for r in rows] == [0, 1, 2] * 3
    assert rows[5]['directly_profiled'] and not rows[6]['directly_profiled']
    assert rows[6]['update_flops'] == 100 and rows[-1]['cumulative_flops'] == 1220
    assert [r['update_flops'] for r in profile.phase_rows('e7', rows)] == [800, 420, 1220]
    with pytest.raises(AssertionError, match='trace and transfer config disagree'):
        profile.sample_steps([row(1)], cfg, 3)


def test_transfer_replay_checks_history_and_teacher_objective():
    actual = dict(transfer_supervised=7, transfer_layer=0, transfer_clock=1, transfer_weighted=.4,
                  ce=2., aux=1., objective=2.41)
    archived = {key: str(value) for key, value in actual.items()}
    profile.check_transfer_replay(profile.transfer_replay_record(actual, archived))
    for changed in (dict(transfer_supervised=0), dict(transfer_layer=1), dict(transfer_clock=2),
                    dict(transfer_weighted=.3), dict(objective=2.01)):
        with pytest.raises(AssertionError):
            profile.check_transfer_replay(profile.transfer_replay_record(dict(actual, **changed), archived))


def test_registered_nonmatrix_operators_are_visible_but_excluded():
    result = profile.operator_summary(dict(flops=224, by_operator={
        'aten.mm': 100, 'aten._scaled_dot_product_flash_attention': 120, 'aten.convolution': 4}))
    assert result['matrix_attention_flops'] == 220
    assert result['excluded_by_operator'] == {'aten.convolution': 4}


def test_log_scale_tie_and_reverse_mismatch():
    bits = torch.arange(256, dtype=torch.int32) + torch.tensor(-.8).view(torch.int32)
    values = bits.view(torch.float32)
    i = (values[:-1].exp() == values[1:].exp()).nonzero()[0].item()
    high, low = values[i:i + 2].tolist()
    log_gate = torch.full((16, 256, 4), -8.)
    flat = log_gate.view(-1, 4)
    flat[:3316, 1] = -.01
    flat[3316, :2] = torch.tensor([low, high])
    flat[3317:, 0] = -.01
    trace = {f'k_l2_route{i}_top1': 3316 / 4096 if i == 1 else 0. for i in (1, 2, 3)}
    trace['factual_l2_eligible_private'] = 3317
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        receipt = profile.tie_record(log_gate, trace, .95)
    profile.check_tie(receipt)
    site = receipt['differences'][0]
    assert (site['batch'], site['position']) == divmod(3316, 256)
    assert receipt['device'] == 'cpu' and receipt['cpu_exp_argmax_disagreements'] == 0
    assert receipt['cpu_exp_private'] == receipt['exp_private']
    assert site['cpu_exp'] == site['exp'] and site['cpu_rounded'] == site['rounded']
    with pytest.raises(AssertionError):
        profile.check_tie(dict(receipt, exp_private=3317))


@pytest.mark.parametrize('probe_layers', ((0, 1, 0), ('', '', '')))
def test_mix_checkpoint_progress_counts_only_mix_probes(probe_layers):
    keys = profile.trainer.PROBE_COUNTS
    trace = [dict(probe_layer=str(layer), **dict.fromkeys(keys, step if layer != '' else 0))
             for step, layer in enumerate(probe_layers, 1)]
    cumulative = [{}, {}, dict(step=2, answers=8, adapter_steps=[1, 1], bank_steps=[1, 0])]
    progress = profile.mix_checkpoint_progress(cumulative, trace, mix=2, depth=2)
    expected = [1, 2] if probe_layers[0] != '' else [0, 0]
    assert progress == dict(cumulative[2], probe_by_layer=[dict.fromkeys(keys, n) for n in expected])
    assert 'probe_by_layer' not in cumulative[2]


def test_replay_rejects_environment_mismatch():
    settings = dict(torch='2.x', cuda='12.x', gpu='fixture', parameters='float32', autocast='bfloat16',
                    tf32=False, deterministic=True, cublas_workspace=':4096:8')
    profile.verify_environment(settings, settings)
    for bad in (dict(tf32=True), dict(autocast='float32'), dict(gpu='other')):
        with pytest.raises(AssertionError):
            profile.verify_environment(settings, dict(settings, **bad))
