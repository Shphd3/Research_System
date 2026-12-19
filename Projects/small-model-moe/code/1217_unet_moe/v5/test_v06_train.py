from copy import deepcopy
import math

import numpy as np
import pytest
import torch

import v06_train as train
from test_nat_gain import backbone, tokens


def spec(mode='protect', **options):
    view = 'none' if mode in ('shared', 'uniform') else 'prefix'
    return dict(dict(label=mode, mode=mode, view=view, lr=dict.fromkeys(train.GROUPS[mode], .01),
                     center=0., jitter=.07, p0=.55, cut=.95, gate_std=0.), **options)


def statistics():
    return {'prefix': (torch.zeros(6), torch.tensor(1.))}


def test_config_and_seeded_gate():
    cfg = dict(lm='toy', seed=7, draw=2, hook='G', batch=2, mix=1, review=1,
               train_start=160000, test_start=170000, test_rows=3, eval_steps=[0, 1, 2],
               arms=[spec(mode) for mode in train.GROUPS])
    train.validate_config(cfg)
    with pytest.raises(AssertionError):
        train.validate_config(dict(cfg, arms=[spec(lr={'gain': .01})]))
    base = backbone('gg')
    state = torch.random.get_rng_state()
    model, _ = train.build_arm(base, spec(gate_std=.3), statistics(), 7)
    want = torch.randn((4, 6), generator=torch.Generator().manual_seed(7)) * (.3 / math.sqrt(6))
    torch.testing.assert_close(model.gate.weight, want, atol=0, rtol=0)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize('initially_open', [False, True])
def test_protect_skip_preserves_adam_and_trace(tmp_path, initially_open):
    base = backbone('fg', 'stack', 'g')
    stats = statistics()
    arm_cfg = spec()
    model, opt = train.build_arm(base, arm_cfg, stats, 4)
    x = tokens()[:, :5]
    y = x.roll(1, 1)
    valid = torch.arange(x.shape[1]).expand_as(x) < 3
    forward = lambda words: train.predict(model, words, 'prefix', None, stats, {})
    if initially_open:
        previous = train.train_step(model, opt, forward, x, y, valid, .95)
        assert not previous['skip_gain']
    with torch.no_grad():
        model.gate.bias[0] = 10
    gain = model.delta.detach().clone()
    old_state = deepcopy(opt.state_dict()['state'])
    update = train.train_step(model, opt, forward, x, y, valid, .95)
    assert update['skip_gain'] and update['admitted'] == 0 and model.delta.grad is None
    torch.testing.assert_close(model.delta, gain, atol=0, rtol=0)
    clocks = dict(gain=int(initially_open), gate=1 + int(initially_open))
    train.group_clocks(opt, clocks)
    if initially_open:
        gain_id = opt.state_dict()['param_groups'][0]['params'][0]
        torch.testing.assert_close(opt.state_dict()['state'][gain_id], old_state[gain_id], atol=0, rtol=0)
    exposure = dict(inputs=10, answers=6, tails=0, tail_targets_present=4, tail_inputs=2)
    row = train.trace_row(2, 1, exposure, exposure, update, .1, .2)
    assert row['phase'] == 'review' and row['gain_skipped'] and row['top1_load_0'] == 6
    assert row['top1_nll'] == row['top1_nll_sum'] / 6
    assert sum(row[f'prior_mass_{i}'] for i in range(4)) == pytest.approx(6.)
    train.nt.write_csv(tmp_path / 'trace.csv', [row])
    assert train.nr.csv_rows(tmp_path / 'trace.csv')[0].keys() == row.keys()
    path = tmp_path / 'final.pt'
    torch.save(train.checkpoint_state(model, opt), path)
    saved = torch.load(path, weights_only=True)
    restored, restored_opt = train.build_arm(base, arm_cfg, stats, 4)
    train.restore_checkpoint(restored, restored_opt, saved)
    train.group_clocks(restored_opt, clocks)
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), saved)
    actual = train.predict(restored, x, 'prefix', None, stats, {})
    torch.testing.assert_close(actual, forward(x), atol=0, rtol=0)


def test_document_nll_is_token_weighted_and_preserves_empty_buckets(tmp_path):
    loss = np.array([[2., 100., 100.], [4., 6., 8.]], dtype=np.float32)
    mask = np.array([[True, False, False], [True, True, True]])
    masks = {k: np.zeros_like(mask) for k in train.nr.BUCKETS}
    masks['all'][:] = True
    masks['common'] = mask
    counts = np.stack([masks[k].sum(1) for k in train.nr.BUCKETS], axis=-1)
    route = np.zeros_like(loss, dtype=np.int64)
    values = dict.fromkeys(train.METRICS, loss)
    values.update(route=route, best=route, route_ce=loss[..., None],
                  prior=np.ones_like(loss[..., None]), posterior=np.ones_like(loss[..., None]))
    sums, rows = train.bucket_summary('toy', 0, values, masks, counts, 0., 0., np.zeros_like(counts))
    common = rows[1]
    assert common['n'] == 4 and common['documents'] == 2 and common['top1_nll'] == 5.
    assert sum(common[f'route_count_{i}'] for i in range(4)) == 4
    assert rows[2]['top1_nll'] is None and common['prior_mean_1'] is None
    path = tmp_path / 'document_sums.npz'
    train.write_document_sums(path, [0], [sums], counts, [10, 11], [12, 13], 1)
    with np.load(path, allow_pickle=False) as archive:
        assert archive['top1'].dtype == np.float64 and archive['top1'].shape == (1, 2, len(train.nr.BUCKETS))
        np.testing.assert_array_equal(archive['top1'][0, :, 1], [2., 18.])
        np.testing.assert_array_equal(archive['counts'], counts)
        np.testing.assert_array_equal(archive['route_available'], [True, False, False, False])


@pytest.mark.parametrize('match,coupling,condition', [('gg', None, None), ('fg', 'stack', 'g')])
def test_forward_features_are_causal_and_sparse_native_start(match, coupling, condition):
    stats = statistics()
    base = backbone(match, coupling, condition)
    model, _ = train.build_arm(base, spec(), stats, 3)
    x = tokens()[:, :8]
    other = x.clone()
    other[:, 5:] = (other[:, 5:] + 1) % base.vocab
    context_for = lambda arm, words: train.make_features(arm, words, 'prefix', None, stats, {})
    with torch.no_grad():
        first, second = [model.predict(*context_for(model, words)) for words in (x, other)]
        torch.testing.assert_close(first['logits'][:, :5], second['logits'][:, :5])
        torch.testing.assert_close(first['log_gate'][:, :5], second['log_gate'][:, :5])
        torch.testing.assert_close(model.top1(*context_for(model, x)), base(x)['logits'], atol=0, rtol=0)
        report, ce = train.top1_check(model, context_for, torch.cat((x, x[:, :1]), 1))
    assert ce.shape == x.shape and report['max_abs'] < 1e-5
