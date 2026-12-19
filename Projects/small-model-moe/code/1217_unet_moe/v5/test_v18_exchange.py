import numpy as np
import torch

import v18_exchange as e
from test_nat_gain import backbone


def test_coalitions_split_delta_and_keep_each_endpoint_immutable():
    assert sorted(map(len, e.COALITIONS.values())) == [32, 64]
    assert e.COALITIONS[e.TREATED][1] == 'swap_000001'
    assert e.COALITIONS[e.CONTROL][-1] == 'swap_11111'
    arm = e.trainer.v10.V18(backbone('gg'), 10, compatibility='relative', query_power=2, pair_route='past').eval()
    reader = e.exchange.FrozenReader(arm, 'prefix+scores', (None, {'prefix+scores': (torch.zeros(10), torch.ones(10))}, {}))
    weights = {key: param.detach().clone() for key, param in e.nt.trainables(arm).items()}
    final = {key: value + .2 for key, value in weights.items()}
    mix, end = (e.split_weights(state, e.GROUPS) for state in (weights, final))
    before = {name: value.clone() for name, value in reader.state_dict().items()}
    original_weights = {name: value.clone() for name, value in weights.items()}
    original_final = {name: value.clone() for name, value in final.items()}
    for mask in range(len(e.COALITIONS[e.TREATED])):
        hybrid = e.exchange_weights(mix, end, e.GROUPS, mask)
        split = e.split_weights(hybrid, e.GROUPS)
        for bit, key in enumerate(e.GROUPS):
            for name in (('gate.weight', 'gate.bias') if key == 'gate' else (key,)):
                torch.testing.assert_close(split[name], (end if mask & (1 << bit) else mix)[name], atol=0, rtol=0)
    torch.testing.assert_close(e.merge_weights(mix), weights, atol=0, rtol=0)
    words = torch.tensor([[2, 7, 2, 3, 9]])
    with torch.no_grad():
        hybrid = e.exchange_weights(mix, end, e.GROUPS, 0)
        actual = e.exchange.call_reader(reader, hybrid, words)
        torch.testing.assert_close(actual, reader(words), atol=0, rtol=0)
        e.exchange.call_reader(reader, e.exchange_weights(mix, end, e.GROUPS, 63), words)
    torch.testing.assert_close(reader.state_dict(), before, atol=0, rtol=0)
    torch.testing.assert_close(weights, original_weights, atol=0, rtol=0)
    torch.testing.assert_close(final, original_final, atol=0, rtol=0)


@torch.no_grad()
def test_theta_disappears_in_copied_v15_and_zero_theta_has_same_bias():
    base = backbone('gg')
    config = dict(compatibility='relative', query_power=2)
    v18 = e.trainer.v10.V18(base, 10, pair_route='past', **config).eval()
    v15 = e.trainer.v10.V15(base, 10, **config).eval()
    v18.theta.copy_(torch.tensor([-.7, .2, .5, -.1]))
    v18.B.copy_(torch.arange(v18.B.numel()).reshape_as(v18.B) * .1)
    v18.D.copy_(v18.B * .5)
    weights = e.nt.trainables(v18)
    controls = e.theta_controls(weights)
    assert controls['copied_v15'].keys() == e.nt.trainables(v15).keys()
    assert controls['zero_theta']['theta'].count_nonzero() == 0 and v18.theta.count_nonzero() == 4
    words = torch.tensor([[2, 7, 2, 3, 9]])
    view = 'prefix+scores'
    calibration = (None, {view: (torch.zeros(10), torch.ones(10))}, {})
    readers = [e.exchange.FrozenReader(arm, view, calibration) for arm in (v18, v15)]
    zero = e.exchange.call_reader(readers[0], controls['zero_theta'], words)
    plain = e.exchange.call_reader(readers[1], controls['copied_v15'], words)
    torch.testing.assert_close(zero['log_gate'], plain['log_gate'], atol=0, rtol=0)
    torch.testing.assert_close(zero['logits'], plain['logits'], atol=1e-5, rtol=1e-5)
    context = v18.encode(words)
    log_gate = v18._log_gate(context, torch.zeros((*words.shape, 10)))
    probabilities = log_gate.exp()
    original = v18._relation_bias(context, log_gate, probabilities)
    v18.theta.zero_()
    assert not torch.allclose(v18._relation_bias(context, log_gate, probabilities), original)


def test_contrasts_and_paired_denominators():
    counts = np.tile(np.array([[1], [3]]), (1, len(e.nr.BUCKETS)))
    model_scale = np.array([1., 3.])[:, None, None]
    values = {}
    for arm, coefficients in ((e.TREATED, (2, -1, 3, 4, 5, 6)), (e.CONTROL, (1, -1, 2, 4, 5))):
        values[arm] = np.stack([(10 + sum(coef for bit, coef in enumerate(coefficients) if mask & (1 << bit)))
                                * model_scale * counts for mask in range(len(e.COALITIONS[arm]))], axis=1)
    attribution = {arm: np.moveaxis(e.shapley(np.moveaxis(block, 1, 0), e.ARM_GROUPS[arm]), 0, 1)
                   for arm, block in values.items()}
    controls = {f'{stage}_{kind}': values[e.TREATED][:, i] - model_scale * counts
                for stage, i in (('mix', 0), ('final', -1)) for kind in ('zero_theta', 'copied_v15')}
    contrasts = dict(e.contrasts(values, attribution, controls))
    cross = 'rps7_minus_vds7'
    np.testing.assert_allclose(contrasts[cross, 'extra_forgetting'], 8 * model_scale * counts)
    np.testing.assert_allclose(contrasts[cross, 'shapley_theta'], 6 * model_scale * counts)
    np.testing.assert_allclose(contrasts[e.TREATED, 'add_at_mix_k_gain'], -model_scale * counts)
    np.testing.assert_allclose(contrasts[e.TREATED, 'rollback_at_final_k_gain'], model_scale * counts)
    np.testing.assert_array_equal(contrasts[e.TREATED, 'mix_zero_theta_minus_copied_v15'], 0.)
    rows = list(e.paired_rows(values, attribution, controls, counts, draws=32))
    row, = (row for row in rows if (row['arm'], row['contrast'], row['bucket']) == (cross, 'extra_forgetting', 'all'))
    assert row['n'] == 4 and row['n_models'] == 2 and row['valid_draws'] == 32
    assert row['point'] == row['lower'] == row['upper'] == 16.
