import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from nat_gain import views
from test_nat_gain import backbone, tokens
from v07 import V07
from v09 import V09, controller_partition


PARTITIONS = {
    'role': (2, [[0, 0, 0, 0], [1, 1, 1, 1]]),
    'parity': (2, [[0, 1, 0, 1], [0, 1, 0, 1]]),
    'cross': (2, [[0, 1, 0, 1], [1, 0, 1, 0]]),
    'head': (4, [[0, 1, 2, 3], [0, 1, 2, 3]]),
    'full': (8, [[0, 1, 2, 3], [4, 5, 6, 7]]),
}


def reference_arm(base, seed):
    arm = V07(base, 'fused', feature_dim=6, seed=seed, center=1., jitter=0., site='projected')
    rng = torch.Generator(device='cpu').manual_seed(seed)
    with torch.no_grad():
        arm.gate.weight.copy_(torch.randn((4, 6), generator=rng) * (.6 / math.sqrt(6)))
    return arm


@pytest.mark.parametrize('tying', PARTITIONS)
def test_partition_parameters_and_initial_prediction(tying):
    count, expected = PARTITIONS[tying]
    actual_count, partition = controller_partition(4, tying)
    assert actual_count == count
    assert partition.tolist() == expected

    base = backbone('gg')
    before = torch.random.get_rng_state()
    arm = V09(base, 6, seed=7, tying=tying)
    assert torch.equal(torch.random.get_rng_state(), before)
    small_count = {'role': 2, 'parity': 2, 'cross': 2, 'head': 2, 'full': 4}[tying]
    assert arm.controllers == small_count
    assert (arm.mode, arm.site, arm.credit) == ('fused', 'projected', 'native')
    assert arm.delta.shape == (3, 2 * base.dim)
    assert torch.equal(arm.delta, torch.ones_like(arm.delta))
    gain, gate = arm.optimizer_groups()
    assert (gain['name'], gate['name']) == ('gain', 'gate')
    assert gain['params'][0] is arm.delta
    params = [param for group in (gain, gate) for param in group['params']]
    assert {id(param) for param in params} == {id(param) for param in arm.parameters() if param.requires_grad}
    assert sum(param.numel() for param in params) == 6 * base.dim + 4 * small_count * (6 + 1)

    ref = reference_arm(base, 7)
    torch.testing.assert_close(arm.gate.weight, ref.gate.weight.repeat(small_count, 1), atol=0, rtol=0)
    torch.testing.assert_close(arm.gate.bias, ref.gate.bias.repeat(small_count), atol=0, rtol=0)
    x = tokens()[:, :8]
    ctx = arm.encode(x)
    raw, _ = views(ctx, 'prefix')
    expected = ref.predict(ctx, raw)
    actual = arm.predict(ctx, raw)
    assert actual['log_gate'] is None and actual['logits'].shape == (*x.shape, 1, base.vocab)
    assert actual['controller_probs'].requires_grad
    assert actual['controller_probs'].shape == (*x.shape, small_count, 4)
    expected_prob = expected['log_gate'].exp().unsqueeze(-2).expand_as(actual['controller_probs'])
    torch.testing.assert_close(actual['controller_probs'], expected_prob, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(actual['logits'], expected['logits'], atol=0, rtol=0)


@pytest.mark.parametrize('tying', PARTITIONS)
def test_controller_permutation_matches_per_head_mixtures(tying):
    arm = V09(backbone('gg'), 6, tying=tying)
    rng = torch.Generator().manual_seed(23)
    with torch.no_grad():
        arm.delta.copy_(torch.randn(arm.delta.shape, generator=rng))
    probabilities = torch.randn(2, 5, arm.controllers, 4, generator=rng).softmax(-1)
    swap = torch.arange(arm.controllers - 1, -1, -1)
    banks = arm._gains().reshape(4, 2, arm.model.heads, arm.model.head_dim)
    for permutation in (None, swap):
        source = range(arm.controllers) if permutation is None else permutation.tolist()
        expected = []
        for side, assignments in enumerate(arm.controller_index.tolist()):
            expected.append(torch.cat([probabilities[..., source[controller], :] @ banks[:, side, head]
                                       for head, controller in enumerate(assignments)], dim=-1))
        torch.testing.assert_close(arm.controller_gains(probabilities, permutation=permutation), tuple(expected))


@pytest.mark.parametrize('tying', PARTITIONS)
def test_tied_controllers_match_v07_logits_and_gradients(tying):
    base = backbone('fg', 'stack', 'g')
    arm, ref = V09(base, 6, seed=11, tying=tying), reference_arm(base, 11)
    with torch.no_grad():
        arm.delta.copy_(torch.linspace(-.4, 2., arm.delta.numel()).reshape_as(arm.delta))
        ref.delta.copy_(arm.delta)
    x = tokens()[:, :9]
    ctx = arm.encode(x)
    raw, _ = views(ctx, 'prefix')
    actual, expected = arm.predict(ctx, raw), ref.predict(ctx, raw)
    torch.testing.assert_close(actual['logits'], expected['logits'], atol=2e-6, rtol=1e-5)
    target = x.roll(-1, 1)
    valid = torch.arange(x.shape[1]).expand_as(x) % 3 != 0
    loss, _ = arm.objective(actual, target, valid)
    ref_loss, _ = ref.objective(expected, target, valid)
    torch.testing.assert_close(loss, ref_loss, atol=2e-6, rtol=1e-5)
    gain, weight, bias = torch.autograd.grad(loss, (arm.delta, arm.gate.weight, arm.gate.bias))
    ref_gain, ref_weight, ref_bias = torch.autograd.grad(ref_loss, (ref.delta, ref.gate.weight, ref.gate.bias))
    weight = weight.reshape(arm.controllers, 4, 6)
    bias = bias.reshape(arm.controllers, 4)
    torch.testing.assert_close((gain, weight.sum(0), bias.sum(0)), (ref_gain, ref_weight, ref_bias),
                               atol=2e-6, rtol=1e-5)
    if tying == 'role':
        assert (weight.abs().sum(dim=(1, 2)) > 0).all()
        assert not torch.allclose(weight[0], weight[1])


def test_role_top1_uses_one_causal_read_with_position_local_gates():
    arm = V09(backbone('gg'), 6)
    x = tokens()[:, :9]
    raw = torch.randn((*x.shape, 6), generator=torch.Generator().manual_seed(29))
    ctx = arm.encode(x)
    with torch.no_grad():
        arm.delta.copy_(torch.linspace(.2, 1.8, arm.delta.numel()).reshape_as(arm.delta))
        arm.gate.weight[4:].neg_()
        pred = arm.predict(ctx, raw)
    probabilities = pred['controller_probs']
    assert not torch.allclose(probabilities[..., 0, :], probabilities[..., 1, :])
    assert not torch.allclose(probabilities[:, 0], probabilities[:, -1])
    q_bank, k_bank = (arm._gains() - 1).chunk(2, dim=-1)
    expected_q = arm._rotary(arm._heads(arm._query(ctx.F, ctx.G) * (1 + probabilities[..., 0, :] @ q_bank)))
    expected_k = arm._rotary(arm._heads(arm._key(ctx.G) * (1 + probabilities[..., 1, :] @ k_bank)))
    layer = arm.model.layers[-1].attn
    with patch.object(layer.v_proj, 'forward', wraps=layer.v_proj.forward) as value, \
         patch.object(arm, '_finish', wraps=arm._finish) as finish, \
         patch('v06.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read:
        actual = arm.top1(ctx, raw)
    assert read.call_count == value.call_count == finish.call_count == 1
    assert read.call_args.kwargs['is_causal'] is True
    torch.testing.assert_close(read.call_args.args[:2], (expected_q, expected_k))
    torch.testing.assert_close(read.call_args.args[2], arm._value(ctx), atol=0, rtol=0)
    torch.testing.assert_close(actual, pred['logits'].squeeze(-2), atol=0, rtol=0)

    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % arm.model.vocab
    changed_raw = raw.clone()
    changed_raw[:, 5:] = -raw[:, 5:]
    other = arm.top1(arm.encode(changed), changed_raw)
    torch.testing.assert_close(other[:, :5], actual[:, :5], atol=2e-6, rtol=1e-5)
