from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from e1_model import E1, split_loss
from per_layer import PerLayer


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def base_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        return PerLayer(vocab=19, dim=16, heads=2, span=12, experts=4, hidden=20,
                        depth=3, balance='aux', rotary=True)


X = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 2, 8, 1, 0, 3]])


@pytest.mark.parametrize('mode', ('standard', 'continuous', 'split'))
@pytest.mark.parametrize('bf16', (False, True))
def test_initial_forward_and_base_gradients_match_native(mode, bf16):
    base = base_model()
    rng = torch.random.get_rng_state()
    model = E1(deepcopy(base), mode)
    torch.testing.assert_close(torch.random.get_rng_state(), rng, atol=0, rtol=0)
    context = torch.autocast('cpu', dtype=torch.bfloat16) if bf16 else nullcontext()
    with context:
        expected = base(X)
        actual = model(X)
        for key in ('logits', 'aux', 'loads'):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    for result in (expected, actual):
        (F.cross_entropy(result['logits'].float().flatten(0, 1), X.flatten()) + .1 * result['aux']).backward()
    for p, q in zip(model.base.parameters(), base.parameters(), strict=True):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
    adapters = [p for layer in range(base.depth) for p in model.adapter_parameters(layer)]
    if mode == 'split':
        assert actual['route_probs'].shape == (3, 2, 6, 4)
        torch.testing.assert_close(actual['route_probs'][0, 0, 0], torch.tensor([.55, .15, .15, .15]))
        assert all(p.grad is None for p in adapters)
    else:
        assert actual['route_probs'] is None
    if mode == 'continuous':
        assert all(a.A.grad is not None and a.A.grad.count_nonzero() for a in model.adapters)
        assert all(a.B.grad is not None and not a.B.grad.count_nonzero() for a in model.adapters)
    if mode == 'standard':
        assert not adapters


@torch.no_grad()
def brute_force(model, x, probe_layer, position, route):
    """Force one route in a full forward using the native layer and SDPA."""
    base = model.base
    trace = []
    h = base.tok_emb(x)
    phase = base._rope_cos[:x.shape[1]], base._rope_sin[:x.shape[1]]
    sdpa = F.scaled_dot_product_attention
    for index, (layer, adapter) in enumerate(zip(base.layers, model.adapters, strict=True)):
        normalized = layer.norm1(h)
        pick = adapter.log_gate(normalized).argmax(-1)
        if index == probe_layer:
            pick[:, position] = route
        trace.append(pick.clone())
        gain = (1. + adapter.bank()[pick]).reshape(*pick.shape, base.heads, base.head_dim).transpose(1, 2)

        def modulate(q, k, v, **kwargs):
            return sdpa(q * gain.to(q.dtype), k, v, **kwargs)

        with patch.object(F, 'scaled_dot_product_attention', side_effect=modulate):
            h = layer(h, 2, None, rotary=phase)[0]
    return base.lm_head(base.final_norm(h))[:, position], trace


def nonidentity_model():
    model = E1(base_model(), 'split').double()
    rng = torch.Generator().manual_seed(27)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.private.mul_(2.)
            adapter.gate.weight.copy_(.3 * torch.randn(adapter.gate.weight.shape, generator=rng))
            adapter.gate.bias.zero_()
    return model


@pytest.mark.parametrize('layer', (0, 1, 2))
def test_nonidentity_trials_match_full_single_site_forcing(layer):
    model = nonidentity_model()
    positions = torch.tensor([4, 0, 2])
    out = model(X, layer, positions)
    assert out['trial_logits'].shape == (2, 3, 4, 19)
    assert out['trial_log_gate'].shape == (2, 3, 4)
    expected = torch.stack([torch.stack([brute_force(model, X, layer, t, r)[0]
                                        for r in range(4)], dim=1)
                            for t in positions.tolist()], dim=1)
    torch.testing.assert_close(out['trial_logits'], expected, atol=1e-10, rtol=1e-10)
    assert (expected[:, 0, 0] - expected[:, 0, 1]).abs().max() > 1e-5
    indices = out['route_probs'][layer, :, positions].argmax(-1)
    scored = out['trial_logits'].gather(2, indices[..., None, None].expand(-1, -1, 1, 19)).squeeze(2)
    torch.testing.assert_close(scored, out['logits'][:, positions], atol=1e-10, rtol=1e-10)


def test_later_gate_can_change_at_the_forced_query():
    model = nonidentity_model()
    x = X[:1]
    position = 4
    # Set the next gate's decision boundary between the two post-intervention states.
    captured = []
    layer = model.base.layers[1]
    with torch.no_grad(), layer.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone())):
        brute_force(model, x, 0, position, 0)
        brute_force(model, x, 0, position, 1)
        a, b = (layer.norm1(h)[0, position].float() for h in captured)
        direction = b - a
        assert direction.norm() > 1e-5
        gate = model.adapters[1].gate
        gate.weight.zero_()
        gate.bias.fill_(-100.)
        gate.weight[1].copy_(direction)
        gate.bias[0] = 0.
        gate.bias[1] = -torch.dot(direction, (a + b) / 2)
    public, routes0 = brute_force(model, x, 0, position, 0)
    private, routes1 = brute_force(model, x, 0, position, 1)
    assert routes0[1][0, position] == 0 and routes1[1][0, position] == 1
    torch.testing.assert_close(routes0[1][:, :position], routes1[1][:, :position], atol=0, rtol=0)
    measured = model(x, 0, torch.tensor([position]))['trial_logits'][:, 0, :2]
    torch.testing.assert_close(measured, torch.stack((public, private), dim=1), atol=1e-10, rtol=1e-10)


def test_probe_causality_and_eval_skips_trials():
    model = nonidentity_model()
    positions = torch.tensor([1, 3])
    expected = model(X, 0, positions)
    changed = X.clone()
    changed[:, 4:] = (changed[:, 4:] + 7) % 19
    for x in (X[:, :4], changed):
        actual = model(x, 0, positions)
        for key in ('trial_logits', 'trial_log_gate'):
            torch.testing.assert_close(actual[key], expected[key], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(actual['logits'][:, :4], expected['logits'][:, :4], atol=1e-10, rtol=1e-10)
    assert 'trial_logits' not in model.eval()(X, 0, positions)


@pytest.mark.parametrize('bf16', (False, True))
def test_probe_loss_only_updates_selected_private_layer(bf16):
    model = E1(base_model(), 'split')
    context = torch.autocast('cpu', dtype=torch.bfloat16) if bf16 else nullcontext()
    with context:
        out = model(X, 1, torch.tensor([2, 4]))
        y = X[:, [3, 5]]
        objective, stats = split_loss(out, y, torch.ones_like(y, dtype=torch.bool))
    assert stats['admitted'].item() == 4
    objective.backward()
    for index in range(3):
        for p in model.adapter_parameters(index):
            assert (p.grad is not None) == (index == 1)
            if index == 1:
                assert torch.isfinite(p.grad).all() and p.grad.count_nonzero()
    assert all(p.grad is None for p in model.base.parameters())


def test_split_loss_has_analytic_responsibilities_and_full_denominator():
    gate = torch.tensor([[[.55, .20, .15, .10], [.97, .01, .01, .01], [.4, .2, .2, .2]]], dtype=torch.float64)
    gate = gate.log().requires_grad_()
    logits = torch.arange(24, dtype=torch.float64).reshape(1, 3, 4, 2).div(9)
    logits[0, 0, 1, 0] += 4.
    logits.requires_grad_()
    out = dict(trial_log_gate=gate.log_softmax(-1), trial_logits=logits)
    targets = torch.tensor([[0, 1, 0]])
    valid = torch.tensor([[True, True, False]])
    loss, stats = split_loss(out, targets, valid)
    p = gate.detach().softmax(-1)
    word_probs = logits.detach().softmax(-1)
    selected = word_probs.gather(-1, targets[..., None, None].expand(-1, -1, 4, 1)).squeeze(-1)
    mass = p * selected
    posterior = mass / mass.sum(-1, keepdim=True)
    assert stats['admitted'] == 1 and stats['supervised'] == 2
    torch.testing.assert_close(loss, -mass[0, 0].sum().log() / 2)
    torch.testing.assert_close(stats['mean_posterior_public'], posterior[0, :2, 0].mean())
    loss.backward()
    torch.testing.assert_close(gate.grad[0, 0], (p - posterior)[0, 0] / 2)
    target = F.one_hot(targets[0, 0], 2)
    torch.testing.assert_close(logits.grad[0, 0], posterior[0, 0, :, None] * (word_probs[0, 0] - target) / 2)
    assert not gate.grad[:, 1:].any() and not logits.grad[:, 1:].any()
    for keep, cut in ((valid, .5), (torch.zeros_like(valid), .95)):
        empty, result = split_loss(out, targets, keep, cut=cut)
        assert empty == 0 and result['admitted'] == 0


@pytest.mark.parametrize('public', (.55, .70))
def test_advantage_regression_keeps_exact_k_gradient_and_predicts_paired_gain(public):
    private = (1. - public) / 3
    scale = .7
    prior = torch.tensor([[[public, private, private, private], [.97, .01, .01, .01],
                           [public, private, private, private]]], dtype=torch.float64)
    gate = prior.log().requires_grad_()
    logits = torch.tensor([[[[0., 0.], [2., 0.], [-2., 0.], [0., 0.]],
                            [[0., 0.], [4., 0.], [3., 0.], [2., 0.]],
                            [[1., 0.], [-1., 0.], [3., 0.], [2., 0.]]]], dtype=torch.float64,
                          requires_grad=True)
    out = dict(trial_log_gate=gate.log_softmax(-1), trial_logits=logits)
    target = torch.zeros((1, 3), dtype=torch.long)
    keep = torch.tensor([[True, True, False]])
    original, original_stats = split_loss(out, target, keep)
    new, stats = split_loss(out, target, keep, advantage_scale=scale, public=public)
    old_k, = torch.autograd.grad(original, logits, retain_graph=True)
    new_k, new_gate = torch.autograd.grad(new, (logits, gate))
    torch.testing.assert_close(new_k, old_k, atol=0., rtol=0.)
    torch.testing.assert_close(stats['probe_nll'], original, atol=0., rtol=0.)
    assert stats['admitted'] == original_stats['admitted'] == 1 and stats['supervised'] == 2
    log_y = logits.detach().log_softmax(-1)[..., 0]
    gain = log_y - log_y[..., :1]
    expected = -gain[0, 0, 1:] / 6
    torch.testing.assert_close(new_gate[0, 0, 1:], expected, atol=1e-15, rtol=0.)
    torch.testing.assert_close(new_gate[0, 0, 0], -expected.sum(), atol=1e-15, rtol=0.)
    assert not new_gate[:, 1:].any()
    torch.testing.assert_close(stats['advantage_raw'], gain[0, 0, 1:].square().mean() / (4 * scale))
    torch.testing.assert_close(stats['oracle_gain'], gain[0, :2].amax(-1).mean())
    torch.testing.assert_close(stats['forced_private_gain'], gain[0, :2, 1:].mean())
    torch.testing.assert_close(stats['uniform_gain'], (gain[0, :2].exp().mean(-1)).log().mean())
    assert stats['factual_gain'] == 0 and stats['any_private_win'] == 1
    for mask, cut in ((keep, .1), (torch.zeros_like(keep), .95)):
        loss, diagnostics = split_loss(out, target, mask, cut=cut, advantage_scale=scale, public=public)
        assert loss == diagnostics['advantage_raw'] == diagnostics['probe_nll'] == 0.
        if mask.any():
            torch.testing.assert_close(diagnostics['oracle_gain'], stats['oracle_gain'])
        else:
            assert diagnostics['oracle_gain'] == diagnostics['prediction_mse'] == 0.


@pytest.mark.parametrize('path_grad', ('selected', 'ste'))
@pytest.mark.parametrize('bf16', (False, True))
def test_factual_path_preserves_hard_forward_probe_and_base_gradient(path_grad, bf16):
    model = E1(base_model(), 'split')
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 2.
    reference = deepcopy(model)
    positions = torch.tensor([2, 4])
    context = torch.autocast('cpu', dtype=torch.bfloat16) if bf16 else nullcontext()
    with context:
        original = reference(X, 1, positions)
        actual = model(X, 1, positions, path_grad=path_grad)
    for key in original:
        torch.testing.assert_close(actual[key], original[key], atol=0., rtol=0.)
    assert not actual['route_probs'].requires_grad
    for out in (original, actual):
        ce = F.cross_entropy(out['logits'].float().flatten(0, 1), X.flatten())
        (ce + .01 * out['aux']).backward()
    for a, b in zip(model.base.parameters(), reference.base.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=0., rtol=0.)
    for adapter in model.adapters:
        assert adapter.private.grad[0].abs().max() > 0
        assert not adapter.private.grad[1:].any()
        assert (adapter.gate.bias.grad is not None) == (path_grad == 'ste')
        if path_grad == 'ste':
            assert adapter.gate.bias.grad.abs().max() > 0
    model.eval()
    assert 'factual_counts' not in model(X, path_grad=path_grad)


def test_factual_cut_protects_private_and_ste_gradients_per_position():
    adapter = E1(base_model(), 'split').adapters[0]
    features = torch.zeros(1, 2, adapter.private.shape[-1], requires_grad=True)
    with torch.no_grad():
        features[0, 0, 0] = 8.
        adapter.gate.weight[0, 0] = 1.
        adapter.gate.bias[1] = 1.
    delta, probabilities, counts = adapter.select_with_grad(features, 'ste', .95)
    expected, _ = adapter.select(features)
    torch.testing.assert_close(delta, expected, atol=0., rtol=0.)
    assert counts.tolist() == [1, 1] and probabilities[0, 0, 0] >= .95
    bank, gate = torch.autograd.grad(delta[:, :1].sum(), (adapter.private, adapter.gate.bias), retain_graph=True)
    assert not bank.any() and not gate.any()
    delta.sum().backward()
    assert adapter.private.grad[0].eq(1.).all() and not adapter.private.grad[1:].any()
    assert adapter.gate.bias.grad.abs().max() > 0 and features.grad is None


def test_advantage_threshold_uses_existing_public_first_gate():
    model = E1(base_model(), 'split', public=.55)
    adapter = model.adapters[0]
    features = torch.zeros(1, 2, model.base.dim)
    with torch.no_grad():
        adapter.gate.bias[1] = adapter.gate.bias[0]
        assert (adapter.select(features)[1].argmax(-1) == 0).all()
        adapter.gate.bias[1] += .125
        assert (adapter.select(features)[1].argmax(-1) == 1).all()
