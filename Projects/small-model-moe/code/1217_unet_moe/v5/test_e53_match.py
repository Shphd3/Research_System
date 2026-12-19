import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from e1_model import E1, SOFT_READ_GATES
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e53_match import soft_match, soft_read
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


def hand_row(z, t, rule):
    left = torch.stack([z[t - 1].dot(z[j - 1]) if j and rule != 'soft_plain' else z.new_zeros(())
                        for j in range(t)]) if t else z.new_empty(0)
    scores = 16. * (z[:t] @ z[t]) + 4. * left - 11.
    p = torch.cat((scores, z.new_zeros(1))).softmax(0)[:-1]
    return p, p.sum(), z.new_zeros(()) if rule == 'soft_blind' else (p * left).sum()


@pytest.mark.parametrize('rule', SOFT_READ_GATES)
def test_match_and_nonzero_read_against_tokenwise_calculation(rule):
    embeddings = torch.tensor([[[1., 0.], [0., 1.], [.8, .6], [.6, .8]]], requires_grad=True)
    attention = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4, 1) / 8
    values = (2. * attention + .3).requires_grad_()
    normalized = torch.tensor([[[1., 2.], [2., -1.], [-1., .5], [.5, 1.]]], requires_grad=True)
    gate = torch.nn.Linear(3, 2)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[.3, -.1, .4], [.2, .1, -.5]]))
        gate.bias.copy_(torch.tensor([.4, -.2]))
    match = soft_match(embeddings, 0, rule)
    probabilities, mass, cue = match
    z = embeddings[0].detach()
    z = z / z.norm(dim=-1, keepdim=True)
    expected = []
    for t in range(z.shape[0]):
        p, m, c = hand_row(z, t, rule)
        torch.testing.assert_close(probabilities[0, t, :t], p)
        assert not probabilities[0, t, t:].any()
        torch.testing.assert_close(mass[0, t], m)
        torch.testing.assert_close(cue[0, t], c)
        feature = normalized[0, t].detach()
        feature = feature / (feature.square().mean() + 1e-6).sqrt()
        features = torch.cat((feature, c.reshape(1) * math.sqrt(feature.numel())))
        if rule == 'soft_bias':
            features = torch.zeros_like(features)
        offset = 0 if rule == 'soft_align' else 1
        recalled = (p[None, :, None] * values[0, :, offset:t + offset]).sum(1)
        correction = recalled - m * attention[0, :, t]
        expected.append((attention[0, :, t], gate(features).tanh().unsqueeze(-1) * correction))
    assert mass[0, 0] == cue[0, 0] == cue[0, 1] == 0
    assert (mass[0, 1:] > 0).all() and (mass[0, 1:] < 1).all()
    assert probabilities[0, 2, 0] > 0.5  # Similar embeddings with distinct vectors.
    if rule not in ('soft_plain', 'soft_blind'):
        assert cue[0, 3] > 0
    for training in (True, False):
        scale = .5 if training or rule == 'soft_full' else .25
        actual = soft_read(attention, values, normalized, gate, rule, match, training=training)
        reference = torch.stack([read + scale * change for read, change in expected], dim=1).unsqueeze(0)
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(actual[:, :, 0], attention[:, :, 0], rtol=0, atol=0)
    d_emb, d_v, d_norm, d_weight, d_bias = torch.autograd.grad(
        actual.sum(), (embeddings, values, normalized, gate.weight, gate.bias), allow_unused=True)
    assert d_norm is None and d_v.count_nonzero() and d_bias.count_nonzero()
    assert bool(d_weight.count_nonzero()) == (rule != 'soft_bias')
    if rule in ('soft_plain', 'soft_blind', 'soft_bias'):
        assert not d_weight[:, -1].any()
    else:
        assert d_weight[:, -1].count_nonzero()
    if rule == 'soft_detach':
        assert d_emb is None
    else:
        assert d_emb.isfinite().all() and d_emb.count_nonzero()
    endpoint = -1 if rule == 'soft_align' else 0
    assert not d_v[:, :, endpoint].any()


@pytest.mark.parametrize('rule', SOFT_READ_GATES)
@torch.no_grad()
def test_config_equal_budget_and_exact_zero_start(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                    dict(gate_signal=None), dict(ffn_write='native'),
                    dict(router_credit='lm', mix_credit='first_tail', mix_extra=.3)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    active = train.build_model(base, cfg).eval()
    native = E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(active)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] == base.depth * base.heads * (base.dim + 2)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate='rec_match_half')
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 1
    assert train.reuse_gate_settings(cfg)['eval_strength'] == (.5 if rule == 'soft_full' else .25)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(sparse.forward(active, X, trace=True), sparse.forward(native, X, trace=True))


@pytest.mark.parametrize('rule', SOFT_READ_GATES)
@torch.no_grad()
def test_shared_match_native_dispatch_and_causal_cached_decode(rule):
    model = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    for gate in model.adapters:
        gate.weight.fill_(.02)
        gate.weight[:, -1].fill_(.23)
        gate.bias.fill_(.37)
    with (patch.object(sparse, 'recall_positions', side_effect=AssertionError('exact matching called')),
          patch.object(sparse, 'recall_left_cue', side_effect=AssertionError('exact cue called')),
          patch.object(sparse, 'soft_match', wraps=soft_match) as matching,
          patch.object(sparse, 'soft_read', wraps=soft_read) as reads,
          patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa):
        full = sparse.forward(model, X, trace=True)
        matching.assert_called_once()
        assert reads.call_count == sdpa.call_count == model.base.depth
        shared = reads.call_args_list[0].args[5]
        assert all(call.args[5] is shared for call in reads.call_args_list)
        pieces = [sparse.forward(model, X[:, :1], cache=(), trace=True)]
        for t in range(1, X.shape[1]):
            pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
            train.verify_tree(pieces[-1]['cache'].tokens, X[:, :t + 1])
        changed = X.clone()
        changed[:, 3:] = (changed[:, 3:] + 3) % model.base.vocab
        future = sparse.forward(model, changed, trace=True)
    counts = full['dispatch_counts']
    assert counts.shape == (model.base.depth, 1, model.base.experts)
    assert counts.sum(-1).eq(2 * X.numel()).all()
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(torch.cat([piece[key] for piece in pieces], dim=axis), full[key],
                                   atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(future[key].narrow(axis, 0, 3), full[key].narrow(axis, 0, 3),
                                   atol=2e-6, rtol=2e-5)
    embeddings = model.base.tok_emb(X)
    p, m, c = soft_match(embeddings, 0, rule)
    bmm = torch.bmm
    for t in range(1, X.shape[1]):
        with patch.object(torch, 'bmm', wraps=bmm) as product:
            decode = soft_match(embeddings[:, :t + 1], t, rule)
        product.assert_called_once()
        assert product.call_args.args[0].shape[1] == (1 if rule == 'soft_plain' else 2)
        for got, expected in zip(decode, (p[:, t:t + 1, :t + 1], m[:, t:t + 1], c[:, t:t + 1]), strict=True):
            torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-5)
