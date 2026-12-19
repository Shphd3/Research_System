import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e1_model import E1, SCORE_GATES
from e53_match import soft_match
from e60_keys import steer_query
from e64_score import score_attention, score_prior
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


def test_prior_shift_spread_and_absolute_offsets():
    p = torch.tensor([[[1., 0., 0., 0., 0.], [.25, .5, 0., 0., 0.]]])
    positions = torch.tensor([3, 4])
    local = score_prior(p, 'score_local', positions)
    spread = score_prior(p, 'score_spread', positions)
    previous = score_prior(p, 'score_prev', positions)
    torch.testing.assert_close(local, torch.tensor([[[0., math.log(4), 0., 0., 0.],
                                                     [0., .25 * math.log(5), .5 * math.log(5), 0., 0.]]]))
    torch.testing.assert_close(previous[..., :-1], local[..., 1:])
    torch.testing.assert_close(spread[:, 0], local[:, 0])
    assert (spread[:, 1, 1:3] > local[:, 1, 1:3]).all()
    torch.testing.assert_close(spread[:, 1, 1:3], torch.tensor([[math.log(2), math.log(3)]]))


@pytest.mark.parametrize('rule', SCORE_GATES)
@pytest.mark.parametrize('training', (False, True))
def test_mask_and_read_match_explicit_scores(rule, training):
    rng = torch.Generator().manual_seed(64)
    q, k, v = [torch.randn(1, 2, 4, 2, generator=rng).requires_grad_() for _ in range(3)]
    normalized = torch.randn(1, 4, 2, generator=rng).requires_grad_()
    p = torch.tensor([[[0., 0., 0., 0.], [1., 0., 0., 0.], [.4, .2, 0., 0.], [.2, .1, .4, 0.]]])
    cue = torch.tensor([[0., 0., .2, -.1]])
    match = p, p.sum(-1), cue
    gate = torch.nn.Linear(3, 2)
    with torch.no_grad():
        gate.weight.fill_(.1)
        gate.bias.copy_(torch.tensor([.35, -.2]))
    with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
        got = score_attention(q, k, v, normalized, gate, rule, match, training=training)
    sdpa.assert_called_once()
    call = sdpa.call_args
    mask = call.kwargs['attn_mask']
    assert not call.kwargs['is_causal'] and mask.requires_grad and mask.dtype == torch.float32
    assert mask.shape == (1, 2, 4, 4) and call.args[1] is k and call.args[2] is v
    causal = torch.ones(4, 4, dtype=torch.bool).tril()
    assert torch.isneginf(mask[..., ~causal]).all()
    if rule == 'score_gram':
        corrected = steer_query(q, k, normalized, gate, 'pull_key', match, training=training)
        torch.testing.assert_close(call.args[0], corrected, atol=0., rtol=0.)
        assert not mask[..., causal].any()
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(corrected, k, v, is_causal=True)
    else:
        assert call.args[0] is q
        rows = []
        for t in range(4):
            x = normalized[:, t].detach()
            features = torch.cat((x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt(),
                                  cue[:, t:t + 1] * math.sqrt(2)), dim=-1)
            gain = (1. if training else .5) * gate(features).tanh().unsqueeze(-1)
            source = p[:, t, :t + 1] if rule == 'score_prev' else F.pad(p[:, t, :t], (1, 0))
            prior = (t * source).log1p() if rule == 'score_spread' else math.log(t + 1) * source
            expected_bias = gain * prior.unsqueeze(1)
            torch.testing.assert_close(mask[:, :, t, :t + 1], expected_bias)
            scores = (q[:, :, t:t + 1] @ k[:, :, :t + 1].transpose(-1, -2)) / math.sqrt(2)
            rows.append((scores + expected_bias.unsqueeze(-2)).softmax(-1) @ v[:, :, :t + 1])
        expected = torch.cat(rows, dim=-2)
    torch.testing.assert_close(got, expected)
    actual_grads = torch.autograd.grad(got.square().sum(), (q, k, v, gate.weight, gate.bias, normalized),
                                       allow_unused=True)
    expected_grads = torch.autograd.grad(expected.square().sum(), (q, k, v, gate.weight, gate.bias))
    assert actual_grads[-1] is None
    for actual, want in zip(actual_grads[:-1], expected_grads, strict=True):
        assert actual.isfinite().all() and actual.count_nonzero()
        torch.testing.assert_close(actual, want, atol=2e-6, rtol=2e-5)
    for past in (1, 2, 3):
        cached = p[:, past:past + 1, :past + 1], match[1][:, past:past + 1], cue[:, past:past + 1]
        read = score_attention(q[:, :, past:past + 1], k[:, :, :past + 1], v[:, :, :past + 1],
                               normalized[:, past:past + 1], gate, rule, cached, training=training)
        torch.testing.assert_close(read, got[:, :, past:past + 1])


@pytest.mark.parametrize('rule', SCORE_GATES)
@pytest.mark.parametrize('dtype', (torch.bfloat16, torch.float64))
def test_zero_bias_preserves_native_math_dtype_and_gradients(rule, dtype):
    rng = torch.Generator().manual_seed(640)
    # Generate in double so an accidental FP32 query round trip is observable.
    q, k, v = [torch.randn(2, 2, 7, 4, dtype=torch.float64, generator=rng).to(dtype).requires_grad_()
               for _ in range(3)]
    normalized = torch.randn(2, 7, 8, generator=rng)
    match = soft_match(normalized, 0, 'soft_detach')
    gate = torch.nn.Linear(9, 2)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
            actual = score_attention(q, k, v, normalized, gate, rule, match, training=False)
    sdpa.assert_called_once()
    call = sdpa.call_args
    mask = call.kwargs['attn_mask']
    assert actual.dtype == mask.dtype == dtype
    assert call.args[1] is k and call.args[2] is v
    torch.testing.assert_close(call.args[0], q, atol=0., rtol=0.)
    assert mask.shape == (2, 2, 7, 7) and mask.requires_grad and not call.kwargs['is_causal']
    visible = torch.ones(7, 7, dtype=torch.bool).tril()
    assert torch.isneginf(mask[..., ~visible]).all() and not mask[..., visible].any()
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    grads = torch.autograd.grad(actual.double().square().sum(), (q, k, v, gate.weight, gate.bias, mask))
    assert all(grad.isfinite().all() and grad.count_nonzero() for grad in grads)
    assert not grads[-1][..., ~visible].any()


@pytest.mark.parametrize('rule', SCORE_GATES)
def test_model_config_zero_start_gradients_and_cache(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(ffn_execution=None), dict(gate_signal='constant'),
                    dict(ffn_write='native')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    model = train.build_model(base, cfg)
    native = E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(model) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    settings = train.reuse_gate_settings(cfg)
    assert settings['sdpa_backend'] == 'math' and settings['match_rule'] == 'soft_detach' and settings['detach_match']
    assert settings['source_offset'] == int(rule != 'score_prev')
    assert (settings['train_strength'], settings['eval_strength']) == (1., .5)
    assert 'dense score intermediates' in train.selected_ffn_budget(cfg)
    assert len(train.ffn_execution_settings(cfg)['dispatch']) == 1
    assert all(not parameter.any() for parameter in model.adapters.parameters())
    baseline = native(X)['logits']
    zero = model.eval()(X)['logits']
    torch.testing.assert_close(zero, baseline, atol=2e-6, rtol=2e-5)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        with sdpa_kernel(SDPBackend.MATH):
            native_bf16 = native(X)['logits']
        score_bf16 = model(X)['logits']
    assert score_bf16.dtype == native_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(score_bf16, native_bf16, atol=0., rtol=0.)
    loss = model.train()(X)['logits'].square().mean()
    loss.backward()
    assert all(parameter.grad.isfinite().all() and parameter.grad.count_nonzero()
               for parameter in model.adapters.parameters())
    with torch.no_grad():
        model.eval()
        for gate in model.adapters:
            gate.weight.fill_(.025)
            gate.bias.copy_(torch.tensor([.35, -.3]))
        with (patch.object(sparse, 'soft_match', wraps=soft_match) as matching,
              patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa,
              patch.object(sparse, 'soft_read', side_effect=AssertionError('Extra value read'))):
            full = sparse.forward(model, X, cache=(), trace=True)
        matching.assert_called_once()
        assert matching.call_args.args[1:] == (0, 'soft_detach')
        assert sdpa.call_count == base.depth
        assert (full['dispatch_counts'].sum(-1) == 2 * X.numel()).all()
        assert not torch.equal(full['logits'], zero)
        changed = X.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % base.vocab
        torch.testing.assert_close(model(changed)['logits'][:, :3], full['logits'][:, :3], atol=2e-6, rtol=2e-5)
        pieces = [sparse.forward(model, X[:, :2], cache=(), trace=True)]
        for t in range(2, X.shape[1]):
            pieces.append(sparse.forward(model, X[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
            torch.testing.assert_close(pieces[-1]['cache'].tokens, X[:, :t + 1])
        torch.testing.assert_close(torch.cat([piece['logits'] for piece in pieces], dim=1), full['logits'],
                                   atol=2e-6, rtol=2e-5)
