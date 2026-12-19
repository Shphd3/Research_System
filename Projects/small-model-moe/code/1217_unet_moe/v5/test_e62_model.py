from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

# Tests use the sibling vendor directory when no earlier path provides A0.
sys.path.append(str(Path(__file__).resolve().parents[2] / 'narrow_residual_moe' / 'vendor'))
from moe_baseline.model import DenseAlignedMoE, MoeConfig

import e62_model as e62
from e40_recall import recall_read
from e53_match import soft_read


X = torch.tensor([[1, 3, 1, 3, 1, 5], [2, 6, 4, 6, 4, 1]])
ACTIVE = e62.RULES[1:]


@pytest.fixture
def config():
    return MoeConfig(vocab_size=19, hidden_size=16, intermediate_size=12, num_hidden_layers=3,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=4, max_position_embeddings=12,
                     num_experts=4, num_experts_per_tok=2, ce_chunk_tokens=4)


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def check_gradients(actual, expected):
    for (name, got), (ref_name, want) in zip(actual.named_parameters(), expected.named_parameters(), strict=True):
        assert name == ref_name and got.grad is not None and want.grad is not None
        torch.testing.assert_close(got.grad, want.grad, atol=2e-6, rtol=2e-5, msg=name)


def nonzero_gates(model):
    with torch.no_grad():
        for i, gate in enumerate(model.gates):
            gate.weight.copy_(torch.linspace(-.06, .09, gate.weight.numel()).view_as(gate.weight))
            gate.bias.copy_(torch.linspace(-.3, .4, gate.out_features) + .03 * i)


@pytest.mark.parametrize('rule', e62.RULES)
def test_native_start_state_and_load_mask(config, rule):
    native = DenseAlignedMoE(config)
    active = e62.RecallMoE(config)
    active.load_state_dict(native.state_dict(), strict=True)
    assert list(dict(active.named_parameters())) == list(dict(native.named_parameters()))
    old_optimizer = torch.optim.AdamW(native.parameters())
    old_optimizer.zero_grad()
    native(X, target_ids=X).lm_loss_sum.backward()
    # A native optimizer state can be restored before adding the adapter group.
    old_optimizer.step()
    active.load_state_dict(native.state_dict(), strict=True)
    restored_optimizer = torch.optim.AdamW(active.parameters())
    restored_optimizer.load_state_dict(deepcopy(old_optimizer.state_dict()))
    assert len(restored_optimizer.state) == len(tuple(active.parameters()))
    rng = torch.random.get_rng_state()
    active.enable_recall(rule)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert active.rule == rule and len(active.gates) == (0 if rule == 'standard' else config.num_hidden_layers)
    native_names = list(dict(native.named_parameters()))
    assert list(dict(active.named_parameters()))[:len(native_names)] == native_names
    for gate in active.gates:
        assert gate.weight.shape == (config.num_attention_heads, config.hidden_size + 1)
        assert all(p.dtype == torch.float32 and p.device == active.embed.weight.device and not p.any()
                   for p in gate.parameters())
    with pytest.raises(AssertionError, match='only be enabled once'):
        active.enable_recall(rule)
    clone = e62.RecallMoE(config)
    clone.enable_recall(rule)
    clone.load_state_dict(active.state_dict(), strict=True)
    targets = X.roll(-1, 1).clone()
    targets[:, 0] = -100
    mask = X.ne(3)
    native.begin_load_step()
    active.begin_load_step()
    with torch.no_grad():
        expected = native(X, target_ids=targets, target_mask=mask, return_logits=True)
        actual = active(X, target_ids=targets, target_mask=mask, return_logits=True)
    for name in ('logits', 'lm_loss_sum', 'lm_tokens'):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), atol=0, rtol=0)
    stats = active.end_load_step()
    assert stats == native.end_load_step()
    count = int((targets.ne(-100) & mask).sum())
    assert all(row['valid_tokens'] == count and row['assignments'] == 2 * count for row in stats.values())


@pytest.mark.parametrize('rule', ACTIVE)
@pytest.mark.parametrize('training', (False, True))
def test_expanded_head_reference_forward_and_backward(config, rule, training):
    active = e62.RecallMoE(config).train(training)
    active.enable_recall(rule)
    nonzero_gates(active)
    expected = deepcopy(active)
    with (patch.object(e62, 'soft_match', wraps=e62.soft_match) as matching,
          patch.object(torch, 'bmm', wraps=torch.bmm) as products,
          patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa):
        actual = active(X, return_logits=True).logits
    assert sdpa.call_count == config.num_hidden_layers
    assert all(call.kwargs['is_causal'] for call in sdpa.call_args_list)
    if rule == 'rec_match_half':
        matching.assert_not_called()
        products.assert_not_called()
    else:
        matching.assert_called_once()
        assert matching.call_args.args[1:] == (0, 'soft_detach')
        assert products.call_count == config.num_hidden_layers + 1
        for call in products.call_args_list[1:]:
            assert call.args[1].shape == (*X.shape, config.num_key_value_heads * config.head_dim)
            assert all(tensor.dtype == torch.float32 for tensor in call.args)

    native_sdpa = F.scaled_dot_product_attention

    def expanded_attention(attn, normalized, positions, gate, site, match, *, training):
        def read(q, k, v, **kwargs):
            attention = native_sdpa(q, k, v, **kwargs)
            if site == 'rec_match_half':
                recalled, valid, cue = match
                return recall_read(attention, v, normalized, gate, 'rec_match', recalled, valid,
                                   cue=cue, alpha_scale=1. if training else .5)
            return soft_read(attention, v, normalized, gate, site, match, training=training)

        with patch.object(F, 'scaled_dot_product_attention', side_effect=read):
            return attn(normalized, positions, None)

    with patch.object(e62, 'recall_attention', expanded_attention):
        reference = expected(X, return_logits=True).logits
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
    actual.square().sum().backward()
    reference.square().sum().backward()
    check_gradients(active, expected)
    assert all(gate.weight.grad.count_nonzero() and gate.bias.grad.count_nonzero() for gate in active.gates)
    changed = X.clone()
    changed[:, 4:] = (changed[:, 4:] + 3) % config.vocab_size
    with torch.no_grad():
        prefix = active(changed, return_logits=True).logits[:, :4]
    torch.testing.assert_close(prefix, actual[:, :4], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('rule', ACTIVE)
def test_checkpoint_gradients_and_load_collection(config, rule):
    eager = e62.RecallMoE(config)
    replay = e62.RecallMoE(replace(config, gradient_checkpointing=True))
    for model in (eager, replay):
        model.enable_recall(rule)
    nonzero_gates(eager)
    replay.load_state_dict(eager.state_dict(), strict=True)
    targets = X.roll(-1, 1).clone()
    targets[:, 0] = -100
    mask = X.ne(3)
    results, loads = [], []
    for model in (eager, replay):
        model.begin_load_step()
        with patch.object(e62, 'recall_attention', wraps=e62.recall_attention) as calls:
            result = model(X, target_ids=targets, target_mask=mask, return_logits=True)
            assert calls.call_count == config.num_hidden_layers
            result.lm_loss_sum.backward()
            assert calls.call_count == config.num_hidden_layers + (config.num_hidden_layers - 1 if model is replay else 0)
        results.append(result)
        loads.append(model.end_load_step())
    assert loads[0] == loads[1]
    count = int((targets.ne(-100) & mask).sum())
    assert all(row['valid_tokens'] == count and row['assignments'] == 2 * count for row in loads[1].values())
    for name in ('logits', 'lm_loss_sum', 'lm_tokens'):
        torch.testing.assert_close(getattr(results[0], name), getattr(results[1], name), atol=0, rtol=0)
    check_gradients(replay, eager)


@pytest.mark.parametrize('tied', (False, True))
def test_budget(config, tied):
    cfg = replace(config, tie_word_embeddings=tied)
    model = e62.RecallMoE(cfg)
    width, layers, heads = cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads
    vocab = cfg.vocab_size * width
    expert = 3 * width * cfg.intermediate_size
    shared = vocab * (1 if tied else 2) + width
    shared += layers * (2 * width + 2 * cfg.head_dim + 2 * (heads + cfg.num_key_value_heads) * cfg.head_dim * width)
    base = shared + layers * (cfg.num_experts * (width + expert))
    nominal = base - layers * (cfg.num_experts - cfg.num_experts_per_tok) * expert
    assert e62.parameter_budget(model) == dict(total=base, base=base, adapter=0, nominal_active=nominal)
    standard = e62.matrix_mac_budget(model, X.shape[1])
    model.enable_recall('sep_add')
    adapter = layers * heads * (width + 2)
    assert e62.parameter_budget(model) == dict(total=base + adapter, base=base, adapter=adapter,
                                             nominal_active=nominal + adapter)
    length = X.shape[1]
    budget = e62.matrix_mac_budget(model, length)
    assert budget['per_sequence']['extra_prefix_match'] == length ** 2 * width
    assert budget['per_sequence']['extra_recall_values'] == layers * length ** 2 * cfg.num_key_value_heads * cfg.head_dim
    assert budget['per_position']['extra_gate_projection'] == layers * heads * (width + 1)
    assert budget['per_sequence']['native_linear'] == standard['per_sequence']['native_linear']
    for key in ('extra_prefix_match', 'extra_recall_values', 'extra_gate_projection'):
        assert standard['per_sequence'][key] == 0
    with pytest.raises(ValueError, match='unsegmented'):
        model(X, segment_ids=torch.zeros_like(X))
    with pytest.raises(ValueError, match='exceeds recall context'):
        model(X.repeat(1, 3))
