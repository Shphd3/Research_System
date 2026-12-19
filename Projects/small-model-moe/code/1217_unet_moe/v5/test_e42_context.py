import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e40_recall import recall_left_cue, recall_positions, recall_read
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe


TOKENS = torch.tensor([[9, 4, 8, 9, 4, 7, 4, 4], [4, 4, 4, 4, 4, 4, 4, 4]])
FIRST_ROW_CUES = {
    'rec_match': [4],
    'rec_placebo': [7],
    'rec_present': [4, 6, 7],
}


@pytest.mark.parametrize('rule', model.CONTEXT_READ_GATES)
def test_left_cue_prefix_boundaries_and_incremental_indices(rule):
    expected = torch.zeros_like(TOKENS, dtype=torch.bool)
    expected[0, FIRST_ROW_CUES[rule]] = True
    expected[1, 2:] = True
    for end in range(1, TOKENS.shape[1] + 1):
        prefix = TOKENS[:, :end]
        for past in (0, end - 1):
            positions, valid = recall_positions(prefix, past, rule)
            train.verify_tree(recall_left_cue(prefix, past, positions, valid, rule), expected[:, past:end])


@pytest.mark.parametrize('rule', model.CONTEXT_READ_GATES)
def test_read_formula_cue_gradient_and_zero_column_recovery(rule):
    attention = torch.arange(32, dtype=torch.float32).reshape(1, 2, 8, 2) / 32
    values = attention + 2.
    normalized = torch.ones(1, 8, 4)
    old_gate, gate = torch.nn.Linear(4, 2), torch.nn.Linear(5, 2)
    with torch.no_grad():
        old_gate.weight.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4) / 32)
        old_gate.bias.copy_(torch.tensor([.15, -.35]))
        gate.weight[:, :-1].copy_(old_gate.weight)
        gate.weight[:, -1].copy_(torch.tensor([.2, -.3]))
        gate.bias.copy_(old_gate.bias)
    prefix = TOKENS[:1]
    positions, valid = recall_positions(prefix, 0, rule)
    cue = recall_left_cue(prefix, 0, positions, valid, rule)
    features = normalized / (1. + 1e-6) ** .5
    features = torch.cat((features, cue.unsqueeze(-1).float() * math.sqrt(normalized.shape[-1])), dim=-1)
    alpha = (.5 * F.linear(features, gate.weight, gate.bias).tanh() * valid.unsqueeze(-1)).transpose(1, 2)
    recalled = values[:, :, positions[0], :]
    expected = attention + alpha.unsqueeze(-1) * (recalled - attention)
    actual = recall_read(attention, values, normalized, gate, rule, positions, valid, cue=cue)
    torch.testing.assert_close(actual, expected)
    grad, = torch.autograd.grad(actual.sum(), gate.weight)
    assert (grad[:, -1] > 0.).all()
    with torch.no_grad():
        gate.weight[:, -1].zero_()
        actual = recall_read(attention, values, normalized, gate, rule, positions, valid, cue=cue)
        old = recall_read(attention, values, normalized, old_gate, 'rec_head', positions, valid)
        train.verify_tree(actual, old)


@pytest.mark.parametrize('rule', model.CONTEXT_READ_GATES)
@torch.no_grad()
def test_selected_config_initial_identity_and_cached_read(rule):
    cfg = dict(recipe(rule, None), ffn_execution='selected')
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None), dict(gate_signal=None),
                    dict(router_credit='lm', mix_credit='first_tail', mix_extra=.3)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    active = train.build_model(base, cfg).eval()
    native = model.E1(base, 'standard', ffn_execution='selected').eval()
    assert rule in model.ALL_READ_GATES and rule not in model.RECALL_READ_GATES
    assert rule in model.ALL_RECALL_GATES and rule not in model.RECALL_GATES
    assert active.adapters[0].weight.shape == (base.heads, base.dim + 1)
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(sparse.forward(active, TOKENS, trace=True), sparse.forward(native, TOKENS, trace=True))
    for gate in active.adapters:
        gate.weight[:, -1].fill_(.125)
        gate.bias.copy_(torch.tensor([.1, -.1]))
    with patch.object(sparse, 'recall_left_cue', wraps=recall_left_cue) as compute_cue:
        full = sparse.forward(active, TOKENS, trace=True)
    compute_cue.assert_called_once()
    cache, parts = (), []
    for pos in range(TOKENS.shape[1]):
        part = sparse.forward(active, TOKENS[:, pos:pos + 1], cache=cache, trace=True)
        cache = part['cache']
        train.verify_tree(cache.tokens, TOKENS[:, :pos + 1])
        parts.append(part)
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        torch.testing.assert_close(torch.cat([part[key] for part in parts], dim=axis), full[key],
                                   atol=2e-6, rtol=2e-5)
