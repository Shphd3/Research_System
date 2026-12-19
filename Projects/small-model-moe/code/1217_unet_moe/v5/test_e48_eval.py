from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
import e46_eval as e46
from e40_recall import recall_left_cue, recall_positions
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e42_context import TOKENS


RULE = 'rec_match_half'


def config(rule):
    return dict(recipe(rule, None), ffn_execution='selected')


def nonzero_pair():
    match = train.build_model(base_model(), config('rec_match'))
    half = train.build_model(base_model(), config(RULE))
    with torch.no_grad():
        for gate in match.adapters:
            gate.weight[0, 0] = .125
            gate.weight[:, -1].copy_(torch.tensor([.35, -.25]))
            gate.bias.copy_(torch.tensor([.4, -.3]))
    half.load_state_dict(match.state_dict(), strict=True)
    return match, half


@torch.no_grad()
def test_config_budget_and_zero_gate():
    cfg = config(RULE)
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None), dict(gate_signal=None)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    assert RULE in model.ALL_READ_GATES and RULE not in model.CONTEXT_READ_GATES
    assert RULE in model.ALL_RECALL_GATES and RULE not in model.RECALL_GATES
    base = base_model()
    active = train.build_model(base, cfg).eval()
    native = model.E1(base, 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert active.adapters[0].weight.shape == (base.heads, base.dim + 1)
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate=RULE)
    assert train.ffn_execution_settings(cfg) == train.ffn_execution_settings(config('rec_match'))
    budget = train.selected_ffn_budget(cfg)
    assert budget == train.selected_ffn_budget(config('rec_match'))
    assert 'one additional input weight per head' in budget
    settings = train.reuse_gate_settings(cfg)
    assert settings['site'] == settings['signal']['signal'] == RULE
    assert '0.5 in FP32' in settings['definition']
    with torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(active(TOKENS), native(TOKENS))


def test_cue_matches_left_neighbor_at_prefix_and_decode_boundaries():
    expected = torch.zeros_like(TOKENS, dtype=torch.bool)
    expected[0, 4] = True
    expected[1, 2:] = True
    for stop in range(1, TOKENS.shape[1] + 1):
        prefix = TOKENS[:, :stop]
        for past in (0, stop - 1):
            positions, valid = recall_positions(prefix, past, RULE)
            train.verify_tree((positions, valid), recall_positions(prefix, past, 'rec_match'))
            train.verify_tree(recall_left_cue(prefix, past, positions, valid, RULE), expected[:, past:stop])


@pytest.mark.parametrize('bf16', (False, True))
def test_training_matches_rec_match_outputs_and_parameter_gradients(bf16):
    match, half = nonzero_pair()
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected, actual = match(TOKENS), half(TOKENS)
    train.verify_tree(actual, expected)
    targets = TOKENS.roll(-1, 1).flatten()
    gradients = []
    for active, out in ((match, expected), (half, actual)):
        loss = F.cross_entropy(out['logits'].float().flatten(0, 1), targets) + train.BALANCE * out['aux']
        names, params = zip(*active.named_parameters(), strict=True)
        gradients.append(dict(zip(names, torch.autograd.grad(loss, params), strict=True)))
    train.verify_tree(*gradients)
    assert all(gradients[1][f'adapters.{i}.weight'][:, -1].count_nonzero() for i in range(half.base.depth))


@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_eval_matches_patched_rec_match_for_full_prefill_and_decode(bf16):
    match, half = nonzero_pair()
    match.eval()
    half.eval()

    def cached(active):
        part = sparse.forward(active, TOKENS[:, :2], cache=(), trace=True)
        train.verify_tree(part['cache'].tokens, TOKENS[:, :2])
        parts = [part]
        for pos in range(2, TOKENS.shape[1]):
            part = sparse.forward(active, TOKENS[:, pos:pos + 1], cache=part['cache'], trace=True)
            train.verify_tree(part['cache'].tokens, TOKENS[:, :pos + 1])
            parts.append(part)
        return parts

    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        unscaled = match(TOKENS)['logits']
        with e46.half_read():
            expected = sparse.forward(match, TOKENS, trace=True)
            expected_parts = cached(match)
        with (patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa,
              patch.object(sparse, 'recall_left_cue', wraps=sparse.recall_left_cue) as cue):
            full = sparse.forward(half, TOKENS, trace=True)
        actual_parts = cached(half)
        changed = TOKENS.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % half.base.vocab
        future = half(changed)['logits']
    assert sdpa.call_count == half.base.depth
    cue.assert_called_once()
    assert full['dispatch_counts'].shape == (half.base.depth, 1, half.base.experts)
    assert full['dispatch_counts'].sum(-1).eq(2 * TOKENS.numel()).all()
    train.verify_tree(full, expected)
    train.verify_tree(actual_parts, expected_parts)
    train.verify_tree(future[:, :5], full['logits'][:, :5])
    assert not torch.equal(full['logits'], unscaled)
    if not bf16:
        for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
            joined = torch.cat([part[key] for part in actual_parts], dim=axis)
            torch.testing.assert_close(joined, full[key], atol=2e-6, rtol=2e-5)
