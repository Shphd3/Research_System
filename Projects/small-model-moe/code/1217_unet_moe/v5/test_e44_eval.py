import pytest
import torch
from torch.nn import functional as F

import e1_model as model
import e1_report as report
import e1_train as train
import e32_sparse as sparse
import e43_eval as e43
import e44_eval as e44
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e43_eval import TOKENS


def config(rule):
    return dict(recipe(rule, None), ffn_execution='selected')


def nonzero_head():
    active = train.build_model(base_model(), config('rec_head'))
    with torch.no_grad():
        for gate in active.adapters:
            gate.weight[0, 0] = .125
            gate.bias.copy_(torch.tensor([.4, -.3]))
    return active


@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_config_and_zero_gate(bf16):
    cfg = config('rec_half')
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None), dict(gate_signal=None)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    assert 'rec_half' in model.ALL_READ_GATES and 'rec_half' in model.ALL_RECALL_GATES
    assert all('rec_half' not in gates for gates in (model.RECALL_READ_GATES, model.CONTEXT_READ_GATES, model.RECALL_GATES))
    active = train.build_model(base_model(), cfg).eval()
    native = model.E1(base_model(), 'standard', ffn_execution='selected').eval()
    arch = {key: getattr(active.base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert active.adapters[0].weight.shape == (arch['heads'], arch['dim'])
    assert train.parameter_budget(active) == report.parameter_counts(arch, 'continuous', reuse_gate='rec_half')
    assert train.ffn_execution_settings(cfg) == train.ffn_execution_settings(config('rec_head'))
    assert '0.5 in FP32' in train.reuse_gate_settings(cfg)['definition']
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        train.verify_tree(active(TOKENS), native(TOKENS))


@pytest.mark.parametrize('bf16', (False, True))
def test_full_training_output_and_gradients_match_head(bf16):
    head = nonzero_head()
    half = train.build_model(base_model(), config('rec_half'))
    half.load_state_dict(head.state_dict(), strict=True)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = head(TOKENS)
        actual = half(TOKENS)
    train.verify_tree(actual, expected)
    for result in (expected, actual):
        loss = F.cross_entropy(result['logits'].float().flatten(0, 1), TOKENS.roll(-1, 1).flatten())
        (loss + train.BALANCE * result['aux']).backward()
    for (name, original), (other, scaled) in zip(head.named_parameters(), half.named_parameters(), strict=True):
        assert name == other and original.grad is not None and scaled.grad is not None
        train.verify_tree(scaled.grad, original.grad)
    assert all(parameter.grad.count_nonzero() for parameter in half.adapters.parameters())


@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_deployed_half_matches_e43_full_and_cached(bf16):
    head = nonzero_head().eval()
    half = e44.half_model(head, config('rec_head'))

    def cached(active):
        current = sparse.forward(active, TOKENS[:, :2], cache=(), trace=True)
        train.verify_tree(current['cache'].tokens, TOKENS[:, :2])
        parts = [current]
        for pos in range(2, TOKENS.shape[1]):
            current = sparse.forward(active, TOKENS[:, pos:pos + 1], cache=current['cache'], trace=True)
            train.verify_tree(current['cache'].tokens, TOKENS[:, :pos + 1])
            parts.append(current)
        return {key: torch.cat([part[key] for part in parts], dim=axis)
                for key, axis in (('logits', 1), ('routes', 2), ('weights', 2))}

    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        raw = head(TOKENS)['logits']
        e44.verify_half(head, half, TOKENS)
        with e43.deployment_policy('half'):
            expected = cached(head)
        actual = cached(half)
        full = sparse.forward(half, TOKENS, trace=True)
    train.verify_tree(actual, expected)
    assert not torch.equal(full['logits'], raw)
    if not bf16:
        for key in ('logits', 'routes', 'weights'):
            torch.testing.assert_close(actual[key], full[key], atol=2e-6, rtol=2e-5)
