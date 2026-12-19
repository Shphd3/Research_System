import json
from unittest.mock import patch

import pytest
import torch

import e1_model
import e1_report as report
import e1_train as train
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe


TOKENS = torch.tensor([[4, 4, 7, 4, 7, 8], [7, 4, 7, 7, 9, 4]])
SEEN = torch.tensor([[False, True, False, True, True, False],
                     [False, False, True, True, False, True]])
LAG = torch.tensor([[False, False, True, False, True, True],
                    [False, False, False, True, True, False]])


def test_seen_in_prefix_handles_adjacent_and_overlapping_repeats_per_document():
    torch.testing.assert_close(e1_model.seen_in_prefix(TOKENS), SEEN)
    assert not e1_model.seen_in_prefix(TOKENS[:, :1]).any()
    for end in range(1, TOKENS.shape[1] + 1):
        torch.testing.assert_close(e1_model.seen_in_prefix(TOKENS[:, :end]), SEEN[:, :end])


@pytest.mark.parametrize('site, mask, count', [('query_seen', SEEN, 6), ('query_lag', LAG, 5)])
def test_exact_start_and_nonzero_head_gains_with_prefix_invariance(site, mask, count):
    cfg = recipe(site, None)
    train.validate_config(cfg)
    wrapped = train.build_model(base_model(), cfg)
    base = wrapped.base
    query = train.build_model(base, recipe('query', None))
    train.verify_tree(wrapped.state_dict(), query.state_dict())
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(wrapped(TOKENS), dict(base(TOKENS), route_probs=None))
        for layer, gate in enumerate(wrapped.adapters, 1):
            gate.weight[0, 0] = .125
            gate.bias.copy_(torch.tensor([.25, -.25]) * layer)
        with (patch.object(e1_model, 'seen_in_prefix', wraps=e1_model.seen_in_prefix) as seen,
              patch.object(e1_model, 'scale_reuse_heads', wraps=e1_model.scale_reuse_heads) as scale):
            factual = wrapped(TOKENS)
        assert seen.call_count == 1 and scale.call_count == base.depth
        query.adapters.load_state_dict(wrapped.adapters.state_dict())
        query.base.load_state_dict(base.state_dict())
        # The first layer receives the same features as the unmasked query gate.
        norm = base.layers[0].norm1(base.tok_emb(TOKENS))
        gate = wrapped.adapters[0]
        with torch.autocast('cpu', enabled=False):
            expected = .5 * torch.nn.functional.linear(norm.detach().float(), gate.weight, gate.bias).tanh()
        torch.testing.assert_close(scale.call_args_list[0].args[1], expected.masked_fill(~mask[..., None], 0.),
                                   atol=0., rtol=0.)
        for call in scale.call_args_list:
            activation, shift = call.args
            torch.testing.assert_close(shift.ne(0).any(-1), mask)
            assert int(shift.ne(0).any(-1).sum()) == count
            assert (shift[mask].abs() <= .5).all()
            assert (1. + shift[~mask]).eq(1.).all()
        changed = TOKENS.clone()
        changed[:, 4:] = torch.tensor([[4, 4], [7, 7]])
        train.verify_tree(wrapped.eval()(TOKENS), factual)
        torch.testing.assert_close(wrapped(changed)['logits'][:, :4], factual['logits'][:, :4], atol=0., rtol=0.)
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(wrapped)
    assert budget == train.parameter_budget(query)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=site)
    assert budget['adapter_total'] == base.depth * base.heads * (base.dim + 1)


@pytest.mark.parametrize('site', e1_model.HISTORY_REUSE_GATES)
def test_new_prefix_has_exact_zero_gate_gradient_with_nonzero_gate(site):
    wrapped = train.build_model(base_model(), recipe(site, None))
    x = torch.tensor([[4, 7, 8, 9, 4, 7]])
    with torch.no_grad():
        for gate in wrapped.adapters:
            gate.weight[0, 0] = .125
            gate.bias.fill_(.4)
    logits = wrapped(x)['logits'][:, :4]
    torch.testing.assert_close(logits, wrapped.base(x)['logits'][:, :4], atol=0., rtol=0.)
    logits.square().sum().backward()
    for gate in wrapped.adapters:
        for param in gate.parameters():
            torch.testing.assert_close(param.grad, torch.zeros_like(param), atol=0., rtol=0.)


@pytest.mark.parametrize('site', e1_model.HISTORY_REUSE_GATES)
def test_config_and_audit_require_the_selected_prefix_rule(site, tmp_path):
    cfg = recipe(site, None)
    for signal in ('prior_ffn', 'prior_read', 'constant'):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, gate_signal=signal))
        with pytest.raises(AssertionError):
            train.build_model(base_model(), dict(cfg, gate_signal=signal))
    with pytest.raises(AssertionError):
        train.validate_config(dict(cfg, mode='split'))
    settings = train.reuse_gate_settings(cfg)
    other, = (name for name in e1_model.HISTORY_REUSE_GATES if name != site)
    assert settings['signal']['signal'] == 'norm1' and settings['adapter_lr'] == cfg['adapter_lr']
    wrong = dict(settings, condition=train.reuse_gate_settings(recipe(other, None))['condition'])
    assert wrong != settings
    (tmp_path / 'settings.json').write_text(json.dumps(dict(reuse_gate=wrong)), encoding='utf-8')
    with pytest.raises(AssertionError):
        report.trace_audit(dict(root=tmp_path, cfg=cfg), {}, None, None)
