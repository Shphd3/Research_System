from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
from test_e4_path import X, base_model, one_thread
from test_e6_rank import recipe


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_query_initialization_matches_key_and_standard(mode):
    cfg = recipe(mode)
    key = train.build_model(base_model(), cfg)
    query_cfg = dict(cfg, gain_side='query')
    train.validate_config(query_cfg)
    query = train.build_model(deepcopy(key.base), query_cfg)
    train.verify_tree(query.adapters.state_dict(), key.adapters.state_dict())
    arch = {name: getattr(key.base, name) for name in ('vocab', 'dim', 'hidden', 'experts', 'depth')}
    assert train.parameter_budget(query) == train.parameter_budget(key) == report.parameter_counts(
        arch, mode, residual_rank=cfg['residual_rank'])
    options = dict(path_grad='ste') if mode == 'split' else {}
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        native = key.base(X)
        result = query(X, trace_choices=True, **options)
    for name in ('logits', 'aux', 'loads'):
        torch.testing.assert_close(result[name], native[name], atol=0., rtol=0.)
    if mode == 'split':
        assert result['route_choices'].eq(0).all()
    else:
        assert result['route_probs'] is None


def test_only_selected_query_changes_its_match_to_history():
    model = train.build_model(base_model(), dict(recipe('split'), gain_side='query')).eval()
    base, layer, adapter = model.base, model.base.layers[0], model.adapters[0]
    x, target = X[:1], 2
    length = x.shape[1]
    sdpa = F.scaled_dot_product_attention
    calls = []

    def record(q, k, v, **kwargs):
        assert kwargs['is_causal']
        read = sdpa(q, k, v, **kwargs)
        calls.append((q, k, v, read))
        return read

    def split_heads(value):
        return value.reshape(1, length, base.heads, base.head_dim).transpose(1, 2)

    def rotate(value):
        cos = base._rope_cos[:length].to(value)
        sin = base._rope_sin[:length].to(value)
        even, odd = value[..., ::2], value[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    with torch.no_grad():
        normalized = layer.norm1(base.tok_emb(x))
        direction = normalized[0, target]
        scores = normalized[0] @ direction
        other = torch.arange(length) != target
        assert scores[target] > scores[other].max()
        adapter.gate.weight[1].copy_(direction)
        adapter.gate.bias[1] = -(scores[target] + scores[other].max()) / 2
        adapter.private[0, 1].mul_(20.)
        a, b = adapter.private[0]
        native_query = layer.attn.q_proj(normalized)
        modified_query = native_query.clone()
        modified_query[:, target] += (normalized[:, target] @ a.T) @ b
        assert not torch.equal(native_query, modified_query)
        q = rotate(split_heads(modified_query))
        k = rotate(split_heads(layer.attn.k_proj(normalized)))
        v = split_heads(layer.attn.v_proj(normalized))
        prefix = slice(0, target + 1)
        expected_match = (q[:, :, target:target + 1] @ k[:, :, prefix].transpose(-1, -2)) * base.head_dim ** -.5
        native_q = rotate(split_heads(native_query))[:, :, target:target + 1]
        native_match = (native_q @ k[:, :, prefix].transpose(-1, -2)) * base.head_dim ** -.5
        expected_read = expected_match.softmax(-1) @ v[:, :, prefix]
        assert not torch.allclose(expected_match.softmax(-1)[..., :target], native_match.softmax(-1)[..., :target])
        with patch.object(F, 'scaled_dot_product_attention', side_effect=record):
            output = model(x, trace_choices=True)
            assert len(calls) == base.depth
            observed_q, observed_k, observed_v, observed_read = calls[0]
            calls.clear()
            base(x)
            native_read = calls[0][-1]
        assert output['route_choices'][0, 0, target] == 1
        assert output['route_choices'][0, 0, other].eq(0).all()
        for measured, expected in ((observed_q, q), (observed_k, k), (observed_v, v)):
            torch.testing.assert_close(measured, expected)
        torch.testing.assert_close(observed_read[:, :, target:target + 1], expected_read)
        torch.testing.assert_close(observed_read[:, :, other], native_read[:, :, other], atol=0., rtol=0.)
        changed = x.clone()
        changed[:, target + 1:] = (changed[:, target + 1:] + 4) % base.vocab
        torch.testing.assert_close(model(changed)['logits'][:, prefix], output['logits'][:, prefix], atol=0., rtol=0.)


def test_query_residual_rejects_e7_transfer():
    cfg = dict(recipe('split'), transfer_method='last', transfer_coefficient=.4)
    train.validate_config(cfg)
    with pytest.raises(AssertionError, match='E7 transfer requires key residuals'):
        train.validate_config(dict(cfg, gain_side='query'))
