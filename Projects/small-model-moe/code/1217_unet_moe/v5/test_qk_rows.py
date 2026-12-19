import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import qk_rows
import qk_run as qr
import qk_standard as standard
from per_layer import PerLayer
from test_qk_standard import ARM, tokens

LAYOUTS = [('rows', 5), ('pair', 5), ('seven', 7)]


def manual_embedding(x, weight, layout):
    rows = torch.stack([(weight[x[:, j + 2]] + weight[x[:, j + 4]] + weight[x[:, j + 7]]) / math.sqrt(3)
                        for j in (0, 8, 16, 24)], dim=1)
    alias, item, a, b = (weight[x[:, j:j + 1]] for j in (40, 37, 42, 43))
    if layout == 'seven':
        return torch.cat((rows, a, b, (alias + item) / math.sqrt(2)), dim=1)
    query = (alias + item + a * b / .04) / math.sqrt(3) if layout == 'pair' else (alias + item + a + b) / 2
    return torch.cat((rows, query), dim=1)


@pytest.mark.parametrize(('layout', 'span'), LAYOUTS)
def test_packed_fields_and_embedding_match_manual_visible_fields(layout, span):
    x = tokens()
    x[:, 2] = 0
    x[:, 43] = 94
    packed = qk_rows.pack_rows(x, layout)
    assert packed.shape == (len(x), span) and packed.dtype == torch.long
    for row in range(4):
        code = packed[:, row]
        for offset in (2, 4, 7):
            torch.testing.assert_close(code % 96, x[:, 8 * row + offset])
            code = code // 96
        assert not code.any()
    if layout == 'seven':
        torch.testing.assert_close(packed[:, 4:6], x[:, 42:44])
        torch.testing.assert_close(packed[:, -1], x[:, 40] + 96 * x[:, 37])
    else:
        expected = x[:, 40] + 96 * x[:, 37] + 96**2 * x[:, 42] + 96**3 * x[:, 43]
        torch.testing.assert_close(packed[:, -1], expected)
    model = standard.make_model(dict(ARM, layout=layout), 13, 'cpu')
    expected = manual_embedding(x, model.tok_emb.weight, layout)
    torch.testing.assert_close(model.tok_emb(packed), expected, atol=0, rtol=0)
    visible = {2, 10, 18, 26, 4, 12, 20, 28, 7, 15, 23, 31, 37, 40, 42, 43}
    changed = x.clone()
    changed[:, sorted(set(range(45)) - visible)] = 999
    torch.testing.assert_close(qk_rows.pack_rows(changed, layout), packed)
    torch.testing.assert_close(model(changed, last=True), model(x, last=True), atol=0, rtol=0)


@pytest.mark.parametrize(('layout', 'span'), LAYOUTS)
def test_objective_gradients_update_and_reload_against_native_backbone(tmp_path, monkeypatch, layout, span):
    arm = dict(ARM, layout=layout)
    model = standard.make_model(arm, 17, 'cpu')
    torch.manual_seed(17)
    native = PerLayer(**standard.architecture(arm))
    standard.assert_state_equal(model.state_dict(), native.state_dict())
    assert model.pos_emb.shape == (span, ARM['d'])
    assert [[p.shape for p in group] for group in model.groups().values()] == [
        [p.shape for p in group] for group in native.groups().values()]
    assert sorted(id(p) for group in model.groups().values() for p in group) == sorted(id(p) for p in model.parameters())
    assert model.tok_emb.weight is model.groups()['rest'][0]
    x, y = tokens(), torch.tensor([1, 15])
    with monkeypatch.context() as patch:
        patch.setattr(native.tok_emb, 'forward', lambda _: manual_embedding(x, native.tok_emb.weight, layout))
        out = native(x[:, :span], last=True, trace=True)
    trace = model(x, last=True, trace=True)
    torch.testing.assert_close(trace, out, atol=0, rtol=0)
    ce, aux, total, loads = standard.objective(model, x, y, False)
    reference_ce = F.cross_entropy(out['logits'][:, 55:71], y)
    reference = reference_ce + .01 * out['aux']
    torch.testing.assert_close((ce, aux, total, loads), (reference_ce, out['aux'], reference, out['loads']))
    total.backward()
    reference.backward()
    for (name, actual), (expected_name, expected) in zip(model.named_parameters(), native.named_parameters(), strict=True):
        assert name == expected_name
        torch.testing.assert_close(actual.grad, expected.grad)
    optimizer = standard.make_optimizer(model, arm, warm=False)
    before = model.tok_emb.weight.detach().clone()
    row = standard.iteration(model, optimizer, x, y, torch.tensor(ARM['main']), False)
    torch.testing.assert_close(row[:3], torch.stack((ce, aux, total)).detach())
    assert not torch.equal(before, model.tok_emb.weight)
    assert all(entry['step'].item() == 1 for entry in optimizer.state.values())
    path = tmp_path / 'checkpoint.pt'
    torch.save(dict(arm=arm, model=model.state_dict(), optimizer=optimizer.state_dict()), path)
    saved = torch.load(path, weights_only=True)
    restored = standard.make_model(saved['arm'], 29, 'cpu')
    restored.load_state_dict(saved['model'], strict=True)
    restored_optimizer = standard.make_optimizer(restored, saved['arm'], warm=False)
    restored_optimizer.load_state_dict(saved['optimizer'])
    standard.assert_state_equal(restored_optimizer.state_dict(), optimizer.state_dict())
    torch.testing.assert_close(standard.evaluate(restored, x), standard.evaluate(model, x), atol=0, rtol=0)


@pytest.mark.parametrize(('layout', 'span'), LAYOUTS)
def test_scoring_reads_the_first_four_positions_without_labels(layout, span):
    model = standard.make_model(dict(ARM, layout=layout), 17, 'cpu').eval()
    x = tokens()
    with torch.no_grad():
        trace = model(x, last=True, trace=True)
        layer = model.layers[-1]
        q = layer.attn.q_proj(layer.norm1(trace['q_input']))
        k = layer.attn.k_proj(layer.norm1(trace['k_input']))
        q = q[:, -1].reshape(len(x), model.heads, model.head_dim)
        k = k.reshape(len(x), span, model.heads, model.head_dim)
        attention = (torch.einsum('bhd,bthd->bht', q, k) / math.sqrt(model.head_dim)).softmax(-1)
        expected = attention[..., :4].mean(1)
    logits, weights = standard.evaluate(model, x)
    torch.testing.assert_close(weights, expected)
    assert (weights.sum(1) < 1).all()
    clean, pos = np.array([3, 7]), np.array([3, 0])
    _, raw = qr.score_group(model, x, clean, pos, torch.tensor([1, 2]), torch.tensor([3, 1]),
                            evaluate_fn=standard.evaluate)
    np.testing.assert_array_equal(raw['pred'], logits.argmax(1).numpy())
    np.testing.assert_array_equal(raw['attn_pred'], weights.argmax(1).numpy())
    np.testing.assert_allclose(raw['attn_mass'], expected.numpy()[np.arange(len(x)), pos])
    cost = standard.budget(model)
    assert cost['input_prefix_tokens_per_example'] == 45 and cost['transformer_positions_per_example'] == span
    assert cost['attention_causal_mac'] == ARM['depth'] * ARM['d'] * span * (span + 1)
    assert cost['supervised_targets_per_example'] == 1


def test_equal_shapes_share_initial_weights_but_not_warm_cache():
    rows, pair, seven = (dict(ARM, label=layout, layout=layout) for layout, _ in LAYOUTS)
    config = dict(data='v5q1r', worlds=[1], seed_offset=0, graph=True, bf16=True,
                  arms=[ARM, rows, pair, seven])
    standard.validate_config(config)
    assert len({standard.warm_cache_key(arm) for arm in config['arms']}) == 4
    first = standard.make_model(rows, 21, 'cpu')
    second = standard.make_model(pair, 21, 'cpu')
    standard.assert_state_equal(first.state_dict(), second.state_dict())
    standard.assert_state_equal(standard.budget(first)['stored_parameters'], standard.budget(second)['stored_parameters'])
    with pytest.raises(AssertionError):
        standard.validate_config(dict(config, arms=[dict(ARM, layout='unknown')]))
