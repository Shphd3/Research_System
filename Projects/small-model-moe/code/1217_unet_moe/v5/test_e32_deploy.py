from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

import e1_model
import e1_train as train
import e32_deploy as deploy
import e32_sparse
from test_e1_model import X, base_model, one_thread


@pytest.mark.parametrize('rule', (None, 'ffn_relative_read'))
def test_comparison_and_dispatch_on_cpu(rule):
    model = e1_model.E1(base_model(), 'standard' if rule is None else 'continuous', reuse_gate=rule).eval()
    if rule is not None:
        with torch.no_grad():
            for layer, gate in zip(model.base.layers, model.adapters, strict=True):
                layer.router.weight.zero_()
                native_top, _ = e1_model.primary_expert(torch.zeros(layer.experts))
                alternative = next(i for i in range(layer.experts) if i not in native_top.tolist())
                gate.bias.fill_(-1.)
                gate.bias[alternative] = 1.
    before = deepcopy(model.state_dict())
    result = deploy.compare(model, X, 2, 3, bf16=False)
    rows = result['comparisons']
    assert [(row['comparison'], row['start'], row['targets']) for row in rows] == [
        ('sparse_vs_dense', 0, 12), ('prefill_vs_full', 0, 4), ('decode_vs_full', 2, 6)]
    for row in rows:
        assert row['logits_max_abs'] < 2e-6 and row['weights_max_abs'] < 2e-6
        assert row['argmax_agreement'] == 1.
        assert row['primary_mismatches_by_layer'] == row['partner_mismatches_by_layer'] == [0] * model.base.depth
    for waves in result['full_dispatch_counts']:
        assert [sum(wave) for wave in waves] == ([24] if rule is None else [12, 12])
    for layer in result['partner_changes']:
        assert layer['positions'] == X.numel()
        assert layer['rate'] == (0. if rule is None else 1.)
    train.verify_tree(model.state_dict(), before)
    assert not model.training and all(param.grad is None for param in model.parameters())


@torch.no_grad()
def test_cached_trace_feeds_only_the_current_input_at_each_offset():
    model = e1_model.E1(base_model(), 'standard').eval()
    original = e32_sparse.forward
    calls = []

    def record(model, tokens, *, cache, trace):
        calls.append((tuple(tokens.shape), 0 if cache == () else cache[0][0].shape[-2]))
        return original(model, tokens, cache=cache, trace=trace)

    with patch.object(e32_sparse, 'forward', record):
        cached = deploy.cached_trace(model, X, 2, 3)
    assert calls == [((2, 2), 0), ((2, 1), 2), ((2, 1), 3), ((2, 1), 4)]
    torch.testing.assert_close(cached['logits'], model(X[:, :5])['logits'], atol=2e-6, rtol=2e-5)


def test_comparison_records_disagreements_and_timing_percentiles():
    expected = dict(logits=torch.tensor([[[1., 0.], [0., 1.]]]),
                    routes=torch.tensor([[[[0, 1], [0, 1]]]]),
                    weights=torch.tensor([[[[.75, .25], [.75, .25]]]], dtype=torch.bfloat16))
    actual = dict(logits=torch.tensor([[[0., 1.], [0., 1.]]]),
                  routes=torch.tensor([[[[0, 2], [0, 1]]]]),
                  weights=torch.tensor([[[[.5, .5], [.75, .25]]]], dtype=torch.bfloat16))
    row = deploy.comparison(actual, expected, 'decode_vs_full', 128)
    assert row['argmax_agreement'] == .5 and row['argmax_matches_by_position'] == [0, 1]
    assert (row['logits_max_abs'], row['logits_mean_abs']) == (1., .5)
    assert (row['weights_max_abs'], row['weights_mean_abs']) == (.25, .125)
    assert row['primary_mismatches_by_layer'] == [0]
    assert row['partner_mismatches_by_layer'] == row['pair_mismatches_by_layer'] == [1]
    assert deploy.timing_stats([5., 1., 3., 2., 4.]) == dict(p50_ms=3., p90_ms=4.6)


def test_held_batch_document_ids_round_trip_through_json(monkeypatch):
    monkeypatch.setattr(deploy, 'BATCH', 2)
    monkeypatch.setattr(deploy, 'LENGTH', 2)
    words = np.arange(12, dtype=np.uint16).reshape(4, 3)
    dtype = [('shard', '<i4'), ('line', '<i4'), ('text', 'V32'), ('tokens', 'V32')]
    text = bytes(range(31)) + b'\x00'
    tokens = b'\xff\x00' * 16
    index = np.array([(0, 9, text, tokens), (3, 12, text, tokens),
                      (7, 40, tokens, text), (8, 51, text, tokens)], dtype=dtype)
    arm = dict(stream=dict(test=dict(span=[1, 4], sha256='sealed')))
    u = SimpleNamespace(digest=Mock(side_effect=['sealed', 'batch']))
    monkeypatch.setattr(deploy.report, 'load_corpus', lambda u, arm: (words, index, None))

    x, batch = deploy.held_batch(u, arm)
    saved = json.loads(json.dumps(batch))
    assert saved['lines'] == [1, 2] and saved['shape'] == [2, 2]
    assert saved['input_sha256'] == 'batch'
    assert saved['documents'] == [dict(shard=3, line=12, text=text.hex(), tokens=tokens.hex()),
                                  dict(shard=7, line=40, text=tokens.hex(), tokens=text.hex())]
    for document, expected in zip(saved['documents'], index[1:3], strict=True):
        for name in ('text', 'tokens'):
            assert bytes.fromhex(document[name]) == expected[name].tobytes()

    sealed_call, batch_call = u.digest.call_args_list
    np.testing.assert_array_equal(sealed_call.args[0], words[1:4])
    np.testing.assert_array_equal(sealed_call.args[1], index[1:4])
    np.testing.assert_array_equal(x, words[1:3, :-1])
    assert batch_call.args[0] is x
    assert batch_call.args[1].dtype == index.dtype
    np.testing.assert_array_equal(batch_call.args[1], index[1:3])
