import numpy as np
import pytest
import torch

import e151_readout as readout
from per_layer import _apply_rotary


def small_model():
    torch.manual_seed(151)
    return readout.engine.build(dict(engine='per_layer', vocab=23, dim=12, hidden=16, heads=3,
                                     span=8, experts=4, depth=6, balance='aux', rotary=True)).double().eval()


def test_last_query_rope_and_jacobian_against_autograd():
    model = small_model()
    layer = model.layers[0]
    h = torch.randn(2, 5, model.dim, dtype=torch.float64, requires_grad=True)
    phase = model._rope_cos[:5], model._rope_sin[:5]
    native = layer(h, model.topk, None, rotary=phase)
    next_h, metrics = readout.measure(layer, h, phase, model.topk)
    close = torch.testing.assert_close
    close(next_h, native[0], atol=0, rtol=0)
    close(metrics['router'], native[3][:, -1], atol=0, rtol=0)
    assert all(not tensor.requires_grad for tensor in (next_h, *metrics.values()))
    assert not layer.attn.o_proj._forward_hooks

    z = layer.norm1(h.detach())
    q, k, v = (proj(z).reshape(2, 5, model.heads, model.head_dim).transpose(1, 2).detach()
               for proj in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj))
    rotated_q, rotated_k = (_apply_rotary(t, *phase) for t in (q, k))
    reference_read = torch.empty_like(v[:, :, -1])
    assert not torch.equal(q[:, :, -1], rotated_q[:, :, -1])
    for i in range(len(h)):
        for j in range(model.heads):
            keys, values = rotated_k[i, j], v[i, j]
            query = rotated_q[i, j, -1]

            def attention(last_query):
                return ((keys @ last_query) / model.head_dim ** .5).softmax(0) @ values

            p = ((keys @ query) / model.head_dim ** .5).softmax(0)
            merged = attention(query)
            jacobian = torch.autograd.functional.jacobian(attention, query)
            sq = (values - merged).square().sum(-1)
            close(metrics['q_energy'][i, j], jacobian.square().sum(), atol=1.e-14, rtol=1.e-13)
            close(metrics['spread'][i, j], (p * sq).sum(), atol=1.e-14, rtol=1.e-13)
            close(metrics['leverage'][i, j], (p.square() * sq).sum(), atol=1.e-14, rtol=1.e-13)
            close(metrics['self_prob'][i, j], p[-1], atol=1.e-14, rtol=1.e-13)
            reference_read[i, j] = merged
    read = reference_read.flatten(-2)
    previous = h[:, -1]
    projected = layer.attn.o_proj(read)
    close(metrics['read_v'], read)
    close(metrics['self_v'], v[:, :, -1].flatten(-2))
    close(metrics['diff_v'], read - v[:, :, -1].flatten(-2))
    close(metrics['read'], projected)
    close(metrics['prior_in'], layer.norm2(previous))
    close(metrics['ffn_in'], layer.norm2(previous + projected))
    close(metrics['ffn_out'], next_h[:, -1] - previous - projected)


@pytest.mark.parametrize('positions', [1, 5])
def test_single_token_and_identical_values(positions):
    model = small_model()
    layer = model.layers[0]
    h = torch.randn(2, 1, model.dim, dtype=torch.float64).expand(-1, positions, -1)
    phase = model._rope_cos[:positions], model._rope_sin[:positions]
    _, metrics = readout.measure(layer, h, phase, model.topk)
    tol = 0. if positions == 1 else 1.e-14
    torch.testing.assert_close(metrics['read_v'], metrics['self_v'], atol=tol, rtol=0)
    for key in ('diff_v', 'spread', 'leverage', 'q_energy'):
        torch.testing.assert_close(metrics[key], torch.zeros_like(metrics[key]), atol=tol, rtol=0)
    if positions == 1:
        assert (metrics['self_prob'] == 1).all()


def test_batch_shapes_final_distribution_and_prefix_readout():
    model = small_model()
    x = torch.tensor([[1, 2, 3, 4], [4, 2, 5, 1]])
    arrays, reference, errors = readout.capture_batch(model, x)
    for name in readout.FEATURES[:6]:
        assert arrays[name].shape == (2, 6, model.dim)
    for name in readout.FEATURES[6:]:
        assert arrays[name].shape == (2, 6, 4 if name == 'router' else model.heads)
    assert arrays['final_h'].shape == (2, model.dim) and arrays['probs'].shape == (2, model.vocab)
    assert errors.shape == (6,) and set(reference) == {'z', 'read', 'post'}
    assert (arrays['router'].count_nonzero(dim=-1) == model.topk).all()
    torch.testing.assert_close(arrays['probs'], model(x, last=True)['logits'].softmax(-1))
    torch.testing.assert_close(arrays['ffn_in'][:, readout.MATCH_LAYER], reference['post'])
    prefix, _, _ = readout.capture_batch(model, x[:, :-1])
    changed = x.clone()
    changed[:, -1] = 22
    for words in (x, changed):
        torch.testing.assert_close(prefix['probs'], model(words)['logits'][:, -2].softmax(-1))


def test_reads_only_prefix_coordinates_and_checks_line_order(tmp_path):
    path, reference_path = tmp_path / 'pairs.npz', tmp_path / 'ref.npz'
    x = np.arange(readout.ROWS * readout.SPAN).reshape(8, 128, readout.SPAN)
    line = np.arange(readout.ROWS)[::-1]
    hidden = np.asarray([object()], dtype=object)
    np.savez(path, prefixes=x, source_row=line.reshape(8, 128), y=hidden)
    values = np.arange(readout.ROWS)[:, None]
    np.savez(reference_path, line=line, z=values, read=2 * values, post=3 * values, y=hidden)
    prefixes, lines, fields = readout.read_panel(path, reference_path)
    np.testing.assert_array_equal(prefixes, x.reshape(readout.ROWS, readout.SPAN))
    np.testing.assert_array_equal(lines, line)
    np.testing.assert_array_equal(fields['post'], 3 * values)
    np.savez(reference_path, line=line[::-1], z=values, read=values, post=values)
    with pytest.raises(AssertionError):
        readout.read_panel(path, reference_path)
