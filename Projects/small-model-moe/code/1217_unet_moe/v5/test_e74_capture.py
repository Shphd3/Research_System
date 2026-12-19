import numpy as np
import torch

import e74_capture as capture
from test_e71_dynamics import model


def test_successor_mask_includes_current_but_excludes_future():
    x = torch.tensor([[2, 7, 2, 2, 6, 2, 5]])
    pos = torch.tensor([[0, 3, 5]])
    fields, visible, hit, strict = capture.prefix_fields(x, pos)
    assert visible[0, 1].nonzero().flatten().tolist() == [0, 1, 2, 3]
    assert hit[0, 1].nonzero().flatten().tolist() == [1, 3]
    assert strict[0, 1].nonzero().flatten().tolist() == [1]
    assert fields['opportunity'].tolist() == [[0, 2, 3]]
    assert fields['prior_x_distance'].tolist() == [[-1, 1, 2]]
    assert fields['prior_pair_count'].tolist() == [[0, 0, 0]]
    assert fields['successor_types'].tolist() == [[0, 2, 3]]
    torch.testing.assert_close(fields['uniform'], torch.tensor([[0., .5, .5]]))
    repeated = capture.prefix_fields(torch.tensor([[1, 2, 1, 2]]), torch.tensor([[3]]))[0]
    assert repeated['prior_pair_count'].item() == 1 and repeated['prior_pair_distance'].item() == 2


def test_selected_rotary_reads_and_native_activations(model):
    x = torch.tensor([[2, 5, 2, 2, 8], [1, 3, 1, 6, 1]])
    pos = torch.tensor([[1, 3], [2, 4]])
    groups = torch.arange(model.vocab) % 4
    fields, errors = capture.capture_batch(model, x, pos, groups, verify=True)
    assert len(errors) == 6 and max(errors) < 1e-5
    assert fields['successor_mass'].shape == (2, 2, 6, model.heads)
    rows = torch.arange(len(x))[:, None]
    phase = model._rope_cos[:x.shape[1]], model._rope_sin[:x.shape[1]]
    h = model.tok_emb(x)
    for layer in model.layers[:capture.LAYER]:
        h = layer(h, model.topk, None, rotary=phase)[0]
    layer = model.layers[capture.LAYER]
    z = layer.norm1(h)[rows, pos]
    torch.testing.assert_close(fields['z'], z)
    torch.testing.assert_close(fields['post'], layer.norm2(h[rows, pos] + fields['read']))
    torch.testing.assert_close(fields['router_scores'], layer(h, model.topk, None, rotary=phase)[4][rows, pos])
    assert (fields['successor_mass'] >= fields['successor_mass_strict']).all()
    assert not model.layers[capture.LAYER].attn.o_proj._forward_hooks


def test_document_and_query_chunking_with_changed_suffix(model):
    words = np.array([[2, 5, 2, 2, 8], [1, 3, 1, 6, 1], [5, 6, 5, 2, 9]])
    pos = np.array([[1, 3], [0, 2], [1, 2]])
    line = np.array([19, 4, 11])
    groups = torch.arange(model.vocab) % 3
    full, _ = capture.capture(model, words, pos, line, groups, batch=3)
    chunked, _ = capture.capture(model, words, pos, line, groups, batch=2)
    np.testing.assert_array_equal(full['line'], [19, 19, 4, 4, 11, 11])
    np.testing.assert_array_equal(full['pos'], pos.ravel())
    for name, values in full.items():
        np.testing.assert_allclose(chunked[name], values, atol=1e-5, rtol=3e-5, err_msg=name)
    for q in range(pos.shape[1]):
        suffix = np.arange(words.shape[1]) > pos[:, q:q + 1]
        edited = np.where(suffix, 0, words)
        selected, _ = capture.capture(model, edited, pos[:, q:q + 1], line, groups, batch=2)
        for name, values in full.items():
            np.testing.assert_allclose(selected[name], values[q::2], atol=1e-5, rtol=3e-5, err_msg=name)


def test_calibration_draw_is_fixed_unique_and_in_range():
    pos = capture.draw_positions(3, 256)
    assert pos.shape == (3, 8)
    assert ((16 <= pos) & (pos <= 255)).all() and (np.diff(pos, axis=1) > 0).all()
    np.testing.assert_array_equal(pos, capture.draw_positions(3, 256))
