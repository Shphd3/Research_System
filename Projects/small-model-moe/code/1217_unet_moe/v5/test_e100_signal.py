from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e100_signal as signal
from test_e99_fork import X, fixture, one_thread


def test_windows_use_completed_updates_only():
    assert signal.training_window(128, 'fixed') == signal.training_window(128, 'rolling') == slice(0, 4096)
    assert signal.WINDOWS['fixed'] != signal.WINDOWS['rolling']
    assert signal.training_window(1536, 'fixed') == slice(0, 4096)
    assert signal.training_window(1536, 'rolling') == slice(45056, 49152)
    with pytest.raises(AssertionError):
        signal.training_window(127, 'rolling')


def test_closest_cross_document_pair_and_reuse_exclusion():
    ad, ap = np.array([1, 2, 3]), np.array([2, 4, 7])
    cd, cp = np.array([1, 4, 5]), np.array([2, 5, 10])
    assert signal.closest_pair(ad, ap, cd, cp, set()) == (2, 4, 4, 5)
    assert signal.closest_pair(ad, ap, cd, cp, {2, 4}) == (3, 7, 5, 10)
    assert signal.closest_pair(ad, ap, cd, cp, {2, 3, 4, 5}) is None


def test_panel_is_repeatable_with_matching_pairs_and_disjoint_folds():
    words = []
    for x in range(1, 7):
        for y in range(1, 7):
            if x != y:
                words.extend(([0, 0, 0, x, y], [x, y, 0, x, y]))
    words = np.asarray(words, dtype=np.uint16)
    index = np.arange(len(words)) + 1000
    groups = np.array([0, 2, 2, 2, 2, 2, 2])
    args = dict(first_row=4096, seed=10001, pairs_per_fold=2)
    panel = signal.select_panel(words, index, groups, **args)
    again = signal.select_panel(words, index, groups, **args)
    for key in panel:
        np.testing.assert_array_equal(panel[key], again[key])
    docs, pos = panel['window_row'], panel['position']
    assert docs.shape == (4, 2) and np.unique(docs).size == 8
    np.testing.assert_array_equal(panel['stream_row'], docs + 4096)
    np.testing.assert_array_equal(panel['index'], index[docs])
    np.testing.assert_array_equal(panel['token_rows'], words[docs])
    masks = signal.nat_data.test_masks(words, groups)
    assert masks['tail_first'][docs[::2], pos[::2]].all()
    assert masks['tail_linked'][docs[1::2], pos[1::2]].all()
    for key in ('current', 'target'):
        np.testing.assert_array_equal(panel[key][::2], panel[key][1::2])
        np.testing.assert_array_equal(panel['vocabulary_fold'][panel[key]], [[0, 0], [0, 0], [1, 1], [1, 1]])
    with pytest.raises(AssertionError, match='Insufficient disjoint'):
        signal.select_panel(words[:2], index[:2], groups, **args)


def test_projection_adjoint_matches_four_independent_gradients_and_keeps_state():
    model, _ = fixture()
    x = torch.stack((X, X.roll(1, 1), X.roll(2, 1), X.roll(3, 1)))
    pos = torch.tensor([[1, 3], [2, 4], [4, 5], [3, 1]])
    y = torch.tensor([[3, 2], [5, 4], [2, 8], [1, 3]])
    params = {(layer, part): getattr(model.layers[layer].attn, f'{part}_proj').weight
              for layer in (0, 4, 5) for part in ('q', 'k')}
    first = next(model.parameters())
    first.grad = torch.ones_like(first)
    before = deepcopy(model.state_dict())
    expected_grads = {name: (p.grad, p.grad.clone() if p.grad is not None else None)
                      for name, p in model.named_parameters()}
    rng = torch.get_rng_state().clone()
    actual = signal.projection_gradients(model, x, pos, y, layers=(0, 4, 5))
    independent = []
    for tokens, positions, targets in zip(x, pos, y, strict=True):
        logits = model(tokens)['logits'][torch.arange(len(tokens)), positions]
        independent.append(torch.autograd.grad(F.cross_entropy(logits, targets), tuple(params.values())))
    for i, key in enumerate(params):
        torch.testing.assert_close(actual[key], torch.stack([item[i] for item in independent]), atol=2e-7, rtol=2e-5)
    t = torch.arange(x.shape[-1])
    altered = torch.where(t > pos[..., None], (x + 1) % model.vocab, x)
    alternate = signal.projection_gradients(model, altered, pos, y, layers=(0, 4, 5))
    for key in actual:
        torch.testing.assert_close(actual[key], alternate[key], atol=2e-7, rtol=2e-5)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)
    for name, p in model.named_parameters():
        identity, value = expected_grads[name]
        assert p.grad is identity
        if identity is not None:
            torch.testing.assert_close(p.grad, value, atol=0, rtol=0)
    assert model.training and torch.equal(rng, torch.get_rng_state())
    assert all(not getattr(model.layers[layer].attn, f'{part}_proj')._forward_hooks for layer, part in params)


def test_geometry_uses_cross_fold_cosines_and_concatenates_qk():
    q = torch.tensor([[1., 0.], [-1., 0.], [1., 0.], [-1., 0.]]).unsqueeze(1)
    k = torch.tensor([[0., 2.], [0., 2.], [0., 2.], [0., 2.]]).unsqueeze(1)
    rows = {row['part']: row for row in signal.geometry({(4, 'q'): q, (4, 'k'): k})}
    assert rows['Q']['layer'] == 5 and rows['Q']['s'] == 1. and rows['Q']['c'] == -1.
    assert rows['Q']['s_minus_c'] == 2. and rows['K']['s_minus_c'] == 0.
    assert rows['QK']['c'] == pytest.approx(.6)
    assert rows['QK']['s_minus_c'] == pytest.approx(.4)
    assert rows['QK']['norm_A1'] == pytest.approx(np.sqrt(5))
    q[0].zero_()
    row = signal.geometry({(4, 'q'): q, (4, 'k'): k})[0]
    assert row['AA'] is row['AC'] is row['s_minus_c'] is None
