from collections import Counter

import numpy as np
import pytest
import torch

import e87_swap as swap


def test_bytelevel_vocab_matches_ids_and_filters_whitespace_and_specials():
    tokenizer = dict(model=dict(type='BPE', vocab={'one': 0, 'Ġtwo': 1, 'ĠĠ': 2, 'ĉĊ': 3,
                                                   '<s>': 4, 'Ã': 5, 'Âł': 6}),
                     decoder=dict(type='ByteLevel'), added_tokens=[dict(id=4, special=True)])
    usable, space = swap.token_types(tokenizer, 7)
    assert usable.tolist() == [True, True, False, False, False, True, False]
    assert space.tolist() == [False, True, True, False, False, False, False]
    with pytest.raises(AssertionError, match='IDs differ'):
        swap.token_types(tokenizer, 8)
    tokenizer['model']['vocab']['one'] = 7
    with pytest.raises(AssertionError, match='IDs differ'):
        swap.token_types(tokenizer, 7)


def test_selection_is_prefix_only_and_both_swaps_preserve_visible_counts():
    words = np.array([[8, 1, 2, 10, 3, 11, 4, 12, 8, 1, 2, 1]])
    eligible = np.isin(np.arange(13), [2, 3, 4, 10, 12])
    space = np.isin(np.arange(13), [2, 3, 4, 10, 12])
    space[10] = False
    sites, before = swap.select_sites(words[:, :-1], eligible, space)
    assert before.tolist() == [1]
    assert [sites[key].tolist() for key in ('t', 'j', 'u_pos', 'v_pos', 'w_pos')] == [[9], [1], [2], [4], [6]]
    assert sites['left_hit'].tolist() == [True]
    for stop in range(1, words.shape[1]):
        shortened, _ = swap.select_sites(words[:, :stop], eligible, space)
        for key, values in shortened.items():
            np.testing.assert_array_equal(values, sites[key][sites['t'] < stop])
    edited = words.copy()
    edited[0, 10:] = [3, 4]
    future, _ = swap.select_sites(edited[:, :-1], eligible, space)
    for key in sites:
        np.testing.assert_array_equal(future[key][future['t'] <= 9], sites[key])
    original = np.where(np.arange(words.shape[1] - 1) <= 9, words[:, :-1], 0)
    for kind, positions in (('O', [2, 3, 4]), ('E', [3, 2, 4]), ('U', [2, 4, 3])):
        changed = swap.variant_rows(original, sites, kind)
        assert changed[0, [2, 4, 6]].tolist() == positions
        assert changed[0, [0, 1, 8, 9, 10]].tolist() == original[0, [0, 1, 8, 9, 10]].tolist()
        assert Counter(changed[0, :10]) == Counter(original[0, :10])
    np.testing.assert_array_equal(original[0, [2, 4, 6]], [2, 3, 4])


def test_greedy_ties_left_miss_and_document_cap(monkeypatch):
    row = np.array([4, 7, 3, 1, 2, 8, 5, 9, 6, 1, 10, 6])
    eligible = np.isin(np.arange(11), [2, 4, 5, 7])
    space = np.zeros(11, dtype=bool)
    # The legal offsets 6, 1 and 0 are respectively 2, 3 and 4 from j+1.
    assert list(swap.document_sites(row, eligible, space)) == [(9, 3, 6, 1)]

    tied = np.array([[8, 9, 4, 3, 1, 2, 11, 12, 5, 6, 10, 1]])
    tied_eligible = np.isin(np.arange(13), [2, 3, 4, 5, 10])
    tied_space = np.zeros(13, dtype=bool)
    # Offsets 2 and 8 are both three from j+1. The eligible left neighbors
    # at 3 and 10 are excluded, and the lower tied offset becomes v.
    assert list(swap.document_sites(tied[0], tied_eligible, tied_space)) == [(11, 4, 2, 8)]
    sites, before = swap.select_sites(tied, tied_eligible, tied_space)
    assert sites['left_hit'].tolist() == [False] and before.tolist() == [1]
    for variant in swap.VARIANTS:
        changed = swap.variant_rows(tied, sites, variant)
        np.testing.assert_array_equal(changed[:, [3, 4, 10, 11]], tied[:, [3, 4, 10, 11]])

    longer = np.concatenate((row, row + len(eligible)))
    two_docs = np.stack((longer, longer))
    longer_eligible, longer_space = np.tile(eligible, 2), np.tile(space, 2)
    assert swap.CAP == 32
    uncapped, before = swap.select_sites(two_docs, longer_eligible, longer_space)
    assert uncapped['t'].tolist() == [9, 21, 9, 21] and before.tolist() == [2, 2]
    monkeypatch.setattr(swap, 'CAP', 1)
    capped, before = swap.select_sites(two_docs, longer_eligible, longer_space)
    assert capped['doc'].tolist() == [0, 1] and capped['t'].tolist() == [9, 9]
    assert before.tolist() == [2, 2]
    monkeypatch.setattr(swap, 'CAP', 0)
    empty, before = swap.select_sites(two_docs, longer_eligible, longer_space)
    assert not len(empty['t']) and before.tolist() == [2, 2]


def test_evaluate_only_forwards_prefixes_and_excludes_batch_padding():
    class CausalModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def forward(self, tokens):
            assert not self.training and not torch.is_grad_enabled()
            self.inputs.append(tokens.clone())
            winner = tokens.cumsum(-1).remainder(13)
            return {'logits': winner[..., None].eq(torch.arange(13)).float()}

    words = np.array([[8, 1, 2, 10, 3, 11, 4, 12, 8, 1, 2, 1]])
    tokens = words[:, :-1]
    eligible = np.isin(np.arange(13), [2, 3, 4])
    sites, before = swap.select_sites(tokens, eligible, np.zeros(13, dtype=bool))
    assert before.tolist() == [1] and sites['t'].tolist() == [9]
    sites['y'] = words[sites['doc'], sites['t'] + 1]
    prefix = np.where(np.arange(tokens.shape[1]) <= sites['t'][:, None], tokens, 0)
    model = CausalModel()
    loss, full, full_top1, scores, top1 = swap.evaluate(
        model, torch.as_tensor(words), prefix, sites, 2, torch.device('cpu'))
    assert model.training and len(model.inputs) == 5
    for observed in model.inputs[:2]:
        np.testing.assert_array_equal(observed.numpy(), tokens)
    for variant, observed in zip(swap.VARIANTS, model.inputs[2:], strict=True):
        expected = swap.variant_rows(prefix, sites, variant)
        np.testing.assert_array_equal(observed.numpy(), np.repeat(expected, 2, axis=0))
    assert loss.shape == tokens.shape and scores.shape == (3, 1, len(swap.SCORES))
    assert top1.shape == (3, 1)
    np.testing.assert_array_equal(scores[0], full)
    np.testing.assert_array_equal(top1[0], full_top1)
    np.testing.assert_allclose(full[:, swap.SCORES.index('ce')], loss[sites['doc'], sites['t']])


def test_scores_buckets_group_denominators_and_contrast_signs():
    logits = torch.tensor([[1., 3., 0.], [4., 1., 2.]])
    ids = torch.tensor([[0, 1, 2], [0, 2, 1]])
    scores, top1 = swap.score_rows(logits, ids)
    np.testing.assert_allclose(scores[:, :3], logits.log_softmax(-1).gather(1, ids).numpy())
    np.testing.assert_allclose(scores[:, 3], -scores[:, 2])
    np.testing.assert_array_equal(scores[:, 4], [-2., 2.])
    np.testing.assert_array_equal(top1, [1, 0])
    sites = dict(doc=np.array([0, 0, 1, 1]), t=np.array([0, 1, 0, 1]),
                 left_hit=np.array([True, False, True, False]),
                 u=np.array([1, 2, 3, 4]), v=np.array([5, 6, 7, 8]), y=np.array([1, 6, 0, 0]))
    masks = {key: (np.arange(4) == i).reshape(2, 2) for i, key in enumerate(swap.BUCKET_MASKS)}
    sites['bucket'] = swap.target_buckets(masks, sites)
    groups = swap.groups_for(sites)
    assert sites['bucket'].tolist() == list(swap.BUCKETS)
    assert np.flatnonzero(groups['v_true']).tolist() == [1]
    values = np.zeros((3, 4, len(swap.SCORES)))
    values[..., swap.SCORES.index('m')] = [[2., 0., -1., 4.], [-2., -2., 2., 0.], [1., 2., -1., 0.]]
    values[..., swap.SCORES.index('ce')] = [[1., 2., 3., 4.], [2., 3., 4., 5.], [3., 4., 5., 6.]]
    rows = {row['group']: row for row in swap.metric_rows('fixture', sites, values,
                                                         groups | {'empty': np.zeros(4, dtype=bool)})}
    all_sites = rows['all']
    assert (all_sites['n'], all_sites['n_documents'], all_sites['suggestion_hit_rate']) == (4, 2, .25)
    assert [all_sites[f'ce_{key}'] for key in swap.VARIANTS] == [2.5, 3.5, 4.5]
    assert [all_sites[key] for key in ('m_U_minus_E', 'm_O_minus_U', 'm_O_minus_E')] == [1., .75, 1.75]
    assert all_sites['O_to_E_flip_denominator'] == 2 and all_sites['O_to_E_flip_rate'] == .5
    assert all_sites['U_to_E_flip_denominator'] == 2 and all_sites['U_to_E_flip_rate'] == 1.
    assert rows['empty']['ce_O'] is None and rows['empty']['n_documents'] == 0
    assert rows['C']['O_to_E_flip_denominator'] == 0 and rows['C']['O_to_E_flip_rate'] is None
