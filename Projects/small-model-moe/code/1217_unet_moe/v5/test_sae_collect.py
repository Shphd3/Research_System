import numpy as np
import pytest
import torch

import sae_collect as collect
from sae_step import Stepper
from test_sae_step import fixture

INDEX = np.dtype([('shard', 'i8'), ('line', 'i8'), ('text', 'V32'), ('tokens', 'V32')])


def documents(start, count):
    ids = np.arange(start, start + count)
    rows = np.stack((ids, ids + 100), axis=1).astype(np.uint16)
    index = np.zeros(count, dtype=INDEX)
    for j, i in enumerate(ids.tolist()):
        index[j] = (0, i, i.to_bytes(32, 'little'), (i + 100).to_bytes(32, 'little'))
    return rows, index


def test_all_four_identities_prevent_cross_split_and_training_leakage():
    train, train_idx = documents(0, 1)
    fit, fit_idx = documents(10, 3)
    source, source_idx = documents(20, 3)
    target, target_idx = documents(30, 3)
    fit_idx['text'][0] = train_idx['text'][0]
    source_idx['tokens'][0] = fit_idx['tokens'][1]
    source_idx['line'][1] = fit_idx['line'][2]
    target[0] = source[2]
    target_idx['text'][1] = target_idx['text'][2]
    pools = dict(fit=(fit, fit_idx), source=(source, source_idx), target=(target, target_idx))
    kept, audit = collect.disjoint_documents(train, train_idx, pools)
    assert {key: rows.tolist() for key, rows in kept.items()} == dict(fit=[1, 2], source=[2], target=[1])
    assert audit['fit']['train_overlap'] == audit['fit']['excluded'] == 1
    assert audit['source']['matches'] == dict(text=0, tokens=1, shard_line=1, row=0)
    assert audit['target']['matches'] == dict(text=1, tokens=0, shard_line=0, row=1)


def test_frequency_rank_gram_and_sampling_respect_document_budget():
    idx = np.broadcast_to(np.arange(5), (4, 2, 5)).copy()
    val = np.zeros(idx.shape, dtype=np.float32)
    val[:, :, 0] = 1
    val[:2, :, 1] = 2
    val[0, :, 4] = 3
    frequency = collect.document_frequency(idx, val, 5)
    np.testing.assert_array_equal(frequency, [4, 2, 0, 0, 0])
    features, ranks = collect.select_features(frequency, 2, first=1, last=2)
    np.testing.assert_array_equal(features, [0, 1])
    np.testing.assert_array_equal(ranks, [1, 2])
    gram, denom = collect.cooccurrence(idx, val, [0, 1, 4], 5)
    np.testing.assert_array_equal(gram, [[8, 4, 2], [4, 4, 2], [2, 2, 2]])
    assert denom == 8
    for seed in (22, 23):
        picks, strength = collect.sample_positions(idx, val, features, frequency, 2, np.random.default_rng(seed), 'fit')
        assert len(np.unique(picks[:, 0])) == 4
        assert set(picks[:2, 0]) == {2, 3} and set(picks[2:, 0]) == {0, 1}
        assert ((16 <= picks[:, 1]) & (picks[:, 1] <= 17)).all()
        np.testing.assert_array_equal(strength, [1, 1, 2, 2])
    with pytest.raises(AssertionError, match='source'):
        collect.sample_positions(idx, val, features, frequency, 3, np.random.default_rng(22), 'source')


def test_cache_merge_and_group_measurement_keep_feature_and_target_order():
    model, rows, pos = fixture('fg', True, 16, condition='g', coupling='stack')
    stepper = Stepper(model)
    full = stepper.cache(rows, pos)
    joined = collect.merge_cache([full[:1], full[1:3], full[3:]])
    for field in collect.fields(collect.sae_step.Cache):
        torch.testing.assert_close(getattr(joined, field.name), getattr(full, field.name), atol=0, rtol=0)
    fit, source, target = joined[:2], joined[2:3], joined[3:]
    out = collect.measure_group(stepper, fit[:1], source, target, 'v', 1, 1, (0., .03))
    direct = stepper.sweep(target, (stepper.gradient(source, 'v'),), (0., .03))
    np.testing.assert_array_equal(out['improvement'], direct['improvement'].numpy())
    np.testing.assert_array_equal(out['switched'], direct['switched'].numpy())
    assert out['source_self_improvement'].shape == (1, 2, 1)
    assert out['fit_grad_norm'].shape == out['source_grad_norm'].shape == (1,)
    assert np.isclose(out['fit_cosine'][0, 0], 1.)
    two = collect.feature_gradients(stepper, joined, 'router', 2, 2)
    for i, direction in enumerate(two):
        expected = stepper.gradient(full[2 * i:2 * i + 2], 'router')
        torch.testing.assert_close(direction.grad_norm, expected.grad_norm, atol=0, rtol=0)
        torch.testing.assert_close(direction.values, expected.values, atol=0, rtol=0)
