from unittest.mock import Mock

import numpy as np
import pytest
import torch

import e76_focus
import e76_probe as probe
from test_e76_focus import TOKENS, config, one_thread, pair


def test_seen_tail_buckets_are_causal_and_include_current_input():
    words = np.array([[1, 2, 1, 2, 2, 3, 1, 3, 1]], dtype=np.uint16)
    groups = np.array([0, 2, 2, 2])
    masks = probe.bucket_masks(probe.trainer.data.test_masks(words, groups, batch=1))
    # At position 3 the target equals the current token. The prior 1->2 does
    # not count as 2->2. At position 7 the prior 3->1 does count.
    expected = {'tail_first': [0, 4], 'tail_seen': [1, 2, 3, 5, 6, 7],
                'B': [1, 3, 5, 6], 'C': [2, 7]}
    for bucket, offsets in expected.items():
        np.testing.assert_array_equal(np.flatnonzero(masks[bucket][0]), offsets)
    assert not masks['common'].any() and masks['all'].all()


def test_bucket_document_sums_match_archived_columns_in_fp64():
    words = np.array([[1, 2, 1, 2, 2, 3, 1, 3, 1],
                      [1, 0, 1, 0, 2, 3, 2, 3, 1]], dtype=np.uint16)
    groups = np.array([0, 2, 2, 2])
    archived_masks = probe.trainer.data.test_masks(words, groups, batch=1)
    masks = probe.bucket_masks(archived_masks)
    loss = np.array([[2**24, 1, 2, 4, 8, 16, 32, 64],
                     [1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.float32)
    actual = probe.bucket_document_sums(loss, dict(reversed(list(masks.items()))))
    archived = probe.nr.document_sums(loss, archived_masks)
    columns = [probe.nr.BUCKETS.index(name) for name in
               ('all', 'common', 'tail_first', 'tail_seen', 'tail_separate', 'tail_linked')]
    assert actual.shape == (2, 6) and actual.dtype == np.float64
    np.testing.assert_array_equal(actual, archived[:, columns])
    np.testing.assert_array_equal(actual[0], [2**24 + 127, 0, 2**24 + 8, 119, 53, 66])


@pytest.fixture
def active():
    cfg = config()
    _, model = pair(cfg)
    focus = model.adapters[cfg['focus']['layer']].focus
    initial = e76_focus.initial_coefficients(cfg['focus']['gate'], model.base.dim)
    return model.eval(), focus, initial


@torch.no_grad()
def test_policies_change_predictions_and_restore_factual(active):
    model, focus, initial = active
    focus.projection.weight.copy_(torch.arange(focus.projection.weight.numel()).reshape_as(focus.projection.weight) * .04)
    focus.b.add_(1.75)
    expected = model(TOKENS)['logits']
    before = {name: value.clone() for name, value in model.state_dict().items()}
    outputs = []
    for policy in probe.POLICIES:
        actual, _ = probe.predict_policy(model, TOKENS, focus, initial, policy)
        outputs.append(actual)
        probe.trainer.verify_tree(model(TOKENS)['logits'], expected)
    probe.trainer.verify_tree(outputs[0], expected)
    for i, actual in enumerate(outputs):
        for previous in outputs[:i]:
            assert (actual - previous).abs().max() > 1e-6
    probe.trainer.verify_tree(dict(model.state_dict()), before)


def test_verify_state_compares_cpu_values_exactly():
    before = {'weight': torch.tensor([1.]), 'buffer': torch.tensor([2.])}
    model = Mock()
    # Stand-ins expose the device-to-host call without allocating on CUDA.
    live = {name: Mock() for name in before}
    model.state_dict.return_value = live
    for name, value in before.items():
        live[name].detach.return_value.cpu.return_value = value.clone()
    probe.verify_state(model, before)
    for value in live.values():
        value.detach.assert_called_once_with()
        value.detach.return_value.cpu.assert_called_once_with()

    live['buffer'].detach.return_value.cpu.return_value[0] += torch.finfo(torch.float32).eps * 2
    with pytest.raises(AssertionError):
        probe.verify_state(model, before)


@torch.no_grad()
def test_side_reversal_matches_full_reversal_only_on_selected_side(active):
    model, focus, initial = active
    weight = focus.projection.weight
    weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .04)
    focus.b.add_(1.75)

    def capture(policy):
        calls = []

        def record(module, args, output):
            calls.append(output)

        with focus.register_forward_hook(record):
            _, (gate, _) = probe.predict_policy(model, TOKENS, focus, initial, policy)
        (q, k), = calls
        return q, k, gate

    factual_q, factual_k, factual_gate = capture('factual')
    reversed_q, reversed_k, _ = capture('reverse')
    q_only, kept_k, q_gate = capture('reverse_q')
    kept_q, k_only, k_gate = capture('reverse_k')
    assert (q_only - factual_q).abs().max() > 1e-6
    assert (k_only - factual_k).abs().max() > 1e-6
    torch.testing.assert_close(q_only, reversed_q, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(k_only, reversed_k, atol=1e-7, rtol=1e-6)
    probe.trainer.verify_tree((kept_q, kept_k, q_gate, k_gate),
                              (factual_q, factual_k, factual_gate, factual_gate))


@torch.no_grad()
def test_identical_branches_have_no_gate_effect(active):
    model, focus, initial = active
    first, second = focus.projection.weight.chunk(2)
    first.copy_(torch.arange(first.numel()).reshape_as(first) * .07)
    second.copy_(first)
    focus.b.add_(2.)
    factual, _ = probe.predict_policy(model, TOKENS, focus, initial, 'factual')
    for policy in ('equal', 'reverse', 'start'):
        actual, _ = probe.predict_policy(model, TOKENS, focus, initial, policy)
        torch.testing.assert_close(actual, factual, atol=2e-6, rtol=2e-6)
    off, _ = probe.predict_policy(model, TOKENS, focus, initial, 'off')
    assert (off - factual).abs().max() > 1e-6


@torch.no_grad()
def test_zero_initialized_branches_are_exact_for_every_policy(active):
    model, focus, initial = active
    expected = model(TOKENS)['logits']
    for policy in probe.POLICIES:
        actual, _ = probe.predict_policy(model, TOKENS, focus, initial, policy)
        probe.trainer.verify_tree(actual, expected)
    for row in probe.branch_rows('fixture', focus):
        assert row['cosine'] is None and row['difference_over_mean_norm'] is None


def test_gate_document_moments_recombine_with_empty_support():
    values = np.broadcast_to(np.array([[.125, .25], [.5, .875]]), (len(probe.GATE_CHANNELS), 2, 2))
    mask = np.array([[True, False], [True, True]])
    masks = {key: (np.zeros_like(mask) if key == 'common' else mask) for key in probe.BUCKETS}
    counts = np.stack([selected.sum(-1) for selected in masks.values()], axis=-1)
    sums, m2 = probe.gate_moments(values, masks, counts)
    all_row, empty, *_ = probe.gate_rows('fixture', counts, sums, m2)
    assert all_row['n'] == 3 and all_row['g_mean'] == pytest.approx(values[0][mask].mean())
    assert all_row['g_std'] == pytest.approx(values[0][mask].std())
    assert empty['n'] == 0 and empty['g_mean'] is None and empty['g_std'] is None
