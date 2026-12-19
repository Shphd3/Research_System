from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import pytest
import torch

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from nested_moe import NestedMoE


def _make_module(
    *,
    basis: torch.Tensor | None = None,
    out_dim: int = 2,
    key_dim: int = 2,
    max_experts: int = 3,
    min_support: int = 2,
    threshold: float = 2.0,
    similarity: float = 0.8,
    history_size: int = 8,
) -> NestedMoE:
    if basis is None:
        basis = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
    return NestedMoE(
        basis=basis,
        out_dim=out_dim,
        key_dim=key_dim,
        max_experts=max_experts,
        min_support=min_support,
        threshold=threshold,
        similarity=similarity,
        history_size=history_size,
    )


def test_same_batch_deduplication_does_not_trigger() -> None:
    model = _make_module(min_support=2, threshold=2.0, similarity=0.8, history_size=6)

    # Four similar hard misses in the SAME observe batch provide support=1 (< 2).
    keys_b1 = torch.tensor([[1.0, 0.0], [2.0, 0.0], [1.0, 0.1], [3.0, 0.0]])
    nll_b1 = torch.tensor([3.0, 4.0, 2.5, 2.0])
    assert model.observe(keys_b1, nll_b1) is None
    assert model.num_experts == 0
    assert model.history_len == 4

    # A second distinct batch completes min_support=2 and prunes all covered candidates.
    keys_b2 = torch.tensor([[1.0, 0.0]])
    nll_b2 = torch.tensor([2.0])
    assert model.observe(keys_b2, nll_b2) == 0
    assert model.num_experts == 1
    assert model.history_len == 0
    assert torch.allclose(model.prototypes[0], torch.tensor([1.0, 0.0]))


def test_trigger_max_support_beats_earlier_center() -> None:
    model = _make_module(min_support=2, threshold=2.0, similarity=0.7, history_size=8)

    # Batch 1 and Batch 2 are orthogonal, so neither reaches support 2 yet.
    assert model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([3.0])) is None
    assert model.observe(torch.tensor([[0.0, 1.0]]), torch.tensor([3.0])) is None

    # Batch 3 bridges both (cos = 1/sqrt(2) ~= 0.7071 >= 0.7), giving support=3 vs 2.
    assert model.observe(torch.tensor([[1.0, 1.0]]), torch.tensor([3.0])) == 0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    assert torch.allclose(model.prototypes[0], torch.tensor([inv_sqrt2, inv_sqrt2]), atol=1e-6)
    assert model.history_len == 0


def test_trigger_tie_break_max_one_per_call_and_noop_calls() -> None:
    model = _make_module(max_experts=3, min_support=2, threshold=2.0, similarity=0.8, history_size=8)

    cluster_a = torch.tensor([1.0, 0.0])
    cluster_b = torch.tensor([0.0, 1.0])
    pair = torch.stack([cluster_a, cluster_b], dim=0)
    high_nll = torch.tensor([3.0, 3.0])

    assert model.observe(pair, high_nll) is None
    # Both A and B reach support=2; earliest (A) registers first, at most 1 per call.
    assert model.observe(pair, high_nll) == 0
    assert model.num_experts == 1
    assert torch.allclose(model.prototypes[0], cluster_a)
    assert model.history_len == 2

    # Empty or non-qualifying observe calls must not spuriously register B.
    assert model.observe(torch.empty((0, 2)), torch.empty((0,))) is None
    assert model.observe(cluster_a.unsqueeze(0), torch.tensor([5.0])) is None  # already routed
    assert model.observe(cluster_b.unsqueeze(0), torch.tensor([1.0])) is None  # below threshold
    assert model.observe(torch.zeros((1, 2)), torch.tensor([5.0])) is None  # zero key
    assert model.num_experts == 1

    # Next qualifying batch triggers B as expert 1.
    assert model.observe(cluster_b.unsqueeze(0), torch.tensor([3.0])) == 1
    assert model.num_experts == 2
    assert torch.allclose(model.prototypes[1], cluster_b)
    assert model.history_len == 0


def test_history_size_eviction() -> None:
    model = _make_module(key_dim=3, min_support=2, threshold=2.0, similarity=0.9, history_size=2)

    key_a = torch.tensor([[1.0, 0.0, 0.0]])
    keys_bc = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    assert model.observe(key_a, torch.tensor([3.0])) is None
    # Two new hard misses evict key_a from the 2-row history window.
    assert model.observe(keys_bc, torch.tensor([3.0, 3.0])) is None
    assert model.history_len == 2

    # Re-observing key_a only has 1 batch in history now, so it must not trigger yet.
    assert model.observe(key_a, torch.tensor([3.0])) is None
    assert model.num_experts == 0

    # One more batch with key_a now reaches support=2 inside the 2-row window.
    assert model.observe(key_a, torch.tensor([3.0])) == 0
    assert model.num_experts == 1


def test_routing_earliest_match_prevents_stealing_and_scale_invariance() -> None:
    model = _make_module(max_experts=2, min_support=2, threshold=2.0, similarity=0.5, history_size=8)

    # Register expert 0 at [1, 0], then expert 1 at [0, 1].
    for _ in range(2):
        model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([3.0]))
    for _ in range(2):
        model.observe(torch.tensor([[0.0, 1.0]]), torch.tensor([3.0]))
    assert model.num_experts == 2

    # [0.6, 0.8] has cos=0.6 with expert 0 and cos=0.8 with expert 1; earliest (0) must win.
    queries = torch.tensor(
        [
            [0.6, 0.8],
            [6.0, 8.0],  # positive scale invariance
            [0.4, math.sqrt(1.0 - 0.16)],  # only matches expert 1
            [-1.0, 0.0],  # below threshold for both
        ]
    )
    ids = model.route(queries)
    assert ids.dtype == torch.long
    assert torch.equal(ids, torch.tensor([0, 0, 1, -1], dtype=torch.long))


def test_nll_and_cosine_thresholds() -> None:
    model = _make_module(min_support=2, threshold=2.0, similarity=0.8, history_size=8)

    # Strictly below NLL threshold is ignored across batches.
    assert model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([1.99])) is None
    assert model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([1.99])) is None
    assert model.history_len == 0
    assert model.num_experts == 0

    # Exactly at NLL threshold is accepted.
    assert model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([2.0])) is None
    assert model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([2.0])) == 0

    # Cosine boundary: 0.79 misses, 0.80 hits.
    below = torch.tensor([[0.79, math.sqrt(1.0 - 0.79 * 0.79)]])
    at_thresh = torch.tensor([[0.8, 0.6]])
    assert torch.equal(model.route(below), torch.tensor([-1], dtype=torch.long))
    assert torch.equal(model.route(at_thresh), torch.tensor([0], dtype=torch.long))


def test_zero_keys_never_match_or_register() -> None:
    model = _make_module(min_support=2, threshold=1.0, similarity=0.5, history_size=8)

    for _ in range(2):
        model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([3.0]))
    assert model.num_experts == 1

    zero_keys = torch.zeros((2, 2))
    assert torch.equal(model.route(zero_keys), torch.tensor([-1, -1], dtype=torch.long))

    shared = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    features = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    output, ids = model(shared, features, zero_keys)
    assert torch.equal(ids, torch.tensor([-1, -1], dtype=torch.long))
    assert torch.equal(output, shared)

    for _ in range(3):
        assert model.observe(zero_keys, torch.tensor([10.0, 10.0])) is None
    assert model.num_experts == 1
    assert model.history_len == 0


def test_capacity_limit_does_not_replace() -> None:
    model = _make_module(key_dim=3, max_experts=2, min_support=2, threshold=2.0, similarity=0.8)

    for key in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
        k = torch.tensor([key])
        assert model.observe(k, torch.tensor([3.0])) is None
        assert model.observe(k, torch.tensor([3.0])) in (0, 1)
    assert model.num_experts == 2

    protos_before = model.prototypes.clone()
    key_c = torch.tensor([[0.0, 0.0, 1.0]])
    for _ in range(3):
        assert model.observe(key_c, torch.tensor([5.0])) is None

    assert model.num_experts == 2
    assert torch.equal(model.prototypes, protos_before)
    assert torch.equal(
        model.route(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        torch.tensor([0, 1, -1], dtype=torch.long),
    )


def test_prediction_continuity_and_static_parameters_on_expansion() -> None:
    model = _make_module(max_experts=3, min_support=2, threshold=2.0, similarity=0.8)
    params_before = list(model.parameters())
    delta_id_before = id(model.delta)

    shared = torch.tensor([[1.5, -0.5], [0.25, 2.0]])
    features = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    out_before, ids_before = model(shared, features, keys)
    assert torch.equal(ids_before, torch.tensor([-1, -1], dtype=torch.long))
    assert torch.equal(out_before, shared)

    assert model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([3.0])) is None
    assert model.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([3.0])) == 0

    params_after = list(model.parameters())
    assert len(params_after) == 1
    assert params_after[0] is params_before[0]
    assert id(model.delta) == delta_id_before

    out_after, ids_after = model(shared, features, keys)
    assert torch.equal(ids_after, torch.tensor([0, -1], dtype=torch.long))
    assert torch.equal(out_after, out_before)


def test_forward_math_and_gradient_isolation() -> None:
    basis = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]])
    model = _make_module(
        basis=basis,
        out_dim=2,
        key_dim=2,
        max_experts=4,
        min_support=2,
        threshold=1.0,
        similarity=0.8,
        history_size=6,
    )

    # Register expert 0 ([1, 0]) and expert 1 ([0, 1]).
    for key in ([1.0, 0.0], [0.0, 1.0]):
        k = torch.tensor([key])
        model.observe(k, torch.tensor([2.0]))
        model.observe(k, torch.tensor([2.0]))
    assert model.num_experts == 2

    with torch.no_grad():
        model.delta[0].copy_(torch.tensor([[1.0, 2.0], [-1.0, 0.5]]))
        model.delta[1].copy_(torch.tensor([[3.0, -2.0], [0.5, 4.0]]))

    # Rows 0 and 2 hit expert 0; row 1 misses; expert 1 and slots 2, 3 are unselected.
    shared = torch.tensor([[0.5, -1.0], [2.0, 3.0], [-0.5, 1.5]], requires_grad=True)
    features = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [-1.0, 0.5, 2.0]], requires_grad=True)
    keys = torch.tensor([[1.0, 0.0], [0.0, 0.0], [2.0, 0.0]])

    output, ids = model(shared, features, keys)
    assert torch.equal(ids, torch.tensor([0, -1, 0], dtype=torch.long))

    expected_0 = shared[0].detach() + (features[0].detach() @ basis) @ model.delta[0].detach().T
    expected_1 = shared[1].detach()
    expected_2 = shared[2].detach() + (features[2].detach() @ basis) @ model.delta[0].detach().T
    expected = torch.stack([expected_0, expected_1, expected_2], dim=0)
    assert torch.allclose(output, expected)

    weights = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    loss = (output * weights).sum()
    loss.backward()

    assert shared.grad is not None
    assert torch.allclose(shared.grad, weights)

    assert features.grad is not None
    expected_feat_grad_0 = (weights[0] @ model.delta[0].detach()) @ basis.T
    expected_feat_grad_2 = (weights[2] @ model.delta[0].detach()) @ basis.T
    assert torch.allclose(features.grad[0], expected_feat_grad_0)
    assert torch.equal(features.grad[1], torch.zeros(3))
    assert torch.allclose(features.grad[2], expected_feat_grad_2)

    assert model.delta.grad is not None
    expected_delta_grad_0 = torch.tensor([[9.0, -4.0], [14.0, -4.0]])
    assert torch.allclose(model.delta.grad[0], expected_delta_grad_0)
    # Unselected registered expert (1) and unregistered slots (2, 3) receive exact zero grad.
    assert torch.equal(model.delta.grad[1:], torch.zeros((3, 2, 2)))

    # When no row hits any expert, delta receives no gradient while shared still backprops.
    model.zero_grad(set_to_none=True)
    shared_miss = torch.tensor([[1.0, 2.0]], requires_grad=True)
    features_miss = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    out_miss, ids_miss = model(shared_miss, features_miss, torch.tensor([[-1.0, 0.0]]))
    assert torch.equal(ids_miss, torch.tensor([-1], dtype=torch.long))
    out_miss.sum().backward()
    assert shared_miss.grad is not None
    assert torch.equal(shared_miss.grad, torch.ones((1, 2)))
    assert model.delta.grad is None


def test_state_dict_roundtrip_restores_experts_queue_and_batches() -> None:
    basis_a = torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.5, -0.5]])
    m1 = _make_module(basis=basis_a, max_experts=3, min_support=2, threshold=2.0, similarity=0.8)

    # Register expert 0 and modify its residual weights.
    assert m1.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([3.0])) is None
    assert m1.observe(torch.tensor([[1.0, 0.0]]), torch.tensor([3.0])) == 0
    with torch.no_grad():
        m1.delta[0].copy_(torch.tensor([[0.5, -1.0], [2.0, 0.25]]))

    # Queue one pending hard miss for a second cluster (batch step 3).
    assert m1.observe(torch.tensor([[0.0, 1.0]]), torch.tensor([3.0])) is None
    assert m1.num_experts == 1
    assert m1.history_len == 1
    assert m1.observe_step == 3

    saved = {k: v.clone() for k, v in m1.state_dict().items()}

    # Load into a fresh module with a different initial basis.
    basis_other = torch.tensor([[9.0, 9.0], [9.0, 9.0], [9.0, 9.0]])
    m2 = _make_module(basis=basis_other, max_experts=3, min_support=2, threshold=2.0, similarity=0.8)
    m2.load_state_dict(saved)

    shared = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    features = torch.tensor([[1.0, 1.0, 1.0], [2.0, -1.0, 0.5]])
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    out1, ids1 = m1(shared, features, keys)
    out2, ids2 = m2(shared, features, keys)
    assert torch.equal(ids1, ids2)
    assert torch.equal(out1, out2)
    assert m2.history_len == 1
    assert m2.observe_step == 3

    # One more observe call on m2 completes support=2 for [0, 1].
    assert m2.observe(torch.tensor([[0.0, 1.0]]), torch.tensor([3.0])) == 1
    assert m2.num_experts == 2

    # Explicitly check batch-ID continuity when observe_step == 1 at save time:
    # if observe_step were reset to 0 on restore, the next call would reuse batch 1 and fail.
    m3 = _make_module(max_experts=2, min_support=2, threshold=2.0, similarity=0.8)
    assert m3.observe(torch.tensor([[0.0, 1.0]]), torch.tensor([3.0])) is None
    assert m3.observe_step == 1
    m4 = _make_module(max_experts=2, min_support=2, threshold=2.0, similarity=0.8)
    m4.load_state_dict({k: v.clone() for k, v in m3.state_dict().items()})
    assert m4.observe(torch.tensor([[0.0, 1.0]]), torch.tensor([3.0])) == 0


def test_no_leakage_and_eval_forbids_observe() -> None:
    # Forward and route must not accept loss, labels, or rarity arguments.
    assert list(inspect.signature(NestedMoE.forward).parameters.keys()) == [
        "self",
        "shared",
        "features",
        "keys",
    ]
    assert list(inspect.signature(NestedMoE.route).parameters.keys()) == ["self", "keys"]

    model = _make_module(min_support=2, threshold=2.0, similarity=0.8)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}

    shared = torch.tensor([[1.0, 2.0]])
    features = torch.tensor([[1.0, 0.0, 1.0]])
    keys = torch.tensor([[1.0, 0.0]])

    _ = model.route(keys)
    _ = model(shared, features, keys)
    for k, v in model.state_dict().items():
        assert torch.equal(v, snapshot[k])

    # Eval mode strictly rejects observe(), even on empty batches.
    model.eval()
    with pytest.raises(RuntimeError):
        model.observe(keys, torch.tensor([5.0]))
    with pytest.raises(RuntimeError):
        model.observe(torch.empty((0, 2)), torch.empty((0,)))
    for k, v in model.state_dict().items():
        assert torch.equal(v, snapshot[k])

    # Switching back to train mode re-enables observe().
    model.train()
    assert model.observe(keys, torch.tensor([5.0])) is None
    assert model.history_len == 1


def test_config_shape_nonfinite_and_empty_batch_validation() -> None:
    valid_basis = torch.eye(3, 2)

    # Invalid constructor arguments.
    with pytest.raises(TypeError):
        _make_module(basis=[[1.0, 0.0]])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _make_module(basis=torch.ones((3, 2), dtype=torch.long))
    with pytest.raises(ValueError):
        _make_module(basis=torch.ones((3,)))
    with pytest.raises(ValueError):
        _make_module(basis=torch.empty((0, 2)))
    with pytest.raises(ValueError):
        _make_module(basis=torch.tensor([[1.0, float("nan")], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        _make_module(basis=torch.tensor([[1.0, float("inf")], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, out_dim=0)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, key_dim=0)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, max_experts=0)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, min_support=1)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, history_size=0)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, min_support=2, history_size=1)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, min_support=3, history_size=2)
    with pytest.raises(TypeError):
        _make_module(basis=valid_basis, out_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, threshold=-0.1)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, threshold=float("nan"))
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, similarity=0.0)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, similarity=1.0)
    with pytest.raises(ValueError):
        _make_module(basis=valid_basis, similarity=float("inf"))

    model = _make_module(basis=valid_basis, out_dim=2, key_dim=2)

    # Empty batch handling.
    empty_shared = torch.empty((0, 2), requires_grad=True)
    empty_features = torch.empty((0, 3))
    empty_keys = torch.empty((0, 2))
    empty_nll = torch.empty((0,))
    assert model.route(empty_keys).shape == (0,)
    empty_out, empty_ids = model(empty_shared, empty_features, empty_keys)
    assert empty_out.shape == (0, 2)
    assert empty_out.requires_grad
    assert empty_ids.shape == (0,)
    assert model.observe(empty_keys, empty_nll) is None

    # Shape, dtype, and non-finite runtime validation.
    with pytest.raises(ValueError):
        model.route(torch.tensor([1.0, 0.0]))  # 1D instead of 2D
    with pytest.raises(ValueError):
        model.route(torch.tensor([[1.0, 0.0, 0.0]]))  # wrong key_dim
    with pytest.raises(ValueError):
        model.route(torch.tensor([[float("nan"), 0.0]]))
    with pytest.raises(ValueError):
        model.route(torch.tensor([[1.0, 0.0]], dtype=torch.float64))
    with pytest.raises(TypeError):
        model.route(torch.tensor([[1, 0]], dtype=torch.long))

    with pytest.raises(ValueError):
        model(torch.zeros((2, 2)), torch.zeros((1, 3)), torch.zeros((2, 2)))
    with pytest.raises(ValueError):
        model(torch.tensor([[float("inf"), 0.0]]), torch.zeros((1, 3)), torch.zeros((1, 2)))
    with pytest.raises(ValueError):
        model(torch.zeros((1, 2)), torch.tensor([[float("nan"), 0.0, 0.0]]), torch.zeros((1, 2)))

    with pytest.raises(ValueError):
        model.observe(torch.ones((2, 2)), torch.ones((2, 1)))
    with pytest.raises(ValueError):
        model.observe(torch.ones((2, 2)), torch.ones((1,)))
    with pytest.raises(ValueError):
        model.observe(torch.ones((1, 2)), torch.tensor([float("inf")]))
    with pytest.raises(ValueError):
        model.observe(torch.ones((1, 2)), torch.tensor([-0.01]))
    with pytest.raises(ValueError):
        model.observe(torch.ones((2, 2)), torch.tensor([3.0, -1.0]))
    assert model.observe(torch.ones((1, 2)), torch.tensor([0.0])) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extreme_scale_normalization_and_zero_row(dtype: torch.dtype) -> None:
    basis = torch.eye(3, 2, dtype=dtype)
    model = _make_module(
        basis=basis,
        max_experts=2,
        min_support=2,
        threshold=2.0,
        similarity=0.9,
        history_size=4,
    )

    proto_a = torch.tensor([[1.0, 0.0]], dtype=dtype)
    high_nll = torch.tensor([3.0], dtype=dtype)
    assert model.observe(proto_a, high_nll) is None
    assert model.observe(proto_a, high_nll) == 0

    finfo = torch.finfo(dtype)
    scaled_keys = torch.tensor(
        [
            [1.0, 0.0],
            [finfo.max / 2.0, 0.0],
            [finfo.tiny * 2.0, 0.0],
        ],
        dtype=dtype,
    )
    assert torch.equal(model.route(scaled_keys), torch.tensor([0, 0, 0], dtype=torch.long))

    mixed_with_zero = torch.tensor(
        [
            [finfo.max / 2.0, 0.0],
            [0.0, 0.0],
            [finfo.tiny * 2.0, 0.0],
        ],
        dtype=dtype,
    )
    assert torch.equal(model.route(mixed_with_zero), torch.tensor([0, -1, 0], dtype=torch.long))

    # Extreme scales in observe() also normalize cleanly into unit prototypes.
    assert model.observe(torch.tensor([[0.0, finfo.max / 2.0]], dtype=dtype), high_nll) is None
    assert model.observe(torch.tensor([[0.0, finfo.tiny * 2.0]], dtype=dtype), high_nll) == 1
    assert torch.allclose(model.prototypes[1], torch.tensor([0.0, 1.0], dtype=dtype))


def test_scatter_deduplication_across_many_batches() -> None:
    model = _make_module(max_experts=2, min_support=4, threshold=2.0, similarity=0.8, history_size=8)
    key_a = torch.tensor([1.0, 0.0])
    key_b = torch.tensor([0.0, 1.0])

    # Three distinct batches with within-batch duplicates of A plus one B -> support(A)=3 (< 4).
    assert model.observe(torch.stack([key_a, key_a * 2.0]), torch.tensor([3.0, 3.0])) is None
    assert model.observe(torch.stack([key_a, key_b]), torch.tensor([3.0, 3.0])) is None
    assert model.observe(torch.stack([key_a, key_a * 3.0]), torch.tensor([3.0, 3.0])) is None
    assert model.num_experts == 0

    # Fourth distinct batch of A reaches min_support=4 and leaves B in history.
    assert model.observe(key_a.unsqueeze(0), torch.tensor([3.0])) == 0
    assert model.num_experts == 1
    assert torch.allclose(model.prototypes[0], key_a)
    assert model.history_len == 1
