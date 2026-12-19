from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from model import LM, _swiglu_hidden_dim, pointer_logp


def test_shapes_parts_init_and_swiglu_width() -> None:
    assert _swiglu_hidden_dim(256) == 704
    assert _swiglu_hidden_dim(128) == 384
    assert _swiglu_hidden_dim(64) == 192
    assert _swiglu_hidden_dim(48) == 128
    assert _swiglu_hidden_dim(32) == 128

    x = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], dtype=torch.long)
    y = torch.tensor([[2, 3, 4, 5, 6, 7], [5, 4, 3, 2, 1, 0]], dtype=torch.long)

    for parts in (0, 1, 4):
        m = LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=parts, rank=16)
        assert m.blocks[0].ffn.hidden_dim == 128

        h, base_logp, scores, route = m(x, y)
        assert h.shape == (2, 6, 32)
        assert base_logp.shape == (2, 6)
        assert base_logp.dtype == torch.float32
        assert torch.isfinite(base_logp).all()
        assert (base_logp <= 0.0).all()

        if parts == 0:
            assert scores is None
            assert route is None
            with pytest.raises(RuntimeError):
                m.memory(h)
        else:
            assert scores is not None and scores.shape == (2, parts, 6, 6)
            assert route is not None and route.shape == (2, 6, parts + 1)
            assert torch.equal(m.mem_slope, torch.zeros(parts))
            expected_bias = torch.zeros(parts + 1)
            expected_bias[0] = 2.0
            assert torch.equal(m.route_head.bias, expected_bias)

            # Strict upper triangle (j > t) is -inf; diagonal and lower (j <= t) are finite.
            upper = torch.triu(torch.ones((6, 6), dtype=torch.bool), diagonal=1)
            tril = ~upper
            assert torch.isneginf(scores[:, :, upper]).all()
            assert torch.isfinite(scores[:, :, tril]).all()

            ptr = pointer_logp(scores, x, y)
            assert ptr.shape == (2, 6, parts)
            assert ptr.dtype == torch.float32


@pytest.mark.parametrize("parts", [0, 4])
def test_causality_fixed_prefix_changed_future(parts: int) -> None:
    m = LM(vocab=40, dim=32, layers=2, heads=4, span=16, parts=parts, rank=16)
    prefix_len = 5

    x1 = torch.tensor(
        [
            [3, 7, 1, 7, 9, 2, 4, 8, 11, 15],
            [8, 2, 5, 2, 6, 9, 10, 1, 14, 3],
        ],
        dtype=torch.long,
    )
    y1 = torch.tensor(
        [
            [7, 1, 7, 9, 3, 4, 8, 11, 15, 0],
            [2, 5, 2, 6, 8, 10, 1, 14, 3, 4],
        ],
        dtype=torch.long,
    )
    # Keep prefix [:5] identical and alter every future token [5:].
    x2 = x1.clone()
    y2 = y1.clone()
    x2[:, prefix_len:] = (x1[:, prefix_len:] + 13) % 40
    y2[:, prefix_len:] = (y1[:, prefix_len:] + 17) % 40

    h1, base1, scores1, route1 = m(x1, y1)
    h2, base2, scores2, route2 = m(x2, y2)

    assert torch.allclose(h1[:, :prefix_len], h2[:, :prefix_len], atol=1e-5)
    assert torch.allclose(base1[:, :prefix_len], base2[:, :prefix_len], atol=1e-5)

    if parts > 0:
        assert scores1 is not None and scores2 is not None
        assert route1 is not None and route2 is not None
        p_upper = torch.triu(torch.ones((prefix_len, prefix_len), dtype=torch.bool), diagonal=1)
        p_tril = ~p_upper
        s1_pre = scores1[:, :, :prefix_len, :prefix_len]
        s2_pre = scores2[:, :, :prefix_len, :prefix_len]
        assert torch.isneginf(s1_pre[:, :, p_upper]).all()
        assert torch.isneginf(s2_pre[:, :, p_upper]).all()
        assert torch.allclose(s1_pre[:, :, p_tril], s2_pre[:, :, p_tril], atol=1e-5)
        assert torch.allclose(route1[:, :prefix_len], route2[:, :prefix_len], atol=1e-5)

        ptr1 = pointer_logp(scores1, x1, y1)
        ptr2 = pointer_logp(scores2, x2, y2)
        finite_mask = torch.isfinite(ptr1[:, :prefix_len])
        assert torch.equal(finite_mask, torch.isfinite(ptr2[:, :prefix_len]))
        assert torch.allclose(
            ptr1[:, :prefix_len][finite_mask],
            ptr2[:, :prefix_len][finite_mask],
            atol=1e-5,
        )


def test_pointer_logp_repeated_tokens_sum_and_visibility() -> None:
    # Scores [B=1, E=2, T=4, T=4] with -inf strictly above diagonal.
    neg_inf = float("-inf")
    scores = torch.tensor(
        [
            [
                [
                    [0.5, neg_inf, neg_inf, neg_inf],
                    [1.2, -0.3, neg_inf, neg_inf],
                    [0.4, -0.5, 1.1, neg_inf],
                    [-0.2, 0.9, 0.1, 0.3],
                ],
                [
                    [-0.1, neg_inf, neg_inf, neg_inf],
                    [-0.4, 0.8, neg_inf, neg_inf],
                    [1.5, 0.2, -0.3, neg_inf],
                    [0.7, -0.6, 0.4, 1.0],
                ],
            ]
        ],
        dtype=torch.float32,
    )
    # Token 5 repeats at j=0 and j=2; token 7 at j=1; token 9 only at j=3 (future for t<3).
    x = torch.tensor([[5, 7, 5, 9]], dtype=torch.long)
    y = torch.tensor([[5, 9, 5, 7]], dtype=torch.long)

    got = pointer_logp(scores, x, y)  # [1, 4, 2]
    assert got.shape == (1, 4, 2)
    assert got.dtype == torch.float32

    # Reference computation in float64 per (e, t).
    probs = torch.softmax(scores.double(), dim=-1)  # [1, 2, 4, 4]
    for e in range(2):
        # t=0, y=5 matches j=0 (diagonal) -> prob=1 -> logp=0.
        assert torch.allclose(got[0, 0, e], torch.tensor(0.0), atol=1e-6)
        # t=1, y=9 only occurs at j=3 > 1 -> invisible -> -inf.
        assert torch.isneginf(got[0, 1, e])
        # t=2, y=5 matches BOTH j=0 and j=2 -> log(p[0] + p[2]).
        expected_t2 = math.log(float(probs[0, e, 2, 0] + probs[0, e, 2, 2]))
        assert torch.allclose(got[0, 2, e], torch.tensor(expected_t2, dtype=torch.float32), atol=1e-6)
        # t=3, y=7 matches j=1 -> log(p[1]).
        expected_t3 = math.log(float(probs[0, e, 3, 1]))
        assert torch.allclose(got[0, 3, e], torch.tensor(expected_t3, dtype=torch.float32), atol=1e-6)


def test_no_match_mixture_backward_without_nan() -> None:
    m = LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=4, rank=16)

    # Case 1: ZERO matches anywhere (x in 0..7, y in 16..23).
    x_nomatch = torch.tensor([[0, 1, 2, 3, 4, 5], [7, 6, 5, 4, 3, 2]], dtype=torch.long)
    y_nomatch = torch.tensor([[16, 17, 18, 19, 20, 21], [22, 23, 24, 25, 26, 27]], dtype=torch.long)

    _, base_lp, scores, route = m(x_nomatch, y_nomatch)
    assert scores is not None and route is not None
    ptr_lp = pointer_logp(scores, x_nomatch, y_nomatch)
    assert torch.isneginf(ptr_lp).all()

    log_w = F.log_softmax(route.float(), dim=-1)
    comp = torch.cat([base_lp.unsqueeze(-1), ptr_lp], dim=-1)
    mix_nll = -torch.logsumexp(log_w + comp, dim=-1).mean()
    assert torch.isfinite(mix_nll)
    mix_nll.backward()

    for name, p in m.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
    assert m.tok_emb.weight.grad.abs().sum() > 0
    assert m.route_head.bias.grad.abs().sum() > 0

    # Case 2: Mixed batch (some positions match repeated tokens, others have no match).
    m.zero_grad(set_to_none=True)
    x_mix = torch.tensor([[1, 2, 1, 3, 4, 2], [5, 6, 7, 5, 8, 9]], dtype=torch.long)
    y_mix = torch.tensor([[20, 1, 21, 1, 22, 2], [23, 24, 5, 25, 5, 26]], dtype=torch.long)
    _, base_lp2, scores2, route2 = m(x_mix, y_mix)
    assert scores2 is not None and route2 is not None
    ptr_lp2 = pointer_logp(scores2, x_mix, y_mix)
    assert torch.isneginf(ptr_lp2).any() and torch.isfinite(ptr_lp2).any()

    mix_nll2 = -torch.logsumexp(
        F.log_softmax(route2.float(), dim=-1) + torch.cat([base_lp2.unsqueeze(-1), ptr_lp2], dim=-1),
        dim=-1,
    ).mean()
    mix_nll2.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
    assert m.mem_q.weight.grad.abs().sum() > 0
    assert m.mem_k.weight.grad.abs().sum() > 0
    assert m.mem_slope.grad.abs().sum() > 0


def test_backbone_init_parity_same_seed_across_parts() -> None:
    saved = torch.get_rng_state()
    try:
        m0 = LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=0, rank=16)
        torch.set_rng_state(saved)
        m1 = LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=1, rank=16)
        torch.set_rng_state(saved)
        m4 = LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=4, rank=16)
    finally:
        torch.set_rng_state(saved)

    sd0 = m0.state_dict()
    sd1 = m1.state_dict()
    sd4 = m4.state_dict()
    for key, val0 in sd0.items():
        assert torch.equal(val0, sd1[key]), f"mismatch on {key} between parts=0 and parts=1"
        assert torch.equal(val0, sd4[key]), f"mismatch on {key} between parts=0 and parts=4"

    x = torch.tensor([[1, 4, 2, 9]], dtype=torch.long)
    y = torch.tensor([[4, 2, 9, 1]], dtype=torch.long)
    h0, b0, _, _ = m0(x, y)
    h1, b1, _, _ = m1(x, y)
    h4, b4, _, _ = m4(x, y)
    assert torch.equal(h0, h1) and torch.equal(h0, h4)
    assert torch.equal(b0, b1) and torch.equal(b0, b4)


def test_tied_weights_and_common_distribution() -> None:
    m = LM(vocab=24, dim=32, layers=1, heads=4, span=16, parts=0, rank=16)
    assert m.lm_head.weight is m.tok_emb.weight
    assert m.lm_head.weight.data_ptr() == m.tok_emb.weight.data_ptr()

    # Tied weight is counted only once in parameters().
    param_ids = [id(p) for p in m.parameters()]
    assert len(param_ids) == len(set(param_ids))

    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    y = torch.tensor([[2, 3, 4]], dtype=torch.long)
    h = m.encode(x)
    lp_before = m.common(h, y)

    # Full vocab probabilities sum to 1 at every position.
    all_v = torch.arange(24, dtype=torch.long)
    all_lp = torch.stack([m.common(h, torch.full_like(y, int(v))) for v in all_v], dim=-1)
    assert torch.allclose(torch.exp(all_lp).sum(dim=-1), torch.ones_like(lp_before), atol=1e-5)

    # Mutating tok_emb immediately changes common() output via tied lm_head.
    with torch.no_grad():
        m.tok_emb.weight[2] += 1.5
    lp_after = m.common(h, y)
    assert not torch.allclose(lp_before, lp_after)


def test_divisibility_config_and_runtime_errors() -> None:
    with pytest.raises(ValueError):
        LM(vocab=32, dim=30, layers=2, heads=4, span=16, parts=4, rank=16)  # dim % heads != 0
    with pytest.raises(ValueError):
        LM(vocab=32, dim=12, layers=2, heads=4, span=16, parts=4, rank=16)  # odd head_dim=3
    with pytest.raises(ValueError):
        LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=4, rank=10)  # rank % parts != 0
    with pytest.raises(ValueError):
        LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=4, rank=2)  # rank < parts
    with pytest.raises(ValueError):
        LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=-1, rank=16)
    with pytest.raises(ValueError):
        LM(vocab=0, dim=32, layers=2, heads=4, span=16, parts=0, rank=16)

    m = LM(vocab=16, dim=32, layers=1, heads=4, span=8, parts=2, rank=8)
    with pytest.raises(ValueError):
        m.encode(torch.zeros((1, 9), dtype=torch.long))  # T > span
    with pytest.raises(ValueError):
        m.encode(torch.tensor([[0, 16]], dtype=torch.long))  # out-of-range id
    with pytest.raises(TypeError):
        m.encode(torch.zeros((1, 4), dtype=torch.float32))


def test_bf16_autocast_forward_and_backward() -> None:
    m = LM(vocab=32, dim=32, layers=2, heads=4, span=16, parts=4, rank=16)
    x = torch.tensor([[1, 2, 1, 3, 4, 2]], dtype=torch.long)
    y = torch.tensor([[2, 1, 15, 1, 16, 2]], dtype=torch.long)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h, base_lp, scores, route = m(x, y)
        assert scores is not None and route is not None
        ptr_lp = pointer_logp(scores, x, y)
        assert base_lp.dtype == torch.float32
        assert ptr_lp.dtype == torch.float32

        comp = torch.cat([base_lp.unsqueeze(-1), ptr_lp], dim=-1)
        loss = -torch.logsumexp(F.log_softmax(route.float(), dim=-1) + comp, dim=-1).mean()

    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"
