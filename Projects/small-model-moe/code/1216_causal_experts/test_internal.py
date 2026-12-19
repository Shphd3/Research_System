from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from expert import Predictor
from internal import Internal

_RESERVED_PREFIXES = ("blocks", "norm", "tok_emb", "lm_head")
_FOUR_VARIANTS = (
    ("total", "raw", "dense"),
    ("total", "bal", "dense"),
    ("active", "raw", "gridpast1"),
    ("active", "bal", "gridpast1"),
)


def _sample_xy(
    bsz: int = 2,
    seq_len: int = 8,
    vocab: int = 32,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    return x, y


@pytest.mark.parametrize(("budget", "balance", "readout"), _FOUR_VARIANTS)
def test_four_variants_parent_init_state_dict_and_inheritance(
    budget: str,
    balance: str,
    readout: str,
) -> None:
    arm = f"intra_{budget}_{balance}_{readout}"
    kw = dict(vocab=32, dim=32, layers=4, heads=4, span=16, rank=16)

    saved = torch.get_rng_state()
    try:
        ref = Predictor(readout, **kw)
        torch.set_rng_state(saved)
        m = Internal(arm, **kw)
    finally:
        torch.set_rng_state(saved)

    assert isinstance(m, Predictor)
    assert m.arm == arm
    assert m.parts == ref.parts
    assert m.intra_layers == (1, 3)

    # All parent state_dict entries match Predictor bit-for-bit.
    ref_sd = ref.state_dict()
    m_sd = m.state_dict()
    for key, val in ref_sd.items():
        assert key in m_sd and torch.equal(val, m_sd[key]), f"parent mismatch on {key}"

    # Added parameters/buffers must not use reserved parent prefixes or duplicate parent params.
    added_keys = set(m_sd.keys()) - set(ref_sd.keys())
    for key in added_keys:
        assert not key.startswith(_RESERVED_PREFIXES), f"reserved prefix on {key}"
    param_ids = [id(p) for p in m.parameters()]
    assert len(param_ids) == len(set(param_ids))

    # Persistent counts buffer [num_moe_layers, 4] long in both raw and bal.
    assert "intra_counts" in m_sd
    assert m.intra_counts.shape == (2, 4) and m.intra_counts.dtype == torch.long
    assert torch.equal(m.intra_counts, torch.zeros((2, 4), dtype=torch.long))

    if balance == "bal":
        assert "intra_bias" in m_sd
        assert m.intra_bias.shape == (2, 4) and m.intra_bias.dtype == torch.float32
    else:
        assert not hasattr(m, "intra_bias")

    if budget == "active":
        assert hasattr(m, "intra_extra_ffns") and len(m.intra_extra_ffns) == 2
        for moe_idx, layer_idx in enumerate(m.intra_layers):
            assert not torch.equal(
                m.intra_extra_ffns[moe_idx].w_gate.weight,
                m.blocks[layer_idx].ffn.w_gate.weight,
            )
    else:
        assert not hasattr(m, "intra_extra_ffns")


def test_invalid_arms() -> None:
    kw = dict(vocab=32, dim=32, layers=2, heads=4, span=16, rank=16)
    for bad in (
        "intra_bad_raw_dense",
        "intra_total_bad_dense",
        "intra_total_raw_badreadout",
        "other_total_raw_dense",
        "intra_total_raw",
    ):
        with pytest.raises(ValueError):
            Internal(bad, **kw)
    with pytest.raises(TypeError):
        Internal(123, **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize("budget", ["total", "active"])
def test_explicit_four_expert_equivalence(budget: str) -> None:
    m = Internal(f"intra_{budget}_bal_dense", vocab=32, dim=32, layers=4, heads=4, span=16, rank=16)
    m.eval()
    with torch.no_grad():
        m.intra_bias.copy_(torch.tensor([[0.3, -0.4, 0.2, -0.1], [-0.2, 0.5, -0.3, 0.0]]))

    x, _ = _sample_xy(bsz=2, seq_len=6, vocab=32)
    got_h = m.encode(x)

    # Explicit 4-expert reference computation.
    h = m.tok_emb(x)
    cos = m.rope_cos[:, :, :6, :]
    sin = m.rope_sin[:, :, :6, :]
    for layer_idx, block in enumerate(m.blocks):
        if layer_idx % 2 == 0:
            h = block(h, cos, sin)
            continue
        moe_idx = layer_idx // 2
        h = h + block.attn(block.norm1(h), cos, sin)
        x_in = block.norm2(h)

        raw_logits = F.linear(x_in.float(), m.intra_routers[moe_idx].weight.float())
        sel_scores = raw_logits + m.intra_bias[moe_idx].float()
        top2 = torch.topk(sel_scores, k=2, dim=-1).indices
        top2_w = torch.softmax(raw_logits.gather(-1, top2), dim=-1)
        gate = torch.zeros_like(raw_logits).scatter(-1, top2, top2_w)

        ffn = block.ffn
        h_dim = ffn.hidden_dim
        if budget == "total":
            step = h_dim // 4
            expert_outs = []
            for e in range(4):
                s, t = e * step, (e + 1) * step
                wg = ffn.w_gate.weight[s:t]
                wu = ffn.w_up.weight[s:t]
                wd = ffn.w_down.weight[:, s:t]
                hid_e = F.silu(F.linear(x_in, wg)) * F.linear(x_in, wu)
                expert_outs.append(F.linear(hid_e, wd))
        else:
            extra = m.intra_extra_ffns[moe_idx]
            half = h_dim // 2
            expert_outs = []
            for src in (ffn, extra):
                for half_idx in (0, 1):
                    s, t = half_idx * half, (half_idx + 1) * half
                    wg = src.w_gate.weight[s:t]
                    wu = src.w_up.weight[s:t]
                    wd = src.w_down.weight[:, s:t]
                    hid_e = F.silu(F.linear(x_in, wg)) * F.linear(x_in, wu)
                    expert_outs.append(F.linear(hid_e, wd))

        ffn_out = sum(gate[..., e : e + 1] * expert_outs[e] for e in range(4))
        h = h + ffn_out

    expected_h = m.norm(h)
    assert torch.allclose(got_h, expected_h, atol=1e-5)


def test_raw_logits_selection_and_unbiased_mix_weights() -> None:
    m = Internal("intra_total_bal_dense", vocab=16, dim=8, layers=2, heads=2, span=8, rank=8)
    with torch.no_grad():
        # Set router so x_in = [1, 0, ...] yields exact raw logits [2.0, 1.0, 0.5, -1.0].
        m.intra_routers[0].weight.zero_()
        m.intra_routers[0].weight[:, 0] = torch.tensor([2.0, 1.0, 0.5, -1.0])
        # Bias shifts selection scores to [-1.0, 1.0, 2.5, 0.0] -> selects experts 2 and 1.
        m.intra_bias[0].copy_(torch.tensor([-3.0, 0.0, 2.0, 1.0]))

    x_in = torch.zeros((1, 2, 8))
    x_in[..., 0] = 1.0
    gate, selected = m.route(x_in, moe_idx=0)

    expected_sel = torch.tensor([[[False, True, True, False], [False, True, True, False]]])
    assert torch.equal(selected, expected_sel)

    # Mixture weights MUST normalize UNBIASED raw logits [1.0, 0.5], NOT biased [1.0, 2.5].
    w_unbiased = torch.softmax(torch.tensor([1.0, 0.5]), dim=-1)
    expected_gate = torch.tensor([[[0.0, w_unbiased[0], w_unbiased[1], 0.0]]]).expand(1, 2, 4)
    assert torch.allclose(gate, expected_gate, atol=1e-6)
    assert torch.allclose(gate.sum(dim=-1), torch.ones((1, 2)), atol=1e-6)


def test_bias_updates_next_batch_only_and_frozen_in_eval() -> None:
    m = Internal("intra_total_bal_dense", vocab=32, dim=32, layers=2, heads=4, span=16, rank=16)
    x, _ = _sample_xy(bsz=2, seq_len=6, vocab=32)

    # Eval mode must freeze counts and bias.
    m.eval()
    h_eval_before = m.encode(x)
    h_eval_repeat = m.encode(x)
    assert torch.equal(h_eval_before, h_eval_repeat)
    assert torch.equal(m.intra_counts, torch.zeros((1, 4), dtype=torch.long))
    assert torch.equal(m.intra_bias, torch.zeros((1, 4)))

    # Batch 1 in train() uses pre-update bias (so output equals h_eval_before), then updates state.
    m.train()
    h_train_b1 = m.encode(x)
    assert torch.equal(h_train_b1, h_eval_before)

    c1 = m.intra_counts[0].clone()
    assert int(c1.sum().item()) == 2 * 2 * 6  # Top-2 per token
    c1_f = c1.float()
    expected_b1 = 0.001 * torch.sign(c1_f.mean() - c1_f)
    expected_b1 = expected_b1 - expected_b1.mean()
    assert torch.allclose(m.intra_bias[0], expected_b1, atol=1e-7)

    # Eval after batch 1 reflects updated bias; batch 2 in train() starts from that updated bias.
    m.eval()
    h_eval_after_b1 = m.encode(x)
    m.train()
    h_train_b2 = m.encode(x)
    assert torch.equal(h_train_b2, h_eval_after_b1)
    assert int(m.intra_counts[0].sum().item()) == 2 * (2 * 2 * 6)

    # Raw mode tracks intra_counts during train and freezes in eval.
    m_raw = Internal("intra_total_raw_dense", vocab=32, dim=32, layers=2, heads=4, span=16, rank=16)
    m_raw.eval()
    _ = m_raw.encode(x)
    assert int(m_raw.intra_counts.sum().item()) == 0
    m_raw.train()
    _ = m_raw.encode(x)
    assert int(m_raw.intra_counts.sum().item()) == 2 * 2 * 6


@pytest.mark.parametrize(("budget", "balance"), [("total", "raw"), ("total", "bal"), ("active", "raw"), ("active", "bal")])
def test_causality_inherited_predict_empty_bf16_and_finite_grads(budget: str, balance: str) -> None:
    x, y = _sample_xy(bsz=2, seq_len=8, vocab=32)
    m = Internal(f"intra_{budget}_{balance}_gridpast1", vocab=32, dim=32, layers=4, heads=4, span=16, rank=16)

    # Empty inputs do not crash or mutate state.
    assert m.encode(torch.empty((0, 4), dtype=torch.long)).shape == (0, 4, 32)
    assert m.encode(torch.empty((2, 0), dtype=torch.long)).shape == (2, 0, 32)
    assert int(m.intra_counts.sum().item()) == 0

    # Causality in eval mode (fixed bias).
    m.eval()
    x_fut = x.clone()
    x_fut[:, 4:] = (x[:, 4:] + 7) % 32
    assert torch.allclose(m.encode(x)[:, :4], m.encode(x_fut)[:, :4], atol=1e-5)
    assert torch.allclose(m.predict(x)[0][:, :4], m.predict(x_fut)[0][:, :4], atol=1e-5)

    # Inherited Predictor.distribution sums to 1 over vocab.
    dist = Predictor.distribution(m.predict(x), x)
    assert torch.allclose(dist.sum(dim=-1), torch.ones((2, 8)), atol=1e-5)

    # FP32 training forward + backward: all gradients finite, no autograd in-place error.
    m.train()
    loss = m(x, y).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
    assert m.tok_emb.weight.grad.abs().sum() > 0
    assert m.intra_routers[0].weight.grad.abs().sum() > 0

    # CPU BF16 autocast forward + backward.
    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_bf16 = m(x, y).mean()
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad BF16 grad on {name}"


def test_checkpoint_save_load_resume_reproducibility() -> None:
    kw = dict(vocab=32, dim=32, layers=4, heads=4, span=16, rank=16)
    m1 = Internal("intra_active_bal_gridpast1", **kw)
    m1.train()

    x1, y1 = _sample_xy(bsz=2, seq_len=6, vocab=32, seed=1)
    x2, y2 = _sample_xy(bsz=2, seq_len=6, vocab=32, seed=2)
    x3, y3 = _sample_xy(bsz=2, seq_len=6, vocab=32, seed=3)

    _ = m1(x1, y1)
    _ = m1(x2, y2)
    assert int(m1.intra_counts.sum().item()) > 0

    ckpt = {k: v.clone() for k, v in m1.state_dict().items()}
    m2 = Internal("intra_active_bal_gridpast1", **kw)
    m2.load_state_dict(ckpt)
    m2.train()

    assert torch.equal(m1.intra_counts, m2.intra_counts)
    assert torch.equal(m1.intra_bias, m2.intra_bias)

    loss1 = m1(x3, y3)
    loss2 = m2(x3, y3)
    assert torch.equal(loss1, loss2)
    assert torch.equal(m1.intra_counts, m2.intra_counts)
    assert torch.equal(m1.intra_bias, m2.intra_bias)
