import pytest
import torch
import torch.nn.functional as F

from pair_response import PAIRS, choose_pair, responses
from per_layer import PerLayer


def _build_small_perlayer(seed: int = 123, **overrides) -> PerLayer:
    cfg = dict(
        vocab=23,
        dim=16,
        heads=2,
        span=16,
        experts=4,
        hidden=24,
        depth=3,
        balance="aux",
        lexical=True,
        match="fg",
        rotary=True,
    )
    cfg.update(overrides)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return PerLayer(**cfg)


def _capture_last_layer(model: PerLayer, tokens: torch.Tensor):
    captured: dict[str, torch.Tensor] = {}

    def hook(_mod, inp, output):
        captured["h"] = inp[0].detach()
        captured["x"] = output.detach()

    handle = model.layers[-1].norm2.register_forward_hook(hook)
    with torch.no_grad():
        out = model(tokens, trace=True)
    handle.remove()

    B, T, D = captured["h"].shape
    h = captured["h"].reshape(B * T, D)
    x = captured["x"].reshape(B * T, D)
    scores = out["scores"][:, :, -1, :].detach().reshape(B * T, 4)
    logits = out["logits"].detach().reshape(B * T, -1)
    return h, x, scores, logits


def test_choose_pair_all_six_unordered_pairs() -> None:
    assert PAIRS == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    rows = []
    expected = []
    for col, (i, j) in enumerate(PAIRS):
        for hi_e, lo_e in ((i, j), (j, i)):
            r = [-5.0, -5.0, -5.0, -5.0]
            r[hi_e] = 3.0
            r[lo_e] = 1.5
            rows.append(r)
            expected.append(col)

    for dtype in (torch.float32, torch.float64, torch.bfloat16):
        scores = torch.tensor(rows, dtype=dtype)
        sel = choose_pair(scores)
        assert sel.dtype == torch.long
        assert not sel.requires_grad
        assert sel.tolist() == expected


def test_real_small_perlayer_hook_matches_model_ce_and_manual_six_interventions() -> None:
    model = _build_small_perlayer(seed=321)
    model.eval()
    B, T = 2, 9  # N = 18
    gen = torch.Generator(device="cpu").manual_seed(42)
    tokens = torch.randint(0, model.vocab, (B, T), generator=gen)
    target = torch.randint(0, model.vocab, (B * T,), generator=gen, dtype=torch.long)

    h, x, scores, orig_logits = _capture_last_layer(model, tokens)
    orig_ce = F.cross_entropy(orig_logits.float(), target, reduction="none")

    losses, selected = responses(model, h, x, scores, target, chunk=7)
    assert losses.shape == (B * T, 6) and losses.dtype == torch.float32
    assert selected.shape == (B * T,) and selected.dtype == torch.long
    assert not losses.requires_grad and not selected.requires_grad

    gathered = losses.gather(1, selected.unsqueeze(1)).squeeze(1)
    assert torch.allclose(gathered, orig_ce, atol=1e-5, rtol=1e-5)

    # Independent manual intervention for every one of the 6 pairs
    layer = model.layers[-1]
    w1 = layer.expert_w1
    w2 = layer.expert_w2
    manual = torch.empty((B * T, 6), dtype=torch.float32)
    with torch.no_grad():
        for col, (e0, e1) in enumerate(PAIRS):
            pair_s = torch.stack((scores[:, e0], scores[:, e1]), dim=-1).float()
            w = F.softmax(pair_s, dim=-1)
            y0 = F.gelu(x @ w1[e0]) @ w2[e0]
            y1 = F.gelu(x @ w1[e1]) @ w2[e1]
            h_p = h + w[:, 0:1] * y0 + w[:, 1:2] * y1
            logits_p = model.lm_head(model.final_norm(h_p)).float()
            manual[:, col] = F.cross_entropy(logits_p, target, reduction="none")

    assert torch.allclose(losses, manual, atol=1e-5, rtol=1e-5)

    # Target must not affect selected pair indices
    alt_target = (target + 1) % model.vocab
    _, selected_alt = responses(model, h, x, scores, alt_target, chunk=7)
    assert torch.equal(selected, selected_alt)


def test_chunk_invariance_and_last_partial_chunk() -> None:
    model = _build_small_perlayer(seed=555)
    B, T = 1, 13  # prime N=13 exercises partial trailing chunks
    gen = torch.Generator(device="cpu").manual_seed(77)
    tokens = torch.randint(0, model.vocab, (B, T), generator=gen)
    target = torch.randint(0, model.vocab, (B * T,), generator=gen, dtype=torch.long)

    h, x, scores, _ = _capture_last_layer(model, tokens)
    ref_losses, ref_sel = responses(model, h, x, scores, target, chunk=64)

    for chunk in (1, 3, 4, 5, 13):
        losses_c, sel_c = responses(model, h, x, scores, target, chunk=chunk)
        assert torch.equal(sel_c, ref_sel)
        assert torch.allclose(losses_c, ref_losses, atol=1e-5, rtol=1e-5)


def test_no_grad_and_model_immutability() -> None:
    model = _build_small_perlayer(seed=777)
    sd_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    B, T = 2, 5
    gen = torch.Generator(device="cpu").manual_seed(88)
    tokens = torch.randint(0, model.vocab, (B, T), generator=gen)
    target = torch.randint(0, model.vocab, (B * T,), generator=gen, dtype=torch.long)

    h, x, scores, _ = _capture_last_layer(model, tokens)
    h_req = h.clone().requires_grad_(True)
    x_req = x.clone().requires_grad_(True)
    s_req = scores.clone().requires_grad_(True)

    losses, selected = responses(model, h_req, x_req, s_req, target, chunk=4)
    assert not losses.requires_grad and not selected.requires_grad
    assert h_req.grad is None and x_req.grad is None and s_req.grad is None
    for p in model.parameters():
        assert p.grad is None
    for k, v in model.state_dict().items():
        assert torch.equal(v, sd_before[k])


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_cpu_float32_and_cuda_bf16_autocast(device_type: str) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    model = _build_small_perlayer(seed=909).to(device)
    B, T = 2, 7  # N=14
    gen = torch.Generator(device="cpu").manual_seed(919)
    tokens = torch.randint(0, model.vocab, (B, T), generator=gen).to(device)
    target = torch.randint(0, model.vocab, (B * T,), generator=gen, dtype=torch.long).to(device)

    use_amp = device_type == "cuda"
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_amp):
        h, x, scores, orig_logits = _capture_last_layer(model, tokens)
        losses, selected = responses(model, h, x, scores, target, chunk=5)
        losses_full, selected_full = responses(model, h, x, scores, target, chunk=512)

    assert losses.dtype == torch.float32
    assert selected.dtype == torch.long
    assert losses.device == h.device and selected.device == h.device
    assert torch.isfinite(losses).all()
    assert torch.equal(selected, selected_full)

    orig_ce = F.cross_entropy(orig_logits.float(), target, reduction="none")
    gathered = losses.gather(1, selected.unsqueeze(1)).squeeze(1)
    tol = 2e-2 if use_amp else 1e-5
    assert torch.allclose(gathered, orig_ce, atol=tol, rtol=tol)
    assert torch.allclose(losses, losses_full, atol=tol, rtol=tol)


def test_malformed_inputs() -> None:
    with pytest.raises(ValueError):
        choose_pair("bad")
    with pytest.raises(ValueError):
        choose_pair(torch.randn(3, 4, 1))
    with pytest.raises(ValueError):
        choose_pair(torch.randn(3, 5))
    with pytest.raises(ValueError):
        choose_pair(torch.empty(0, 4))
    with pytest.raises(ValueError):
        choose_pair(torch.zeros(3, 4, dtype=torch.long))

    model = _build_small_perlayer(seed=101)
    N, D = 6, model.dim
    h = torch.randn(N, D)
    x = torch.randn(N, D)
    scores = torch.randn(N, 4)
    target = torch.randint(0, model.vocab, (N,), dtype=torch.long)

    with pytest.raises(ValueError):
        responses(_build_small_perlayer(balance="bal"), h, x, scores, target)
    with pytest.raises(ValueError):
        responses(_build_small_perlayer(balance="raw"), h, x, scores, target)
    with pytest.raises(ValueError):
        responses(_build_small_perlayer(experts=5), h, x, scores, target)
    with pytest.raises(ValueError):
        responses(model, h, x, scores, target, chunk=0)
    with pytest.raises(ValueError):
        responses(model, h, x, scores, target, chunk=True)
    with pytest.raises(ValueError):
        responses(model, h.unsqueeze(0), x, scores, target)
    with pytest.raises(ValueError):
        responses(model, h, torch.randn(N, D + 1), scores, target)
    with pytest.raises(ValueError):
        responses(model, h, x, torch.randn(N, 5), target)
    with pytest.raises(ValueError):
        responses(model, h, x, scores, target.unsqueeze(1))
    with pytest.raises(ValueError):
        responses(model, h, x, scores, target.float())
    with pytest.raises(ValueError):
        responses(model, h.long(), x, scores, target)
    with pytest.raises(ValueError):
        responses(model, torch.empty(0, D), torch.empty(0, D), torch.empty(0, 4), torch.empty(0, dtype=torch.long))
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            responses(model, h.cuda(), x, scores, target)
