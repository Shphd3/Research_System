import math
import pytest
import torch
import torch.nn.functional as F

from per_layer import PerLayer, _apply_rotary, _completed_chunk_mean

_CFG = dict(
    vocab=19,
    dim=16,
    heads=2,
    span=16,
    experts=4,
    hidden=24,
    depth=3,
)


def _build(seed: int, **kwargs) -> PerLayer:
    cfg = dict(_CFG)
    cfg.update(kwargs)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return PerLayer(**cfg)


def _manual_rope(x: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, d] in float64
    _, _, T, d = x.shape
    out = torch.empty_like(x)
    for t in range(T):
        for j in range(d // 2):
            angle = float(t) * (10000.0 ** (-2.0 * j / float(d)))
            c = math.cos(angle)
            s = math.sin(angle)
            xe = x[..., t, 2 * j]
            xo = x[..., t, 2 * j + 1]
            out[..., t, 2 * j] = xe * c - xo * s
            out[..., t, 2 * j + 1] = xe * s + xo * c
    return out


def _manual_last_layer_attn(
    model: PerLayer,
    g: torch.Tensor,
    q_src: torch.Tensor,
    k_src: torch.Tensor,
    v_src: torch.Tensor,
) -> torch.Tensor:
    layer = model.layers[-1]
    B, T, D = g.shape
    H, d_h = layer.heads, layer.head_dim
    q = layer.attn.q_proj(layer.norm1(q_src)).reshape(B, T, H, d_h).transpose(1, 2)
    k = layer.attn.k_proj(layer.norm1(k_src)).reshape(B, T, H, d_h).transpose(1, 2)
    v = layer.attn.v_proj(layer.norm1(v_src)).reshape(B, T, H, d_h).transpose(1, 2)
    if model.rotary:
        q = _manual_rope(q)
        k = _manual_rope(k)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    h = g + layer.attn.o_proj(y.transpose(1, 2).reshape(B, T, D))

    X = layer.norm2(h)
    scores = F.linear(X, layer.router.weight)
    select = scores + model.balance_bias[-1] if model.balance == "bal" else scores
    top_idx = torch.topk(select, k=model.topk, dim=-1, largest=True, sorted=False).indices
    z = torch.gather(scores, dim=-1, index=top_idx)
    weights = torch.zeros_like(scores).scatter(-1, top_idx, F.softmax(z, dim=-1))
    n_tok = B * T
    x_exp = X.reshape(n_tok, D).unsqueeze(0).expand(layer.experts, n_tok, D)
    h_exp = F.gelu(torch.bmm(x_exp, layer.expert_w1))
    y_exp = torch.bmm(h_exp, layer.expert_w2).transpose(0, 1).reshape(B, T, layer.experts, D)
    h = h + (y_exp * weights.unsqueeze(-1)).sum(dim=-2)
    return model.lm_head(model.final_norm(h))


def test_same_initial_state_param_counts_and_unique_groups() -> None:
    cpu_before = torch.get_rng_state()
    base = _build(707, balance="bal", lexical=False, match="gg", rotary=False)
    m_fc = _build(707, balance="bal", lexical=True, match="fc", rotary=False, first_window=4)
    m_rope = _build(707, balance="bal", lexical=False, match="mc", rotary=True, first_window=4)
    assert torch.equal(torch.get_rng_state(), cpu_before)

    # Identical shared parameters across match, lexical, first_window, rotary
    base_params = dict(base.named_parameters())
    fc_params = dict(m_fc.named_parameters())
    rope_params = dict(m_rope.named_parameters())

    assert list(fc_params.keys()) == list(base_params.keys())
    for name in base_params:
        assert torch.equal(fc_params[name], base_params[name])

    assert "pos_emb" in base_params
    assert "pos_emb" not in rope_params
    assert set(base_params.keys()) - set(rope_params.keys()) == {"pos_emb"}
    for name in rope_params:
        assert torch.equal(rope_params[name], base_params[name])

    # Parameter count difference is exact span * dim
    base_count = sum(p.numel() for p in base.parameters())
    fc_count = sum(p.numel() for p in m_fc.parameters())
    rope_count = sum(p.numel() for p in m_rope.parameters())
    assert fc_count == base_count
    assert rope_count == base_count - _CFG["span"] * _CFG["dim"]

    # Non-persistent buffers excluded from state_dict; pos_emb zero buffer when rotary=True
    assert "pos_emb" not in m_rope.state_dict()
    assert "_rope_cos" not in m_rope.state_dict()
    assert "_rope_sin" not in m_rope.state_dict()
    assert "_local" not in m_rope.state_dict()
    assert torch.equal(m_rope.pos_emb, torch.zeros(_CFG["span"], _CFG["dim"]))

    # Groups partition parameters uniquely and completely
    for model in (base, m_fc, m_rope):
        g = model.groups()
        grouped = [p for plist in g.values() for p in plist]
        all_params = list(model.parameters())
        assert len(grouped) == len(all_params)
        assert len({id(p) for p in grouped}) == len(all_params)
        assert {id(p) for p in grouped} == {id(p) for p in all_params}
        if model.rotary:
            assert id(model.pos_emb) not in {id(p) for p in grouped}


def test_default_path_equivalence_and_local_vs_global() -> None:
    gen = torch.Generator(device="cpu").manual_seed(111)
    B, T = 2, 7
    x = torch.randint(0, _CFG["vocab"], (B, T), generator=gen)

    for lexical in (False, True):
        for fw in (None, 3):
            model = _build(202, balance="raw", lexical=lexical, first_window=fw, match="gg", rotary=False).double()
            out = model(x, last=False, trace=True)
            out_last = model(x, last=True, trace=False)

            # Manual execution via default _MoELayer signature (no q_source/k_source/rotary)
            h0 = model.tok_emb(x) + model.pos_emb[:T].unsqueeze(0)
            h = h0
            fine = None
            context = None
            aux_list, load_list, w_list, s_list, v_list = [], [], [], [], []
            for idx, layer in enumerate(model.layers):
                if idx == model.depth - 1:
                    context = h
                v_src = h0 if (lexical and idx == model.depth - 1) else None
                local_mask = model._local[:T, :T] if (idx == 0 and fw is not None) else None
                h, aux_l, loads_l, w_l, s_l, v_l = layer(h, model.topk, None, v_source=v_src, local_mask=local_mask)
                if idx == 0:
                    fine = h
                aux_list.append(aux_l)
                load_list.append(loads_l)
                w_list.append(w_l)
                s_list.append(s_l)
                v_list.append(v_l)

            ref_logits = model.lm_head(model.final_norm(h))
            assert torch.equal(out["logits"], ref_logits)
            assert torch.equal(out_last["logits"], model.lm_head(model.final_norm(h[:, -1, :])))
            torch.testing.assert_close(out_last["logits"], ref_logits[:, -1, :], rtol=1e-12, atol=1e-13)
            assert torch.equal(out["aux"], torch.stack(aux_list).mean())
            assert torch.equal(out["loads"], torch.stack(load_list, dim=0))
            assert torch.equal(out["weights"], torch.stack(w_list, dim=2))
            assert torch.equal(out["scores"], torch.stack(s_list, dim=2))
            assert torch.equal(out["values"], torch.stack(v_list, dim=2))
            assert torch.equal(out["fine"], fine)
            assert torch.equal(out["context"], context)
            assert torch.equal(out["q_input"], context)
            assert torch.equal(out["k_input"], context)

    # Confirm first_window restricts layer 0 visibility to [i - fw + 1, i] while global sees token 0
    m_local = _build(303, balance="raw", first_window=2, match="gg", rotary=False).double()
    m_global = _build(303, balance="raw", first_window=None, match="gg", rotary=False).double()
    x_alt = x.clone()
    x_alt[:, 0] = (x_alt[:, 0] + 1) % _CFG["vocab"]
    f_loc1 = m_local(x, trace=True)["fine"]
    f_loc2 = m_local(x_alt, trace=True)["fine"]
    f_glo1 = m_global(x, trace=True)["fine"]
    f_glo2 = m_global(x_alt, trace=True)["fine"]
    # Position 2 cannot see position 0 in layer 0 when first_window=2, but can when global
    assert torch.allclose(f_loc1[:, 2:, :], f_loc2[:, 2:, :], atol=1e-13, rtol=1e-13)
    assert not torch.allclose(f_glo1[:, 2:, :], f_glo2[:, 2:, :], atol=1e-6)


@pytest.mark.parametrize("match", ["gg", "ff", "mm", "cc", "fg", "gf", "mc", "cf"])
@pytest.mark.parametrize("lexical", [False, True])
def test_cross_layer_four_sources_and_norm_sharing(match: str, lexical: bool) -> None:
    model = _build(404, balance="bal", lexical=lexical, match=match, rotary=False).double()
    gen = torch.Generator(device="cpu").manual_seed(414)
    with torch.no_grad():
        model.balance_bias.copy_(torch.randn((3, _CFG["experts"]), generator=gen, dtype=torch.float64) * 0.2)

    B, T = 2, 8
    x = torch.randint(0, _CFG["vocab"], (B, T), generator=gen)

    # Count norm1 calls on last layer to confirm same-source q/k share norm1
    norm_calls = 0
    orig_norm1 = model.layers[-1].norm1.forward

    def counted_norm1(inp: torch.Tensor) -> torch.Tensor:
        nonlocal norm_calls
        norm_calls += 1
        return orig_norm1(inp)

    model.layers[-1].norm1.forward = counted_norm1
    out = model(x, trace=True)
    model.layers[-1].norm1.forward = orig_norm1

    distinct_sources = {match[0], match[1], ("h0" if lexical else "g")}
    assert norm_calls == len(distinct_sources)

    fine = out["fine"]
    context = out["context"]
    m_ref = (fine + context) / math.sqrt(2.0)
    c_ref = torch.zeros_like(context)
    c_ref[:, 3:7, :] = context[:, 0:4, :].mean(dim=1, keepdim=True)
    c_ref[:, 7:8, :] = context[:, 4:8, :].mean(dim=1, keepdim=True)
    assert torch.allclose(_completed_chunk_mean(context, 4), c_ref, atol=1e-13, rtol=1e-13)

    src_map = {"f": fine, "g": context, "m": m_ref, "c": c_ref}
    exp_q = src_map[match[0]]
    exp_k = src_map[match[1]]
    assert torch.allclose(out["q_input"], exp_q, atol=1e-13, rtol=1e-13)
    assert torch.allclose(out["k_input"], exp_k, atol=1e-13, rtol=1e-13)

    h0 = model.tok_emb(x) + model.pos_emb[:T].unsqueeze(0)
    v_src = h0 if lexical else context
    ref_logits = _manual_last_layer_attn(model, context, exp_q, exp_k, v_src)
    assert torch.allclose(out["logits"], ref_logits, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("match", ["gg", "fc", "mc", "cc"])
@pytest.mark.parametrize("rotary", [False, True])
def test_prefix_causality_lengths_1_and_7_and_gradients(match: str, rotary: bool) -> None:
    model = _build(505, balance="raw", lexical=True, first_window=3, match=match, rotary=rotary).double()
    gen = torch.Generator(device="cpu").manual_seed(515)

    # Length T=1 must run cleanly with finite outputs and grads
    x1 = torch.randint(0, _CFG["vocab"], (2, 1), generator=gen)
    out1 = model(x1, trace=True)
    assert out1["logits"].shape == (2, 1, _CFG["vocab"])
    if match[0] == "c":
        assert torch.equal(out1["q_input"], torch.zeros_like(out1["q_input"]))
    if match[1] == "c":
        assert torch.equal(out1["k_input"], torch.zeros_like(out1["k_input"]))
    model.zero_grad()
    out1["logits"].pow(2).sum().backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Length T=7 (incomplete trailing 4-token block) prefix causality for every cut 1..6
    B, T = 2, 7
    x = torch.randint(0, _CFG["vocab"], (B, T), generator=gen)
    base_out = model(x, trace=True)

    # Full T=7 backward verifies all parameters receive finite gradients
    model.zero_grad()
    model(x)["logits"].pow(2).sum().backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    for cut in range(1, T):
        x_alt = x.clone()
        x_alt[:, cut:] = (x_alt[:, cut:] + 1) % _CFG["vocab"]
        alt_out = model(x_alt, trace=True)
        assert torch.allclose(base_out["logits"][:, :cut, :], alt_out["logits"][:, :cut, :], atol=1e-12, rtol=1e-12)
        assert torch.allclose(base_out["q_input"][:, :cut, :], alt_out["q_input"][:, :cut, :], atol=1e-12, rtol=1e-12)
        assert torch.allclose(base_out["k_input"][:, :cut, :], alt_out["k_input"][:, :cut, :], atol=1e-12, rtol=1e-12)

        # Backward future-gradient check via hook on tok_emb output (works for both rotary=False and True)
        tok_grad_holder: list[torch.Tensor] = []

        def save_grad(grad: torch.Tensor) -> None:
            tok_grad_holder.append(grad.detach().clone())

        def fwd_hook(_mod, _inp, output: torch.Tensor) -> None:
            output.register_hook(save_grad)

        handle = model.tok_emb.register_forward_hook(fwd_hook)
        model.zero_grad()
        out_g = model(x)
        out_g["logits"][:, :cut, :].pow(2).sum().backward()
        handle.remove()

        tok_grad = tok_grad_holder[0]
        assert torch.equal(tok_grad[:, cut:, :], torch.zeros_like(tok_grad[:, cut:, :]))
        assert tok_grad[:, :cut, :].abs().max() > 0
        if not rotary:
            assert torch.equal(model.pos_emb.grad[cut:], torch.zeros_like(model.pos_emb.grad[cut:]))


def test_rope_relative_displacement_every_layer_and_no_abs_pos() -> None:
    model = _build(606, balance="raw", lexical=False, match="fg", rotary=True).double()
    gen = torch.Generator(device="cpu").manual_seed(616)
    B, T = 2, 9
    x = torch.randint(0, _CFG["vocab"], (B, T), generator=gen)

    # Mutating non-persistent zero pos_emb buffer must not affect forward
    out_a = model(x, trace=True)
    with torch.no_grad():
        model.pos_emb.fill_(99.0)
    out_b = model(x, trace=True)
    assert torch.equal(out_a["logits"], out_b["logits"])

    # Verify adjacent even-odd RoPE inner product depends ONLY on relative displacement across EVERY layer
    cos = model._rope_cos[:T]
    sin = model._rope_sin[:T]
    for layer in model.layers:
        h_const = torch.randn((1, 1, _CFG["dim"]), generator=gen, dtype=torch.float64).expand(1, T, _CFG["dim"])
        h_n = layer.norm1(h_const)
        q = layer.attn.q_proj(h_n).reshape(1, T, model.heads, model.head_dim).transpose(1, 2)
        k = layer.attn.k_proj(h_n).reshape(1, T, model.heads, model.head_dim).transpose(1, 2)

        q_rot = _apply_rotary(q, cos, sin)
        k_rot = _apply_rotary(k, cos, sin)
        assert torch.allclose(q_rot, _manual_rope(q), atol=1e-13, rtol=1e-13)
        assert torch.allclose(k_rot, _manual_rope(k), atol=1e-13, rtol=1e-13)

        dots = torch.matmul(q_rot, k_rot.transpose(-2, -1))  # [1, H, T, T]
        for delta in range(T):
            diag = torch.diagonal(dots, offset=-delta, dim1=-2, dim2=-1)  # pairs (t, t - delta)
            assert torch.allclose(diag, diag[..., :1].expand_as(diag), atol=1e-12, rtol=1e-12)

    # Full last-layer manual check with rotary=True and match='fg'
    ref_logits = _manual_last_layer_attn(model, out_a["context"], out_a["fine"], out_a["context"], out_a["context"])
    assert torch.allclose(out_a["logits"], ref_logits, atol=1e-12, rtol=1e-12)

    # CPU BF16 autocast preserves q/k dtype inside RoPE and produces finite outputs/grads
    q_bf = torch.randn((1, model.heads, T, model.head_dim), generator=gen, dtype=torch.bfloat16)
    assert _apply_rotary(q_bf, cos, sin).dtype == torch.bfloat16
    model_f32 = _build(606, balance="raw", lexical=True, match="mc", rotary=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_amp = model_f32(x, trace=True)
    assert torch.isfinite(out_amp["logits"]).all()
    model_f32.zero_grad()
    out_amp["logits"].float().sum().backward()
    for p in model_f32.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_invalid_match_rotary_and_head_dim() -> None:
    with torch.random.fork_rng(devices=[]):
        for bad_match in ("", "g", "ggg", "gx", "xg", "GG", 12, None):
            with pytest.raises(ValueError):
                PerLayer(**_CFG, balance="raw", match=bad_match)

        for bad_rotary in (0, 1, "true", None):
            with pytest.raises(ValueError):
                PerLayer(**_CFG, balance="raw", rotary=bad_rotary)

        # Odd head_dim (dim=12, heads=4 -> head_dim=3) must fail when rotary=True
        odd_cfg = dict(_CFG, dim=12, heads=4)
        with pytest.raises(ValueError):
            PerLayer(**odd_cfg, balance="raw", rotary=True)

        # Odd head_dim is still allowed when rotary=False
        m_odd = PerLayer(**odd_cfg, balance="raw", rotary=False)
        assert m_odd.head_dim == 3
