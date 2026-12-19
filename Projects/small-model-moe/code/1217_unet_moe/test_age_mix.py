import pytest
import torch

from age_mix import AgeMix, KINDS, SIGNALS


def _ref_rms(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)


def _ref_forward(
    module: AgeMix,
    k: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    base = module.base.to(dtype=torch.float64)
    f64 = f.to(dtype=torch.float64)
    c64 = c.to(dtype=torch.float64)
    k64 = k.to(dtype=torch.float64)
    v64 = v.to(dtype=torch.float64)

    F_norm = _ref_rms(f64)
    C_norm = _ref_rms(c64)

    coeff = torch.empty((B, H, T, 4), dtype=torch.float64, device=k.device)
    if module.signal == "static":
        for b in range(B):
            for h in range(H):
                for t in range(T):
                    coeff[b, h, t] = base[h]
    else:
        w64 = module.weight.to(dtype=torch.float64)
        for b in range(B):
            for t in range(T):
                if module.signal == "coarse":
                    s_bt = C_norm[b, t]
                elif module.signal == "fine":
                    s_bt = F_norm[b, t]
                elif module.signal == "joint":
                    s_bt = F_norm[b, t] * C_norm[b, t]
                elif module.signal == "self":
                    s_bt = F_norm[b, t] * F_norm[b, t]
                elif module.signal == "stale":
                    c_prev = torch.zeros_like(C_norm[b, t]) if t == 0 else C_norm[b, t - 1]
                    s_bt = F_norm[b, t] * c_prev
                elif module.signal == "merged":
                    s_bt = _ref_rms((f64[b, t] + c64[b, t]).unsqueeze(0)).squeeze(0)
                elif module.signal == "local":
                    f_prev = torch.zeros_like(F_norm[b, t]) if t == 0 else F_norm[b, t - 1]
                    s_bt = F_norm[b, t] * f_prev
                else:
                    raise AssertionError(f"unexpected signal {module.signal}")

                for h in range(H):
                    for m in range(4):
                        coeff[b, h, t, m] = base[h, m] + module.gain * torch.dot(s_bt, w64[4 * h + m])

    if module.kind == "plain":
        return k64.clone(), v64.clone(), None, coeff

    key = torch.empty((B, H, T, Dk), dtype=torch.float64, device=k.device)
    value = torch.empty((B, H, T, Dv), dtype=torch.float64, device=v.device)
    mature = torch.empty((B, H, T, Dv), dtype=torch.float64, device=v.device) if module.kind == "late" else None

    for b in range(B):
        for h in range(H):
            for t in range(T):
                k_prev = torch.zeros_like(k64[b, h, t]) if t == 0 else k64[b, h, t - 1]
                v_prev = torch.zeros_like(v64[b, h, t]) if t == 0 else v64[b, h, t - 1]
                a, b_c, d, e = coeff[b, h, t]

                if module.kind == "shift":
                    key[b, h, t] = a * k64[b, h, t] + b_c * k_prev
                    value[b, h, t] = d * v64[b, h, t] + e * v_prev
                elif module.kind == "late":
                    key[b, h, t] = a * k64[b, h, t] + b_c * k_prev
                    value[b, h, t] = v64[b, h, t]
                    if t < T - 1:
                        d_next = coeff[b, h, t + 1, 2]
                        e_next = coeff[b, h, t + 1, 3]
                        mature[b, h, t] = d_next * v64[b, h, t] + e_next * v64[b, h, t + 1]
                    else:
                        mature[b, h, t] = v64[b, h, t]
                elif module.kind == "key":
                    key[b, h, t] = a * k64[b, h, t] + b_c * k_prev
                    value[b, h, t] = v64[b, h, t]
                elif module.kind == "value":
                    key[b, h, t] = k64[b, h, t]
                    value[b, h, t] = d * v64[b, h, t] + e * v_prev

    return key, value, mature, coeff


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("kind", KINDS)
def test_hand_calculation_all_signals_and_kinds(signal: str, kind: str) -> None:
    gen = torch.Generator(device="cpu").manual_seed(1234)
    B, H, T, dim, Dk, Dv = 2, 3, 5, 6, 5, 7

    k = torch.randn((B, T, H, Dk), generator=gen, dtype=torch.float64).transpose(1, 2)
    v = torch.randn((B, T, H, Dv), generator=gen, dtype=torch.float64).transpose(1, 2)
    f = torch.randn((B, dim, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    c = torch.randn((B, dim, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    assert not k.is_contiguous() and not f.is_contiguous()

    mod = AgeMix(dim, H, signal=signal, kind=kind, init="uniform", seed=41, gain=0.75).double()
    if signal != "static":
        with torch.no_grad():
            mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen, dtype=torch.float64) * 0.3)

    key, value, mature, coeff = mod(k, v, f, c)
    ref_key, ref_value, ref_mature, ref_coeff = _ref_forward(mod, k, v, f, c)

    assert key.shape == (B, H, T, Dk) and key.dtype == torch.float64
    assert value.shape == (B, H, T, Dv) and value.dtype == torch.float64
    assert coeff.shape == (B, H, T, 4) and coeff.dtype == torch.float64
    assert torch.allclose(coeff, ref_coeff, atol=1e-12, rtol=1e-12)
    assert torch.allclose(key, ref_key, atol=1e-12, rtol=1e-12)
    assert torch.allclose(value, ref_value, atol=1e-12, rtol=1e-12)

    if kind == "late":
        assert mature is not None
        assert mature.shape == (B, H, T, Dv) and mature.dtype == torch.float64
        assert torch.allclose(mature, ref_mature, atol=1e-12, rtol=1e-12)
        assert torch.equal(value, v)
    else:
        assert mature is None

    if kind == "plain":
        assert torch.equal(key, k)
        assert torch.equal(value, v)
    elif kind == "key":
        assert torch.equal(value, v)
    elif kind == "value":
        assert torch.equal(key, k)


def test_init_identity_uniform_and_rng_isolation() -> None:
    B, H, T, dim, Dk, Dv = 2, 4, 6, 8, 5, 7
    gen = torch.Generator(device="cpu").manual_seed(99)
    k = torch.randn((B, H, T, Dk), generator=gen)
    v = torch.randn((B, H, T, Dv), generator=gen)
    f = torch.randn((B, T, dim), generator=gen)
    c = torch.randn((B, T, dim), generator=gen)

    for kind in KINDS:
        mod = AgeMix(dim, H, signal="joint", kind=kind, init="identity")
        expected_base = torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(H, 1)
        assert torch.equal(mod.base, expected_base)
        assert torch.equal(mod.weight, torch.zeros(4 * H, dim))
        key, value, mature, coeff = mod(k, v, f, c)
        assert torch.equal(key, k)
        assert torch.equal(value, v)
        if kind == "late":
            assert mature is not None and torch.equal(mature, v)
        else:
            assert mature is None
        assert torch.equal(coeff, expected_base.view(1, H, 1, 4).expand(B, H, T, 4))

    cpu_state_before = torch.get_rng_state()
    cuda_states_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    m1 = AgeMix(dim, H, signal="coarse", kind="shift", init="uniform", seed=2026)
    m2 = AgeMix(dim, H, signal="coarse", kind="shift", init="uniform", seed=2026)
    m3 = AgeMix(dim, H, signal="coarse", kind="shift", init="uniform", seed=2027)

    assert torch.equal(torch.get_rng_state(), cpu_state_before)
    if cuda_states_before is not None:
        for before, after in zip(cuda_states_before, torch.cuda.get_rng_state_all()):
            assert torch.equal(before, after)

    assert torch.equal(m1.base, m2.base)
    assert not torch.equal(m1.base, m3.base)
    assert torch.all((m1.base >= 0.0) & (m1.base <= 1.0))
    assert torch.allclose(m1.base[:, 0] + m1.base[:, 1], torch.ones(H), atol=1e-6)
    assert torch.allclose(m1.base[:, 2] + m1.base[:, 3], torch.ones(H), atol=1e-6)


def test_param_counts_dynamic_coeff_and_plain_zero_grad() -> None:
    B, H, T, dim, Dk, Dv = 2, 3, 5, 6, 4, 6
    gen = torch.Generator(device="cpu").manual_seed(77)
    k = torch.randn((B, H, T, Dk), generator=gen, requires_grad=True)
    v = torch.randn((B, H, T, Dv), generator=gen, requires_grad=True)
    f = torch.randn((B, T, dim), generator=gen, requires_grad=True)
    c = torch.randn((B, T, dim), generator=gen, requires_grad=True)

    for signal in SIGNALS:
        mod = AgeMix(dim, H, signal=signal, kind="shift")
        total = sum(p.numel() for p in mod.parameters())
        if signal == "static":
            assert total == 4 * H
            assert not hasattr(mod, "weight")
            assert set(dict(mod.named_parameters()).keys()) == {"base"}
        else:
            assert total == 4 * H + 4 * H * dim
            assert mod.weight.shape == (4 * H, dim)
            with torch.no_grad():
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen) * 0.5)
            _, _, _, coeff = mod(k.detach(), v.detach(), f.detach(), c.detach())
            assert (coeff[:, :, 1:, :] - coeff[:, :, :-1, :]).abs().max() > 1e-3

            mod_zero_gain = AgeMix(dim, H, signal=signal, kind="shift", gain=0.0)
            with torch.no_grad():
                mod_zero_gain.weight.copy_(mod.weight)
            _, _, _, coeff_g0 = mod_zero_gain(k.detach(), v.detach(), f.detach(), c.detach())
            assert torch.allclose(coeff_g0, mod_zero_gain.base.view(1, H, 1, 4).expand(B, H, T, 4))

    for signal in ("static", "joint"):
        mod = AgeMix(dim, H, signal=signal, kind="plain", init="uniform", seed=17)
        if signal != "static":
            with torch.no_grad():
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen) * 0.4)
        k_p = k.detach().clone().requires_grad_(True)
        v_p = v.detach().clone().requires_grad_(True)
        f_p = f.detach().clone().requires_grad_(True)
        c_p = c.detach().clone().requires_grad_(True)

        key, value, mature, _ = mod(k_p, v_p, f_p, c_p)
        assert torch.equal(key, k_p)
        assert torch.equal(value, v_p)
        assert mature is None

        loss = (key * 1.5).sum() + (value * -0.5).sum()
        loss.backward()
        assert mod.base.grad is not None and torch.equal(mod.base.grad, torch.zeros_like(mod.base))
        if signal != "static":
            assert mod.weight.grad is not None and torch.equal(mod.weight.grad, torch.zeros_like(mod.weight))
        assert torch.allclose(k_p.grad, torch.full_like(k_p, 1.5))
        assert torch.allclose(v_p.grad, torch.full_like(v_p, -0.5))
        assert f_p.grad is None or torch.equal(f_p.grad, torch.zeros_like(f_p))
        assert c_p.grad is None or torch.equal(c_p.grad, torch.zeros_like(c_p))


@pytest.mark.parametrize("signal", SIGNALS)
def test_prefix_causality_and_late_bound(signal: str) -> None:
    B, H, T, dim, Dk, Dv = 2, 3, 7, 6, 4, 5
    cut = 4
    gen = torch.Generator(device="cpu").manual_seed(303)
    k = torch.randn((B, H, T, Dk), generator=gen, dtype=torch.float64)
    v = torch.randn((B, H, T, Dv), generator=gen, dtype=torch.float64)
    f = torch.randn((B, T, dim), generator=gen, dtype=torch.float64)
    c = torch.randn((B, T, dim), generator=gen, dtype=torch.float64)

    k2, v2, f2, c2 = k.clone(), v.clone(), f.clone(), c.clone()
    k2[:, :, cut:, :] = torch.randn((B, H, T - cut, Dk), generator=gen, dtype=torch.float64)
    v2[:, :, cut:, :] = torch.randn((B, H, T - cut, Dv), generator=gen, dtype=torch.float64)
    f2[:, cut:, :] = torch.randn((B, T - cut, dim), generator=gen, dtype=torch.float64)
    c2[:, cut:, :] = torch.randn((B, T - cut, dim), generator=gen, dtype=torch.float64)

    for kind in ("shift", "key", "value", "plain"):
        mod = AgeMix(dim, H, signal=signal, kind=kind, init="uniform", seed=19).double()
        if signal != "static":
            with torch.no_grad():
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen, dtype=torch.float64) * 0.4)
        key1, val1, _, coeff1 = mod(k, v, f, c)
        key2, val2, _, coeff2 = mod(k2, v2, f2, c2)
        assert torch.equal(key1[:, :, :cut, :], key2[:, :, :cut, :])
        assert torch.equal(val1[:, :, :cut, :], val2[:, :, :cut, :])
        assert torch.equal(coeff1[:, :, :cut, :], coeff2[:, :, :cut, :])

        k_g = k.clone().requires_grad_(True)
        v_g = v.clone().requires_grad_(True)
        f_g = f.clone().requires_grad_(True)
        c_g = c.clone().requires_grad_(True)
        key_g, val_g, _, _ = mod(k_g, v_g, f_g, c_g)
        (key_g[:, :, :cut, :].pow(2).sum() + val_g[:, :, :cut, :].pow(2).sum()).backward()
        assert torch.equal(k_g.grad[:, :, cut:, :], torch.zeros_like(k_g.grad[:, :, cut:, :]))
        assert torch.equal(v_g.grad[:, :, cut:, :], torch.zeros_like(v_g.grad[:, :, cut:, :]))
        if f_g.grad is not None:
            assert torch.equal(f_g.grad[:, cut:, :], torch.zeros_like(f_g.grad[:, cut:, :]))
        if c_g.grad is not None:
            assert torch.equal(c_g.grad[:, cut:, :], torch.zeros_like(c_g.grad[:, cut:, :]))

    mod_late = AgeMix(dim, H, signal=signal, kind="late", init="uniform", seed=23).double()
    if signal != "static":
        with torch.no_grad():
            mod_late.weight.copy_(torch.randn(mod_late.weight.shape, generator=gen, dtype=torch.float64) * 0.4)
    key1, val1, mat1, coeff1 = mod_late(k, v, f, c)
    key2, val2, mat2, coeff2 = mod_late(k2, v2, f2, c2)
    assert mat1 is not None and mat2 is not None
    assert torch.equal(key1[:, :, :cut, :], key2[:, :, :cut, :])
    assert torch.equal(val1[:, :, :cut, :], val2[:, :, :cut, :])
    assert torch.equal(coeff1[:, :, :cut, :], coeff2[:, :, :cut, :])
    assert torch.equal(mat1[:, :, : cut - 1, :], mat2[:, :, : cut - 1, :])
    assert not torch.equal(mat1[:, :, cut - 1, :], mat2[:, :, cut - 1, :])

    j = 2
    k_g = k.clone().requires_grad_(True)
    v_g = v.clone().requires_grad_(True)
    f_g = f.clone().requires_grad_(True)
    c_g = c.clone().requires_grad_(True)
    _, _, mat_g, _ = mod_late(k_g, v_g, f_g, c_g)
    mat_g[:, :, : j + 1, :].pow(2).sum().backward()
    assert torch.equal(v_g.grad[:, :, j + 2 :, :], torch.zeros_like(v_g.grad[:, :, j + 2 :, :]))
    assert v_g.grad[:, :, j + 1, :].abs().max() > 0
    if f_g.grad is not None:
        assert torch.equal(f_g.grad[:, j + 2 :, :], torch.zeros_like(f_g.grad[:, j + 2 :, :]))
    if c_g.grad is not None:
        assert torch.equal(c_g.grad[:, j + 2 :, :], torch.zeros_like(c_g.grad[:, j + 2 :, :]))


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("kind", KINDS)
def test_length_one_edge_case(signal: str, kind: str) -> None:
    B, H, T, dim, Dk, Dv = 2, 2, 1, 4, 3, 5
    gen = torch.Generator(device="cpu").manual_seed(55)
    k = torch.randn((B, H, T, Dk), generator=gen, requires_grad=True)
    v = torch.randn((B, H, T, Dv), generator=gen, requires_grad=True)
    f = torch.randn((B, T, dim), generator=gen, requires_grad=True)
    c = torch.randn((B, T, dim), generator=gen, requires_grad=True)

    mod = AgeMix(dim, H, signal=signal, kind=kind, init="uniform", seed=7)
    if signal != "static":
        with torch.no_grad():
            mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen) * 0.25)

    key, value, mature, coeff = mod(k, v, f, c)
    assert key.shape == (B, H, 1, Dk)
    assert value.shape == (B, H, 1, Dv)
    assert coeff.shape == (B, H, 1, 4)

    a = coeff[..., 0:1]
    d = coeff[..., 2:3]
    if kind == "shift":
        assert torch.allclose(key, a * k)
        assert torch.allclose(value, d * v)
        assert mature is None
    elif kind == "late":
        assert torch.allclose(key, a * k)
        assert torch.equal(value, v)
        assert mature is not None and torch.equal(mature, v)
    elif kind == "key":
        assert torch.allclose(key, a * k)
        assert torch.equal(value, v)
        assert mature is None
    elif kind == "value":
        assert torch.equal(key, k)
        assert torch.allclose(value, d * v)
        assert mature is None
    elif kind == "plain":
        assert torch.equal(key, k)
        assert torch.equal(value, v)
        assert mature is None

    loss = key.sum() + value.sum() + (mature.sum() if mature is not None else 0.0)
    loss.backward()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


@pytest.mark.parametrize(
    "signal,kind",
    [
        ("static", "shift"),
        ("coarse", "late"),
        ("fine", "key"),
        ("joint", "value"),
        ("self", "shift"),
        ("stale", "late"),
        ("merged", "shift"),
        ("local", "late"),
        ("joint", "plain"),
    ],
)
def test_gradcheck_double(signal: str, kind: str) -> None:
    B, H, T, dim, Dk, Dv = 1, 2, 4, 3, 2, 3
    gen = torch.Generator(device="cpu").manual_seed(404)
    k = torch.randn((B, H, T, Dk), generator=gen, dtype=torch.float64, requires_grad=True)
    v = torch.randn((B, H, T, Dv), generator=gen, dtype=torch.float64, requires_grad=True)
    f = torch.randn((B, T, dim), generator=gen, dtype=torch.float64, requires_grad=True)
    c = torch.randn((B, T, dim), generator=gen, dtype=torch.float64, requires_grad=True)

    mod = AgeMix(dim, H, signal=signal, kind=kind, init="uniform", seed=31, gain=0.6).double()
    if signal != "static":
        with torch.no_grad():
            mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen, dtype=torch.float64) * 0.25)

    def fn(*inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if signal == "static":
            k_i, v_i, f_i, c_i, base_i = inputs
            params = {"base": base_i}
        else:
            k_i, v_i, f_i, c_i, base_i, weight_i = inputs
            params = {"base": base_i, "weight": weight_i}
        key, value, mature, _ = torch.func.functional_call(mod, params, (k_i, v_i, f_i, c_i))
        if mature is None:
            return (key, value)
        return (key, value, mature)

    base_in = mod.base.detach().clone().requires_grad_(True)
    if signal == "static":
        inputs = (k, v, f, c, base_in)
    else:
        weight_in = mod.weight.detach().clone().requires_grad_(True)
        inputs = (k, v, f, c, base_in, weight_in)

    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["shift", "late", "plain"])
def test_autocast_bf16_mixed_precision(device_type: str, kind: str) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    B, H, T, dim, Dk, Dv = 2, 3, 5, 8, 4, 6
    gen = torch.Generator(device="cpu").manual_seed(808)

    k = torch.randn((B, H, T, Dk), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    v = torch.randn((B, H, T, Dv), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    f = torch.randn((B, T, dim), generator=gen, dtype=torch.float32).to(device).requires_grad_(True)
    c = torch.randn((B, T, dim), generator=gen, dtype=torch.float32).to(device).requires_grad_(True)

    mod = AgeMix(dim, H, signal="stale", kind=kind, init="uniform", seed=13, gain=0.8).to(device)
    with torch.no_grad():
        mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen).to(device) * 0.3)

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        key, value, mature, coeff = mod(k, v, f, c)

    assert key.dtype == torch.bfloat16
    assert value.dtype == torch.bfloat16
    assert coeff.dtype == torch.float32
    if kind == "late":
        assert mature is not None and mature.dtype == torch.bfloat16
    else:
        assert mature is None

    _, _, _, ref_coeff = _ref_forward(mod, k.detach().float(), v.detach().float(), f.detach(), c.detach())
    assert torch.allclose(coeff.detach().double(), ref_coeff, atol=1e-5, rtol=1e-5)

    k_det = k.detach()
    v_det = v.detach()
    k_shift = torch.cat((torch.zeros_like(k_det[:, :, :1, :]), k_det[:, :, :-1, :]), dim=2)
    v_shift = torch.cat((torch.zeros_like(v_det[:, :, :1, :]), v_det[:, :, :-1, :]), dim=2)
    a_ref = ref_coeff[..., 0:1].to(dtype=torch.bfloat16)
    b_ref = ref_coeff[..., 1:2].to(dtype=torch.bfloat16)
    d_ref = ref_coeff[..., 2:3].to(dtype=torch.bfloat16)
    e_ref = ref_coeff[..., 3:4].to(dtype=torch.bfloat16)

    if kind == "plain":
        assert torch.equal(key.detach(), k_det)
        assert torch.equal(value.detach(), v_det)
    elif kind == "shift":
        exp_key = a_ref * k_det + b_ref * k_shift
        exp_val = d_ref * v_det + e_ref * v_shift
        assert torch.allclose(key.detach().float(), exp_key.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(value.detach().float(), exp_val.float(), atol=2e-2, rtol=2e-2)
    elif kind == "late":
        exp_key = a_ref * k_det + b_ref * k_shift
        exp_mat_head = d_ref[:, :, 1:, :] * v_det[:, :, :-1, :] + e_ref[:, :, 1:, :] * v_det[:, :, 1:, :]
        exp_mat = torch.cat((exp_mat_head, v_det[:, :, -1:, :]), dim=2)
        assert torch.allclose(key.detach().float(), exp_key.float(), atol=2e-2, rtol=2e-2)
        assert torch.equal(value.detach(), v_det)
        assert torch.allclose(mature.detach().float(), exp_mat.float(), atol=2e-2, rtol=2e-2)

    loss = key.float().sum() + value.float().sum() + (mature.float().sum() if mature is not None else 0.0)
    loss.backward()
    for t in (k.grad, v.grad, mod.base.grad, mod.weight.grad):
        assert t is not None and torch.isfinite(t).all()
    if kind == "plain":
        assert torch.equal(mod.base.grad, torch.zeros_like(mod.base))
        assert torch.equal(mod.weight.grad, torch.zeros_like(mod.weight))


def test_invalid_args_and_shapes() -> None:
    with pytest.raises(ValueError):
        AgeMix(0, 2)
    with pytest.raises(ValueError):
        AgeMix(True, 2)
    with pytest.raises(ValueError):
        AgeMix(4, 0)
    with pytest.raises(ValueError):
        AgeMix(4, False)
    with pytest.raises(ValueError):
        AgeMix(4, 2, signal="unknown")
    with pytest.raises(ValueError):
        AgeMix(4, 2, kind="unknown")
    with pytest.raises(ValueError):
        AgeMix(4, 2, init="zeros")
    with pytest.raises(ValueError):
        AgeMix(4, 2, seed=-1)
    with pytest.raises(ValueError):
        AgeMix(4, 2, seed=True)
    with pytest.raises(ValueError):
        AgeMix(4, 2, gain=float("nan"))
    with pytest.raises(ValueError):
        AgeMix(4, 2, gain=float("inf"))
    with pytest.raises(ValueError):
        AgeMix(4, 2, gain=True)

    mod = AgeMix(6, 2, signal="coarse", kind="shift")
    k = torch.randn(2, 2, 4, 3)
    v = torch.randn(2, 2, 4, 5)
    f = torch.randn(2, 4, 6)
    c = torch.randn(2, 4, 6)

    with pytest.raises(ValueError):
        mod(k[:, 0], v, f, c)
    with pytest.raises(ValueError):
        mod(k, v, f[:, :, 0], c)
    with pytest.raises(ValueError):
        mod(k, torch.randn(2, 3, 4, 5), f, c)
    with pytest.raises(ValueError):
        mod(torch.randn(2, 3, 4, 3), torch.randn(2, 3, 4, 5), f, c)
    with pytest.raises(ValueError):
        mod(k, v, torch.randn(2, 4, 5), c)
    with pytest.raises(ValueError):
        mod(k, v, f, torch.randn(2, 5, 6))
    with pytest.raises(ValueError):
        mod(torch.randn(2, 2, 0, 3), torch.randn(2, 2, 0, 5), torch.randn(2, 0, 6), torch.randn(2, 0, 6))
    with pytest.raises(ValueError):
        mod(k.to(torch.float32), v.to(torch.bfloat16), f, c)
    with pytest.raises(ValueError):
        mod(k.long(), v.long(), f, c)
