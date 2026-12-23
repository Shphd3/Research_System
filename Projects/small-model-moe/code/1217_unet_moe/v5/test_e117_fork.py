"""Standalone CPU unit tests for e117_fork."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_V5_DIR = Path(__file__).resolve().parent
_MOE_DIR = _V5_DIR.parent
_CODE_ROOT = _MOE_DIR.parent
for _path in (
    str(_V5_DIR),
    str(_MOE_DIR),
    str(_CODE_ROOT / "1216_causal_experts"),
    str(_CODE_ROOT / "1215_attention_update_allocation"),
):
    if _path not in sys.path:
        sys.path.append(_path)

import e117_fork as fork_mod
import e117_roles as roles_mod
import engine
import universal as u
from topk_sae import TopKSAE

_TC = unittest.TestCase()


def _clone_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v) for v in obj)
    return obj


def _make_cpu_cfg(
    vocab: int = 32,
    dim: int = 16,
    span: int = 8,
    batch: int = 4,
    lr: float = 0.002,
) -> dict:
    return {
        "seed": 11,
        "lr": lr,
        "decay": 0.1,
        "lb": 0.01,
        "bf16": False,
        "batch": batch,
        "arch": {
            "engine": "per_layer",
            "vocab": vocab,
            "dim": dim,
            "heads": 2,
            "span": span,
            "experts": 4,
            "hidden": 16,
            "depth": 3,
            "balance": "aux",
            "rotary": True,
        },
    }


def _make_cpu_model_opt(cfg: dict) -> tuple[nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(cfg["seed"])
    m = engine.build(cfg["arch"])
    gp = m.groups()
    groups = []
    for decay in (False, True):
        block = [p for g in gp.values() for p in g if (p.ndim >= 2) == decay and p.requires_grad]
        if block:
            groups.append(
                {
                    "params": block,
                    "scale": 1.0,
                    "lr": torch.tensor(cfg["lr"], dtype=torch.float32),
                    "weight_decay": cfg["decay"] if decay else 0.0,
                }
            )
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8, capturable=False)
    return m, opt


def _make_base_spawner(
    cfg: dict,
    *,
    amplify_head: float = 1.0,
    zero_last_router: bool = False,
):
    m, opt = _make_cpu_model_opt(cfg)
    if amplify_head != 1.0:
        with torch.no_grad():
            m.lm_head.weight.mul_(amplify_head)
    rng = np.random.default_rng(123)
    warm_rows = rng.integers(0, cfg["arch"]["vocab"], size=(cfg["batch"], cfg["arch"]["span"] + 1), dtype=np.int64)
    wx = torch.as_tensor(warm_rows[:, :-1], dtype=torch.int64)
    wy = torch.as_tensor(warm_rows[:, 1:], dtype=torch.int64)
    warm_lr = torch.tensor(cfg["lr"], dtype=torch.float32)
    m.train()
    for _ in range(2):
        engine.iteration(cfg, m, opt, wx, wy, warm_lr)
    with torch.no_grad():
        if zero_last_router:
            m.layers[-1].router.weight.zero_()
        for p in m.parameters():
            if p.requires_grad:
                opt.state[p]["step"].fill_(2048.0)
        for g in opt.param_groups:
            g["lr"].fill_(0.0005)

    base_ckpt = {
        "model": _clone_tree(m.state_dict()),
        "optimizer": _clone_tree(opt.state_dict()),
        "rng": torch.get_rng_state().clone(),
    }
    saved_lr = fork_mod.extract_base_lr(opt)

    def spawn_fn():
        m_new, opt_new = _make_cpu_model_opt(cfg)
        m_new.load_state_dict(_clone_tree(base_ckpt["model"]))
        opt_new.load_state_dict(_clone_tree(base_ckpt["optimizer"]))
        torch.set_rng_state(base_ckpt["rng"].clone())
        m_new.train()
        return m_new, opt_new

    return spawn_fn, saved_lr


def _make_roles_dict(fine_id, common_id, groups) -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "nested_fit.npz"
        fine_id = np.asarray(fine_id, dtype=np.int64)
        common_id = np.asarray(common_id, dtype=np.int64)
        groups = np.asarray(groups, dtype=np.int64)
        n = len(fine_id) + len(common_id)
        cf = np.arange(1024, dtype=np.int64) * 10 + 10
        cg = np.arange(1024, dtype=np.int64) * 10 + 20
        additive = np.ones((n + 3, 6), dtype=np.float64)
        for i, g in enumerate(groups):
            additive[i, g] = -1.0
        np.savez(
            p,
            fine_id=fine_id,
            common_id=common_id,
            cf=cf,
            cg=cg,
            group=groups,
            fake=(groups + 1) % 6,
            additive=additive,
        )
        return roles_mod.read_roles(p)


class _DeterministicSAE(TopKSAE):
    """Pure function of x shape/values (never targets) producing controlled top-k codes."""

    def __init__(self, dim: int, width: int, k: int, pattern: list[tuple[int, float]]):
        super().__init__(dim=dim, width=width, k=k)
        self.pattern = pattern

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert x.dtype == torch.float32 and not torch.is_autocast_enabled()
        n = x.shape[0]
        idx = torch.zeros((n, self.k), dtype=torch.long, device=x.device)
        val = torch.zeros((n, self.k), dtype=torch.float32, device=x.device)
        for i in range(n):
            raw_id, act = self.pattern[i % len(self.pattern)]
            idx[i, 0] = raw_id
            val[i, 0] = act
        return idx, val


def test_step_a_shared_clip_background_and_denominator() -> None:
    cfg = _make_cpu_cfg(batch=4, span=8)
    spawn_fn, saved_lr = _make_base_spawner(cfg, amplify_head=6.0)
    rng = np.random.default_rng(5)
    rows_a = rng.integers(0, cfg["arch"]["vocab"], size=(4, 9), dtype=np.int64)
    x_a = torch.as_tensor(rows_a[:, :-1], dtype=torch.int64)
    y_a = torch.as_tensor(rows_a[:, 1:], dtype=torch.int64)
    npos = 32

    # 14 background (-1) + 3 positions per group 0..5 = 32 positions
    a_labels = np.array([-1] * 14 + [g for g in range(6) for _ in range(3)], dtype=np.int64)

    m, _ = spawn_fn()
    step_a = fork_mod.compute_step_a_grads(cfg, m, x_a, y_a, a_labels)
    clip_coef = step_a["clip_coef"]
    assert float(step_a["full_grad_norm_t"].item()) > 1.0
    assert float(clip_coef.item()) < 1.0
    expected_clip = torch.clamp(1.0 / (step_a["full_grad_norm_t"] + 1e-6), max=1.0)
    torch.testing.assert_close(clip_coef, expected_clip, rtol=0.0, atol=0.0)

    # Independent reference forward for denominator, background, and decomposition checks
    m_ref, _ = spawn_fn()
    out = m_ref(x_a, last=False, trace=False)
    ce_vec = F.cross_entropy(out["logits"].flatten(0, -2), y_a.reshape(-1), reduction="none")
    w1_ref = m_ref.layers[-1].expert_w1
    w2_ref = m_ref.layers[-1].expert_w2
    labels_t = torch.as_tensor(a_labels, dtype=torch.int64)
    bg_mask = labels_t == -1

    # Check denominator is full N=32, not mask.sum()
    bg_loss_ref = (ce_vec * bg_mask.float()).sum() / float(npos)
    assert abs(step_a["arm_unscaled_ce"][0] - float(bg_loss_ref.item())) < 1e-6
    assert step_a["arm_mask_counts"][0] == 14
    gw1_bg, gw2_bg = torch.autograd.grad(bg_loss_ref, (w1_ref, w2_ref), retain_graph=True)
    torch.testing.assert_close(step_a["arm_w_grads"][0][0], gw1_bg, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(step_a["arm_w_grads"][0][1], gw2_bg, rtol=1e-6, atol=1e-6)

    sum_w1 = gw1_bg.clone()
    sum_w2 = gw2_bg.clone()
    for g in range(6):
        mask_arm = bg_mask | (labels_t == g)
        arm_loss_ref = (ce_vec * mask_arm.float()).sum() / float(npos)
        assert abs(step_a["arm_unscaled_ce"][g + 1] - float(arm_loss_ref.item())) < 1e-6
        assert step_a["arm_mask_counts"][g + 1] == 17
        gw1_a, gw2_a = torch.autograd.grad(arm_loss_ref, (w1_ref, w2_ref), retain_graph=True)
        torch.testing.assert_close(step_a["arm_w_grads"][g + 1][0], gw1_a, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(step_a["arm_w_grads"][g + 1][1], gw2_a, rtol=1e-6, atol=1e-6)
        sum_w1 = sum_w1 + (gw1_a - gw1_bg)
        sum_w2 = sum_w2 + (gw2_a - gw2_bg)

    # Full clipped target gradients equal (bg + sum_g delta_g) * shared clip_coef
    w1_name, w2_name = fork_mod.target_param_names(m_ref)
    torch.testing.assert_close(
        sum_w1 * clip_coef, step_a["full_clipped_grads"][w1_name], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        sum_w2 * clip_coef, step_a["full_clipped_grads"][w2_name], rtol=1e-5, atol=1e-6
    )

    # Verify apply_step_a scales arm target grads by the exact shared clip_coef
    m_arm, opt_arm = spawn_fn()
    fork_mod.apply_step_a(m_arm, opt_arm, saved_lr, step_a, arm_idx=2)
    torch.testing.assert_close(
        m_arm.layers[-1].expert_w1.grad,
        step_a["arm_w_grads"][2][0] * clip_coef,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        m_arm.layers[-1].expert_w2.grad,
        step_a["arm_w_grads"][2][1] * clip_coef,
        rtol=0.0,
        atol=0.0,
    )


def test_native_engine_iteration_exact_match() -> None:
    cfg = _make_cpu_cfg(batch=4, span=8)
    spawn_fn, saved_lr = _make_base_spawner(cfg, amplify_head=4.0)
    rng = np.random.default_rng(19)
    rows_a = rng.integers(0, cfg["arch"]["vocab"], size=(4, 9), dtype=np.int64)
    x_a = torch.as_tensor(rows_a[:, :-1], dtype=torch.int64)
    y_a = torch.as_tensor(rows_a[:, 1:], dtype=torch.int64)
    a_labels = np.array([-1] * 20 + [0, 1, 2, 3, 4, 5] * 2, dtype=np.int64)

    m, _ = spawn_fn()
    step_a = fork_mod.compute_step_a_grads(cfg, m, x_a, y_a, a_labels)
    check = fork_mod.verify_native_step(cfg, spawn_fn, x_a, y_a, saved_lr, step_a)
    assert check["exact"] is True
    assert check["max_param_diff"] == 0.0
    assert check["max_opt_diff"] == 0.0
    assert check["loss_diff"] == 0.0
    assert check["aux_diff"] == 0.0
    assert check["grad_norm_diff"] == 0.0
    assert check["loads_diff"] == 0.0


def test_eval_ce_fp32_mode_tf32_and_no_grad() -> None:
    cfg = _make_cpu_cfg(batch=2, span=6)
    m, _ = _make_cpu_model_opt(cfg)
    rng = np.random.default_rng(29)
    rows = rng.integers(0, cfg["arch"]["vocab"], size=(2, 7), dtype=np.int64)

    observed = []

    def spy_hook(_module, _inp, _out):
        observed.append(
            (
                m.training,
                torch.is_grad_enabled(),
                torch.is_autocast_enabled(),
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
            )
        )

    handle = m.lm_head.register_forward_hook(spy_hook)
    prev_m = torch.backends.cuda.matmul.allow_tf32
    prev_c = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        m.train()
        ce1 = fork_mod.eval_ce_fp32(m, rows)
        assert m.training is True
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        m.eval()
        ce2 = fork_mod.eval_ce_fp32(m, rows)
        assert m.training is False
    finally:
        handle.remove()
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c

    assert observed == [(False, False, False, False, False)] * 2
    assert ce1.shape == (12,) and ce1.dtype == np.float32
    assert np.array_equal(ce1, ce2)

    with torch.no_grad():
        m.eval()
        logits = m(torch.as_tensor(rows[:, :-1], dtype=torch.int64), last=False)["logits"].float()
        ref = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            torch.as_tensor(rows[:, 1:], dtype=torch.int64).reshape(-1),
            reduction="none",
        ).numpy()
    assert np.allclose(ce1, ref, rtol=1e-6, atol=1e-6)


def test_branch_isolation_clocks_dose_and_target_invariance() -> None:
    cfg = _make_cpu_cfg(batch=6, span=8)
    spawn_fn, saved_lr = _make_base_spawner(cfg, amplify_head=3.0, zero_last_router=True)

    # Verify two spawned branches share zero tensor storage pointers
    m1, opt1 = spawn_fn()
    m2, opt2 = spawn_fn()
    ptrs1 = {p.data_ptr() for p in m1.parameters()} | {b.data_ptr() for b in m1.buffers()}
    ptrs2 = {p.data_ptr() for p in m2.parameters()} | {b.data_ptr() for b in m2.buffers()}
    for g in opt1.param_groups:
        ptrs1.add(g["lr"].data_ptr())
    for g in opt2.param_groups:
        ptrs2.add(g["lr"].data_ptr())
    for st in opt1.state.values():
        ptrs1.update(v.data_ptr() for v in st.values())
    for st in opt2.state.values():
        ptrs2.update(v.data_ptr() for v in st.values())
    assert ptrs1.isdisjoint(ptrs2)
    expected_clocks = fork_mod.check_clocks(m1, opt1, 2048)
    assert expected_clocks == sum(1 for p in m1.parameters() if p.requires_grad)
    del m1, opt1, m2, opt2

    # 12 F features: even raw IDs 0,2,4,6,8,10 are donors (groups 0..5); odd 1,3,5,7,9,11 are recipients
    fine_id = np.arange(12, dtype=np.int64)
    common_id = np.array([0, 1], dtype=np.int64)
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0, 1], dtype=np.int64)
    roles = _make_roles_dict(fine_id, common_id, groups)

    # 48 positions: 36 donor positions (6 per group 0..5) + 12 recipient positions (background)
    pattern_f = [(2 * (i % 6), 2.0) for i in range(36)] + [(1, 2.0)] * 12
    pattern_g = [(1, 1.5)] * 48
    nets = {
        "F": _DeterministicSAE(dim=16, width=1024, k=16, pattern=pattern_f),
        "G": _DeterministicSAE(dim=16, width=1024, k=16, pattern=pattern_g),
    }

    rng = np.random.default_rng(41)
    rows_a = rng.integers(0, cfg["arch"]["vocab"], size=(6, 9), dtype=np.int64)
    rows_b = rng.integers(0, cfg["arch"]["vocab"], size=(6, 9), dtype=np.int64)
    rows_c = rng.integers(0, cfg["arch"]["vocab"], size=(12, 9), dtype=np.int64)

    npz, report = fork_mod.run_trial(
        j=0,
        cfg=cfg,
        spawn_fn=spawn_fn,
        nets=nets,
        roles=roles,
        rows_a=rows_a,
        rows_b=rows_b,
        rows_c=rows_c,
        side="F",
        k_steps=2,
        base_step=2048,
        base_tokens=16777216,
        saved_lr=saved_lr,
        verify_native=True,
    )

    # Shapes, dtypes, and required NPZ keys
    assert npz["losses"].shape == (7, 2, 48) and npz["losses"].dtype == np.float32
    assert npz["before"].shape == (48,) and npz["before"].dtype == np.float32
    assert npz["counts"].shape == (4, 4, 6)
    for prefix in ("A", "B"):
        for k in ("token", "target", "pos", "weights", "picked", "val_F", "val_G"):
            assert f"{prefix}_{k}" in npz
        for k in ("X", "F", "G"):
            assert npz[f"{prefix}_{k}"].dtype == np.float16

    # Equal dose across all 6 groups and per ordered Top-2 stratum
    per_group = report["sampling"]["A_matched_per_group"]
    assert per_group == [6, 6, 6, 6, 6, 6]
    assert report["sampling"]["A_matched_total"] == 36
    assert report["step_A"]["arm_mask_counts"]["background"] == 12
    for g in range(6):
        assert report["step_A"]["arm_mask_counts"][str(g)] == 18

    # Clocks advance 2048 -> 2049 -> 2051 across all 7 arms; only target params/moments differ at step A
    bg = report["branches"]["background"]["step_A"]
    for name in fork_mod.ARM_NAMES:
        br = report["branches"][name]
        assert br["step_A"]["clock"] == 2049
        assert br["step_A"]["clock_count"] == expected_clocks
        assert [c["clock"] for c in br["C_steps"]] == [2050, 2051]
        assert br["after_C"]["clock"] == 2051
        assert br["step_A"]["non_target_param_sha"] == bg["non_target_param_sha"]
        assert br["step_A"]["non_target_opt_sha"] == bg["non_target_opt_sha"]
    assert any(
        report["branches"][str(g)]["step_A"]["target_param_sha"] != bg["target_param_sha"]
        for g in range(6)
    )
    assert any(
        report["branches"][str(g)]["step_A"]["target_opt_sha"] != bg["target_opt_sha"]
        for g in range(6)
    )
    assert report["native_check"]["exact"] is True

    # Mutating final target tokens on A and B must not alter sampling labels or IDs
    rows_a_mut = rows_a.copy()
    rows_b_mut = rows_b.copy()
    rows_a_mut[:, -1] = (rows_a_mut[:, -1] + 1) % cfg["arch"]["vocab"]
    rows_b_mut[:, -1] = (rows_b_mut[:, -1] + 1) % cfg["arch"]["vocab"]
    m_chk, _ = spawn_fn()
    obs_a_mut = roles_mod.capture(m_chk, rows_a_mut, nets, roles)
    obs_b_mut = roles_mod.capture(m_chk, rows_b_mut, nets, roles)
    a_id_mut = roles_mod.assign(obs_a_mut, roles, "F", role=0)
    a_labels_mut, counts_mut = roles_mod.match(obs_a_mut, a_id_mut, roles, key="group", seed=117)
    b_f_mut = roles_mod.assign(obs_b_mut, roles, "F", role=1)
    b_g_mut = roles_mod.assign(obs_b_mut, roles, "G", role=1)
    assert np.array_equal(a_id_mut, npz["A_id"])
    assert np.array_equal(a_labels_mut, npz["A_labels"])
    assert np.array_equal(counts_mut, npz["counts"])
    assert np.array_equal(b_f_mut, npz["B_F_id"])
    assert np.array_equal(b_g_mut, npz["B_G_id"])


def test_cli_defaults_pilot_and_bounds() -> None:
    d = fork_mod.parse_args(["run0"])
    assert (d.tag, d.world, d.dictionary, d.side, d.begin, d.trials, d.k_steps, d.pilot) == (
        "run0", 2841, 61, "F", 0, 16, 32, False
    )
    p = fork_mod.parse_args(["run1", "--pilot"])
    assert (p.trials, p.k_steps, p.pilot) == (1, 2, True)
    c = fork_mod.parse_args(
        ["run2", "--world", "2842", "--dictionary", "62", "--side", "G", "--begin", "16", "--trials", "16"]
    )
    assert (c.world, c.dictionary, c.side, c.begin, c.trials, c.k_steps) == (2842, 62, "G", 16, 16, 32)
    with _TC.assertRaises(AssertionError):
        fork_mod.parse_args(["bad", "--begin", "20", "--trials", "16"])
    with _TC.assertRaises(AssertionError):
        fork_mod.parse_args(["bad2", "--begin", "-1", "--trials", "1"])


def test_verify_sources_skips_heldout_and_detects_tamper() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        lm = "2841_base_02_ph_heads"

        def write_file(rel: str, text: str) -> str:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            return u.sha(path)

        n10e_files = {
            f"train/{lm}/config.json": write_file(f"remote/n10e/results/train/{lm}/config.json", "{}"),
            f"train/{lm}/final.pt": write_file(f"remote/n10e/results/train/{lm}/final.pt", "ckpt"),
            f"train/{lm}/tail_2048.npz": "0" * 64,  # intentionally invalid/missing heldout
        }
        u.save(root / "remote/n10e/results/manifest.json", {"files": n10e_files})

        n11a_files = {
            f"train/{lm}/source.json": write_file(f"remote/n11a/results/train/{lm}/source.json", "{}"),
            f"train/{lm}/s61/F/final.pt": write_file(f"remote/n11a/results/train/{lm}/s61/F/final.pt", "f"),
            f"train/{lm}/s61/G/final.pt": write_file(f"remote/n11a/results/train/{lm}/s61/G/final.pt", "g"),
            f"train/{lm}/s61/nested_fit.npz": write_file(f"remote/n11a/results/train/{lm}/s61/nested_fit.npz", "fit"),
            f"train/{lm}/observed.npz": "0" * 64,  # intentionally missing/unreferenced
        }
        u.save(root / "remote/n11a/results/manifest.json", {"files": n11a_files})

        dclm_files = {
            "train.npy": write_file("inputs/dclm_e2e/train.npy", "train"),
            "train_index.npy": write_file("inputs/dclm_e2e/train_index.npy", "idx"),
            "eval.npy": "0" * 64,  # intentionally invalid/missing heldout
        }
        u.save(root / "inputs/dclm_e2e/manifest.json", {"files": dclm_files})

        got = fork_mod.verify_sources(2841, 61, root=root)
        assert got["lm"] == lm
        assert got["shas"]["dclm_train"] == dclm_files["train.npy"]

        # Tampering with train.npy must fail verification
        (root / "inputs/dclm_e2e/train.npy").write_text("tampered")
        with _TC.assertRaises(AssertionError):
            fork_mod.verify_sources(2841, 61, root=root)


if __name__ == "__main__":
    test_step_a_shared_clip_background_and_denominator()
    test_native_engine_iteration_exact_match()
    test_eval_ce_fp32_mode_tf32_and_no_grad()
    test_branch_isolation_clocks_dose_and_target_invariance()
    test_cli_defaults_pilot_and_bounds()
    test_verify_sources_skips_heldout_and_detects_tamper()
    print("ALL TESTS PASSED")
