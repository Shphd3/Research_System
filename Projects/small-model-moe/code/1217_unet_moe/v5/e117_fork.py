"""E117b cross-document AdamW fork probe testing SAE preference clusters on 3L PerLayer MoE."""
from __future__ import annotations

import argparse
import shutil
import sys
import time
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

import e117_roles as roles_mod
import engine
import universal as u

ARM_NAMES = ("background", "0", "1", "2", "3", "4", "5")
A_BASE = 495536
B_BASE = 503728
C_BASE = 511920


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E117b cross-document AdamW fork probe")
    p.add_argument("tag", type=str)
    p.add_argument("--world", type=int, choices=(2841, 2842), default=2841)
    p.add_argument("--dictionary", type=int, choices=(61, 62), default=61)
    p.add_argument("--side", choices=("F", "G"), default="F")
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args(argv)
    if args.trials is None:
        args.trials = 1 if args.pilot else 16
    args.k_steps = 2 if args.pilot else 32
    assert 0 <= args.begin and args.trials >= 1 and args.begin + args.trials <= 32
    return args


def verify_sources(world: int, dictionary: int, root: Path | None = None) -> dict:
    base = u.ROOT if root is None else Path(root)
    lm = f"{world}_base_02_ph_heads"

    n10e_dir = base / "remote" / "n10e" / "results"
    n10e_manifest_path = n10e_dir / "manifest.json"
    n10e_manifest = u.read(n10e_manifest_path)
    n10e_rels = (f"train/{lm}/config.json", f"train/{lm}/final.pt")
    u.check_files(n10e_dir, {k: n10e_manifest["files"][k] for k in n10e_rels})

    n11a_dir = base / "remote" / "n11a" / "results"
    n11a_manifest_path = n11a_dir / "manifest.json"
    n11a_manifest = u.read(n11a_manifest_path)
    s_rel = f"train/{lm}/s{dictionary}"
    n11a_rels = (
        f"train/{lm}/source.json",
        f"{s_rel}/F/final.pt",
        f"{s_rel}/G/final.pt",
        f"{s_rel}/nested_fit.npz",
    )
    u.check_files(n11a_dir, {k: n11a_manifest["files"][k] for k in n11a_rels})

    dclm_dir = base / "inputs" / "dclm_e2e"
    dclm_manifest_path = dclm_dir / "manifest.json"
    dclm_manifest = u.read(dclm_manifest_path)
    dclm_rels = ("train.npy", "train_index.npy")
    u.check_files(dclm_dir, {k: dclm_manifest["files"][k] for k in dclm_rels})

    return {
        "lm": lm,
        "config_path": n10e_dir / n10e_rels[0],
        "ckpt_path": n10e_dir / n10e_rels[1],
        "source_path": n11a_dir / n11a_rels[0],
        "dict_f_path": n11a_dir / n11a_rels[1],
        "dict_g_path": n11a_dir / n11a_rels[2],
        "nested_fit_path": n11a_dir / n11a_rels[3],
        "train_path": dclm_dir / "train.npy",
        "shas": {
            "n10e_manifest": u.sha(n10e_manifest_path),
            "n10e_config": n10e_manifest["files"][n10e_rels[0]],
            "n10e_final": n10e_manifest["files"][n10e_rels[1]],
            "n11a_manifest": u.sha(n11a_manifest_path),
            "n11a_source": n11a_manifest["files"][n11a_rels[0]],
            "n11a_F": n11a_manifest["files"][n11a_rels[1]],
            "n11a_G": n11a_manifest["files"][n11a_rels[2]],
            "n11a_nested_fit": n11a_manifest["files"][n11a_rels[3]],
            "dclm_manifest": u.sha(dclm_manifest_path),
            "dclm_train": dclm_manifest["files"]["train.npy"],
            "dclm_train_index": dclm_manifest["files"]["train_index.npy"],
        },
    }


def target_param_names(model: nn.Module) -> tuple[str, str]:
    idx = len(model.layers) - 1
    return (f"layers.{idx}.expert_w1", f"layers.{idx}.expert_w2")


def extract_base_lr(opt: torch.optim.Optimizer) -> torch.Tensor:
    g0 = opt.param_groups[0]
    lr0 = g0["lr"]
    assert torch.is_tensor(lr0) and lr0.ndim == 0
    scale0 = g0["scale"]
    base_lr = lr0.detach().clone() if scale0 == 1.0 else (lr0.detach().clone() / scale0)
    for g in opt.param_groups:
        torch.testing.assert_close(g["lr"], base_lr * g["scale"], rtol=0.0, atol=0.0)
    return base_lr


def check_clocks(model: nn.Module, opt: torch.optim.Optimizer, expected_step: int) -> int:
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        assert int(opt.state[p]["step"].item()) == expected_step
    return len(trainable)


def state_digests(model: nn.Module, opt: torch.optim.Optimizer) -> dict[str, str]:
    targets = set(target_param_names(model))
    nt_p, nt_o, tg_p, tg_o = [], [], [], []
    for name, p in sorted(model.named_parameters()):
        arr = p.detach().cpu().numpy()
        st = opt.state[p]
        st_arrs = [
            st["step"].detach().cpu().numpy(),
            st["exp_avg"].detach().cpu().numpy(),
            st["exp_avg_sq"].detach().cpu().numpy(),
        ]
        if name in targets:
            tg_p.append(arr)
            tg_o.extend(st_arrs)
        else:
            nt_p.append(arr)
            nt_o.extend(st_arrs)
    return {
        "non_target_param_sha": u.digest(*nt_p),
        "non_target_opt_sha": u.digest(*nt_o),
        "target_param_sha": u.digest(*tg_p),
        "target_opt_sha": u.digest(*tg_o),
    }


def target_moment_stats(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    w1_before: torch.Tensor,
    w2_before: torch.Tensor,
) -> dict:
    last = model.layers[-1]
    out = {}
    for label, p, before in (("w1", last.expert_w1, w1_before), ("w2", last.expert_w2, w2_before)):
        delta = (p.detach() - before).float()
        st = opt.state[p]
        m = st["exp_avg"].detach().float()
        v = st["exp_avg_sq"].detach().float()
        g = p.grad.detach().float()
        out[f"{label}_grad_norm"] = float(g.norm().item())
        out[f"{label}_update_norm"] = float(delta.norm().item())
        out[f"{label}_expert_update_norms"] = [float(x) for x in delta.flatten(1).norm(dim=1).cpu().tolist()]
        out[f"{label}_m_norm"] = float(m.norm().item())
        out[f"{label}_v_norm"] = float(v.norm().item())
        out[f"{label}_expert_m_norms"] = [float(x) for x in m.flatten(1).norm(dim=1).cpu().tolist()]
        out[f"{label}_expert_v_norms"] = [float(x) for x in v.flatten(1).norm(dim=1).cpu().tolist()]
    return out


@torch.no_grad()
def eval_ce_fp32(model: nn.Module, rows: np.ndarray) -> np.ndarray:
    device = model.layers[-1].router.weight.device
    was_training = model.training
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    try:
        x = torch.as_tensor(rows[:, :-1].astype(np.int64), device=device).contiguous()
        y = torch.as_tensor(rows[:, 1:].astype(np.int64), device=device).contiguous()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            logits = model(x, last=False, trace=False)["logits"].float()
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="none",
            )
    finally:
        model.train(was_training)
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    out = loss.detach().cpu().numpy().astype(np.float32)
    assert np.isfinite(out).all()
    return out


def compute_step_a_grads(
    cfg: dict,
    model: nn.Module,
    x_a: torch.Tensor,
    y_a: torch.Tensor,
    a_labels: np.ndarray,
) -> dict:
    assert model.training
    model.zero_grad(set_to_none=True)
    device = x_a.device
    use_bf16 = bool(cfg["bf16"] and device.type == "cuda")

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(x_a, last=False, trace=False)
        logits_flat = out["logits"].flatten(0, -2)
        y_flat = y_a.reshape(-1)
        ce_vec = F.cross_entropy(logits_flat, y_flat, reduction="none")
        loss_full = F.cross_entropy(logits_flat, y_flat, ignore_index=-100)
        aux = out["aux"]
        total = loss_full + cfg["lb"] * aux
        loads = out["loads"].detach().clone()

    labels_t = torch.as_tensor(a_labels, dtype=torch.int64, device=device)
    assert labels_t.shape == (y_flat.numel(),)
    bg_mask = labels_t == -1
    arm_masks = [bg_mask] + [bg_mask | (labels_t == g) for g in range(6)]

    w1 = model.layers[-1].expert_w1
    w2 = model.layers[-1].expert_w2
    denom = float(y_flat.numel())
    arm_w_grads = []
    arm_unscaled_ce = []
    arm_mask_counts = []
    for mask in arm_masks:
        arm_mask_counts.append(int(mask.sum().item()))
        arm_loss = (ce_vec * mask.to(dtype=ce_vec.dtype)).sum() / denom
        arm_unscaled_ce.append(float(arm_loss.detach().item()))
        gw1, gw2 = torch.autograd.grad(arm_loss, (w1, w2), retain_graph=True)
        arm_w_grads.append((gw1.detach().clone(), gw2.detach().clone()))

    total.backward()
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    clip_coef = torch.clamp(1.0 / (grad_norm + 1e-6), max=1.0)
    full_clipped_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return {
        "full_clipped_grads": full_clipped_grads,
        "arm_w_grads": arm_w_grads,
        "arm_unscaled_ce": arm_unscaled_ce,
        "arm_mask_counts": arm_mask_counts,
        "clip_coef": clip_coef.detach().clone(),
        "loads": loads,
        "full_loss_t": loss_full.detach().clone(),
        "full_aux_t": aux.detach().clone(),
        "full_grad_norm_t": grad_norm.detach().clone(),
        "full_total_t": total.detach().clone(),
    }


def apply_step_a(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    saved_lr: torch.Tensor,
    step_a: dict,
    arm_idx: int | None = None,
) -> None:
    assert model.training
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"].copy_(saved_lr * g["scale"])
    for name, p in model.named_parameters():
        if name in step_a["full_clipped_grads"]:
            p.grad = step_a["full_clipped_grads"][name].clone()
    if arm_idx is not None:
        clip_coef = step_a["clip_coef"]
        gw1, gw2 = step_a["arm_w_grads"][arm_idx]
        last = model.layers[-1]
        last.expert_w1.grad = (gw1 * clip_coef).to(dtype=last.expert_w1.dtype).clone()
        last.expert_w2.grad = (gw2 * clip_coef).to(dtype=last.expert_w2.dtype).clone()
    opt.step()
    model.update_balance(step_a["loads"])


def verify_native_step(
    cfg: dict,
    spawn_fn,
    x_a: torch.Tensor,
    y_a: torch.Tensor,
    saved_lr: torch.Tensor,
    step_a: dict,
) -> dict:
    m_probe, opt_probe = spawn_fn()
    apply_step_a(m_probe, opt_probe, saved_lr, step_a, arm_idx=None)

    m_ref, opt_ref = spawn_fn()
    ref_row = engine.iteration(cfg, m_ref, opt_ref, x_a, y_a, saved_lr)

    loss_diff = float((step_a["full_loss_t"] - ref_row[0]).abs().max().item())
    aux_diff = float((step_a["full_aux_t"] - ref_row[1]).abs().max().item())
    gn_diff = float((step_a["full_grad_norm_t"] - ref_row[2]).abs().max().item())
    total_diff = float((step_a["full_total_t"] - ref_row[3]).abs().max().item())
    loads_diff = float((step_a["loads"].flatten() - ref_row[4:]).abs().max().item())
    torch.testing.assert_close(step_a["full_loss_t"], ref_row[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(step_a["full_aux_t"], ref_row[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(step_a["full_grad_norm_t"], ref_row[2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(step_a["full_total_t"], ref_row[3], rtol=0.0, atol=0.0)
    torch.testing.assert_close(step_a["loads"].flatten(), ref_row[4:], rtol=0.0, atol=0.0)

    max_param_diff = 0.0
    for (k1, p1), (k2, p2) in zip(m_probe.named_parameters(), m_ref.named_parameters(), strict=True):
        assert k1 == k2
        torch.testing.assert_close(p1, p2, rtol=0.0, atol=0.0)
        max_param_diff = max(max_param_diff, float((p1 - p2).abs().max().item()))
    for (k1, b1), (k2, b2) in zip(m_probe.named_buffers(), m_ref.named_buffers(), strict=True):
        assert k1 == k2
        torch.testing.assert_close(b1, b2, rtol=0.0, atol=0.0)

    max_opt_diff = 0.0
    for g1, g2 in zip(opt_probe.param_groups, opt_ref.param_groups, strict=True):
        torch.testing.assert_close(g1["lr"], g2["lr"], rtol=0.0, atol=0.0)
        assert g1["weight_decay"] == g2["weight_decay"] and g1["scale"] == g2["scale"]
    for p1, p2 in zip(m_probe.parameters(), m_ref.parameters(), strict=True):
        s1, s2 = opt_probe.state[p1], opt_ref.state[p2]
        assert s1.keys() == s2.keys()
        for k in s1:
            torch.testing.assert_close(s1[k], s2[k], rtol=0.0, atol=0.0)
            max_opt_diff = max(max_opt_diff, float((s1[k] - s2[k]).abs().max().item()))

    fp = engine.fingerprint(m_probe)
    del m_probe, opt_probe, m_ref, opt_ref
    return {
        "exact": True,
        "max_param_diff": max_param_diff,
        "max_opt_diff": max_opt_diff,
        "loss_diff": loss_diff,
        "aux_diff": aux_diff,
        "grad_norm_diff": gn_diff,
        "total_diff": total_diff,
        "loads_diff": loads_diff,
        "param_fingerprint": fp,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _peak_bytes(device: torch.device) -> int:
    return int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0


def run_trial(
    j: int,
    cfg: dict,
    spawn_fn,
    nets: dict,
    roles: dict,
    rows_a: np.ndarray,
    rows_b: np.ndarray,
    rows_c: np.ndarray,
    side: str,
    k_steps: int,
    base_step: int,
    base_tokens: int,
    saved_lr: torch.Tensor,
    verify_native: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    batch = cfg["batch"]
    assert rows_a.shape[0] == batch and rows_b.shape[0] == batch
    assert rows_c.shape[0] == k_steps * batch
    npos = rows_b.shape[0] * (rows_b.shape[1] - 1)

    m0, opt0 = spawn_fn()
    device = m0.layers[-1].router.weight.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t_trial = time.monotonic()

    clock_count = check_clocks(m0, opt0, base_step)
    obs_a = roles_mod.capture(m0, rows_a, nets, roles)
    obs_b = roles_mod.capture(m0, rows_b, nets, roles)
    a_id = roles_mod.assign(obs_a, roles, side, role=0)
    a_labels, counts = roles_mod.match(obs_a, a_id, roles, key="group", seed=117 + j)
    b_f_id = roles_mod.assign(obs_b, roles, "F", role=1)
    b_g_id = roles_mod.assign(obs_b, roles, "G", role=1)
    before = eval_ce_fp32(m0, rows_b)

    x_a = torch.as_tensor(rows_a[:, :-1].astype(np.int64), device=device).contiguous()
    y_a = torch.as_tensor(rows_a[:, 1:].astype(np.int64), device=device).contiguous()
    step_a = compute_step_a_grads(cfg, m0, x_a, y_a, a_labels)
    del m0, opt0

    native_check = (
        verify_native_step(cfg, spawn_fn, x_a, y_a, saved_lr, step_a)
        if verify_native
        else None
    )

    c_batches = [
        (
            torch.as_tensor(rows_c[s * batch : (s + 1) * batch, :-1].astype(np.int64), device=device).contiguous(),
            torch.as_tensor(rows_c[s * batch : (s + 1) * batch, 1:].astype(np.int64), device=device).contiguous(),
        )
        for s in range(k_steps)
    ]

    losses = np.empty((7, 2, npos), dtype=np.float32)
    branches = {}
    ref_nt_param_sha = None
    ref_nt_opt_sha = None

    for a, name in enumerate(ARM_NAMES):
        _sync(device)
        t_arm = time.monotonic()
        m_arm, opt_arm = spawn_fn()
        assert check_clocks(m_arm, opt_arm, base_step) == clock_count
        w1_before = m_arm.layers[-1].expert_w1.detach().clone()
        w2_before = m_arm.layers[-1].expert_w2.detach().clone()

        apply_step_a(m_arm, opt_arm, saved_lr, step_a, arm_idx=a)
        assert check_clocks(m_arm, opt_arm, base_step + 1) == clock_count
        m_stats = target_moment_stats(m_arm, opt_arm, w1_before, w2_before)
        digests = state_digests(m_arm, opt_arm)
        if ref_nt_param_sha is None:
            ref_nt_param_sha = digests["non_target_param_sha"]
            ref_nt_opt_sha = digests["non_target_opt_sha"]
        else:
            assert digests["non_target_param_sha"] == ref_nt_param_sha
            assert digests["non_target_opt_sha"] == ref_nt_opt_sha

        losses[a, 0] = eval_ce_fp32(m_arm, rows_b)
        assert m_arm.training

        c_records = []
        _sync(device)
        t_c = time.monotonic()
        for s, (x_c, y_c) in enumerate(c_batches):
            _sync(device)
            t_s = time.monotonic()
            row = engine.iteration(cfg, m_arm, opt_arm, x_c, y_c, saved_lr)
            _sync(device)
            dt_s = time.monotonic() - t_s
            row_np = row.detach().cpu().numpy().astype(np.float64)
            assert np.isfinite(row_np).all()
            expected_clk = base_step + 2 + s
            assert check_clocks(m_arm, opt_arm, expected_clk) == clock_count
            c_records.append(
                {
                    "c_step": s + 1,
                    "clock": expected_clk,
                    "ce": float(row_np[0]),
                    "aux": float(row_np[1]),
                    "grad_norm": float(row_np[2]),
                    "total": float(row_np[3]),
                    "loads": [float(v) for v in row_np[4:]],
                    "seconds": dt_s,
                }
            )
        _sync(device)
        c_seconds = time.monotonic() - t_c

        losses[a, 1] = eval_ce_fp32(m_arm, rows_b)
        _sync(device)
        arm_seconds = time.monotonic() - t_arm
        c_tokens = k_steps * npos
        branches[name] = {
            "arm_index": a,
            "step_A": {
                "unscaled_ce": step_a["arm_unscaled_ce"][a],
                "mask_count": step_a["arm_mask_counts"][a],
                "clock": base_step + 1,
                "clock_count": clock_count,
                **digests,
                **m_stats,
                "b_ce_k0": float(losses[a, 0].mean()),
            },
            "C_steps": c_records,
            "after_C": {
                "clock": base_step + 1 + k_steps,
                "b_ce_k_end": float(losses[a, 1].mean()),
                "c_seconds": c_seconds,
                "c_tokens": c_tokens,
                "c_tokens_per_sec": c_tokens / c_seconds,
            },
            "branch_seconds": arm_seconds,
            "peak_bytes": _peak_bytes(device),
        }
        del m_arm, opt_arm

    _sync(device)
    trial_seconds = time.monotonic() - t_trial

    npz_payload = {
        "losses": losses,
        "before": before,
        "A_labels": a_labels,
        "A_id": a_id,
        "B_F_id": b_f_id,
        "B_G_id": b_g_id,
        "counts": counts,
    }
    for prefix, obs in (("A", obs_a), ("B", obs_b)):
        for k in ("token", "target", "pos", "weights", "picked", "val_F", "val_G"):
            npz_payload[f"{prefix}_{k}"] = obs[k]
        for k in ("X", "F", "G"):
            npz_payload[f"{prefix}_{k}"] = obs[k].astype(np.float16)

    tokens_total = 7 * (1 + k_steps) * npos
    report = {
        "trial": j,
        "seed": 117 + j,
        "side": side,
        "arms": list(ARM_NAMES),
        "k_points": [0, k_steps],
        "data": {
            "A_slice": [A_BASE + j * batch, A_BASE + (j + 1) * batch],
            "B_slice": [B_BASE + j * batch, B_BASE + (j + 1) * batch],
            "C_slice": [C_BASE + j * 1024, C_BASE + j * 1024 + k_steps * batch],
            "C_block_slice": [C_BASE + j * 1024, C_BASE + (j + 1) * 1024],
            "A_sha": u.digest(rows_a),
            "B_sha": u.digest(rows_b),
            "C_sha": u.digest(rows_c),
            "A_rows": int(rows_a.shape[0]),
            "B_rows": int(rows_b.shape[0]),
            "C_rows": int(rows_c.shape[0]),
            "C_steps": k_steps,
        },
        "sampling": {
            "A_donor_positions": int((a_id >= 0).sum()),
            "A_matched_total": int((a_labels >= 0).sum()),
            "A_matched_per_group": [int((a_labels == g).sum()) for g in range(6)],
            "B_F_recip_positions": int((b_f_id >= 0).sum()),
            "B_G_recip_positions": int((b_g_id >= 0).sum()),
            "counts": counts.tolist(),
        },
        "step_A": {
            "base_step": base_step,
            "base_tokens": int(base_tokens),
            "after_step": base_step + 1,
            "lr": float(saved_lr.item()),
            "full_ce": float(step_a["full_loss_t"].item()),
            "full_aux": float(step_a["full_aux_t"].item()),
            "full_total": float(step_a["full_total_t"].item()),
            "full_grad_norm": float(step_a["full_grad_norm_t"].item()),
            "clip_coef": float(step_a["clip_coef"].item()),
            "loads": [float(v) for v in step_a["loads"].flatten().cpu().tolist()],
            "arm_unscaled_ce": dict(zip(ARM_NAMES, step_a["arm_unscaled_ce"], strict=True)),
            "arm_mask_counts": dict(zip(ARM_NAMES, step_a["arm_mask_counts"], strict=True)),
        },
        "b_before_mean_ce": float(before.mean()),
        "branches": branches,
        "native_check": native_check,
        "seconds": trial_seconds,
        "tokens_total": tokens_total,
        "tokens_per_sec": tokens_total / trial_seconds,
        "peak_bytes": _peak_bytes(device),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return npz_payload, report


def copy_code(out: Path) -> list[str]:
    code_dir = out / "code"
    root = _CODE_ROOT.resolve()
    candidates = [
        _V5_DIR / "e117_fork.py",
        _V5_DIR / "e117_roles.py",
        _MOE_DIR / "engine.py",
        _MOE_DIR / "per_layer.py",
        _MOE_DIR / "pyramid.py",
        _MOE_DIR / "universal.py",
        _MOE_DIR / "terms.py",
        _CODE_ROOT / "1216_causal_experts" / "topk_sae.py",
        _CODE_ROOT / "1216_causal_experts" / "util.py",
        _CODE_ROOT / "1216_causal_experts" / "events.py",
        _CODE_ROOT / "1215_attention_update_allocation" / "telemetry.py",
    ]
    for mod in list(sys.modules.values()):
        fpath = getattr(mod, "__file__", None)
        if fpath:
            p = Path(fpath).resolve()
            if p.suffix == ".py" and root in p.parents:
                candidates.append(p)
    copied = []
    seen = set()
    for src in candidates:
        p = src.resolve()
        if p in seen:
            continue
        seen.add(p)
        rel = p.relative_to(root)
        dst = code_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        copied.append(str(rel))
    return sorted(copied)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)

    out = u.ROOT / "analysis" / args.tag
    out.mkdir(parents=True, exist_ok=False)

    t0 = time.monotonic()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    src = verify_sources(args.world, args.dictionary)
    cfg = u.read(src["config_path"])
    assert cfg["batch"] == 32 and cfg["lb"] == 0.01 and cfg["arch"]["depth"] == 3
    src_info = u.read(src["source_path"])
    roles = roles_mod.read_roles(src["nested_fit_path"])
    nets = {
        "F": roles_mod.load_dict(src["dict_f_path"]),
        "G": roles_mod.load_dict(src["dict_g_path"]),
    }

    ckpt_path = src["ckpt_path"]

    def spawn_fn():
        m, opt = engine.make_model(cfg)
        step, tokens = engine.load_state(cfg, ckpt_path, m, opt)
        assert step == 2048
        m.train()
        return m, opt

    m_init, opt_init = engine.make_model(cfg)
    base_step, base_tokens = engine.load_state(cfg, ckpt_path, m_init, opt_init)
    assert base_step == 2048
    lm_fp = engine.fingerprint(m_init)
    assert lm_fp == src_info["lm_sha"]
    clock_count = check_clocks(m_init, opt_init, base_step)
    saved_lr = extract_base_lr(opt_init)
    del m_init, opt_init

    train_mmap = np.load(src["train_path"], mmap_mode="r")
    trials_summary = []
    first_native_check = None

    for idx, j in enumerate(range(args.begin, args.begin + args.trials)):
        c_lo = C_BASE + j * 1024
        assert len(train_mmap) >= c_lo + 1024
        rows_a = np.array(train_mmap[A_BASE + j * 32 : A_BASE + (j + 1) * 32], copy=True)
        rows_b = np.array(train_mmap[B_BASE + j * 32 : B_BASE + (j + 1) * 32], copy=True)
        rows_c = np.array(train_mmap[c_lo : c_lo + args.k_steps * 32], copy=True)
        assert rows_a.shape == (32, 257) and rows_b.shape == (32, 257)
        assert rows_c.shape == (args.k_steps * 32, 257)

        npz_payload, report = run_trial(
            j=j,
            cfg=cfg,
            spawn_fn=spawn_fn,
            nets=nets,
            roles=roles,
            rows_a=rows_a,
            rows_b=rows_b,
            rows_c=rows_c,
            side=args.side,
            k_steps=args.k_steps,
            base_step=base_step,
            base_tokens=base_tokens,
            saved_lr=saved_lr,
            verify_native=(idx == 0),
        )
        if idx == 0:
            first_native_check = report["native_check"]

        npz_path = out / f"trial_{j:02d}.npz"
        json_path = out / f"trial_{j:02d}.json"
        np.savez_compressed(npz_path, **npz_payload)
        report["npz_sha"] = u.sha(npz_path)
        u.save(json_path, report)
        trials_summary.append(
            {
                "trial": j,
                "npz": npz_path.name,
                "npz_sha": report["npz_sha"],
                "json": json_path.name,
                "json_sha": u.sha(json_path),
                "seconds": report["seconds"],
                "b_before_mean_ce": report["b_before_mean_ce"],
            }
        )
        print(
            f"trial {j:02d}",
            f"matched={report['sampling']['A_matched_total']}",
            f"before={report['b_before_mean_ce']:.5f}",
            f"sec={report['seconds']:.2f}",
            flush=True,
        )

    copied_code = copy_code(out)
    u.save(out / "config.json", cfg)
    settings = {
        "tag": args.tag,
        "world": args.world,
        "dictionary": args.dictionary,
        "side": args.side,
        "begin": args.begin,
        "trials": args.trials,
        "pilot": args.pilot,
        "k_points": [0, args.k_steps],
        "arms": list(ARM_NAMES),
        "lm": src["lm"],
        "sources": src["shas"],
        "fingerprints": {
            "lm_sha": lm_fp,
            "base_step": base_step,
            "base_tokens": int(base_tokens),
            "clock_count": clock_count,
            "lr_2048": float(saved_lr.item()),
        },
        "native_check": first_native_check,
        "code_files": copied_code,
        "trials_summary": trials_summary,
        "runtime": {
            "started_utc": started_utc,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seconds": time.monotonic() - t0,
            "peak_bytes": int(torch.cuda.max_memory_allocated()),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        },
    }
    u.save(out / "settings.json", settings)
    u.seal(
        out,
        {
            "kind": "e117_fork",
            "tag": args.tag,
            "lm": src["lm"],
            "world": args.world,
            "dictionary": args.dictionary,
            "side": args.side,
            "begin": args.begin,
            "trials": args.trials,
            "pilot": args.pilot,
            "k_points": [0, args.k_steps],
        },
    )
    manifest = u.read(out / "manifest.json")
    u.check_files(out, manifest["files"])
    assert not any(p.name == "final.pt" for p in out.rglob("*"))


if __name__ == "__main__":
    main()
