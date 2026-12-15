"""Acceptance checks for the isolated split-attention copy. Run on the target device.

python verify_architecture.py --out audit/receipt
Tests 1–5 use small CPU fixtures, test 6 uses full configs on meta, and test 7
runs the unscaled A0 architectures for 20 CUDA BF16 updates each. A fixed synthetic
batch is reused to test learnability. Nothing is submitted to a scheduler.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import importlib.util
import json
import math
import platform
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from model import Qwen3Config, Qwen3LM
from rankone import ExtractionScheduler, GeometryAdamW, RankOneLinear, rankone_modules, spectral_check
from train import (architecture_objective, configure_rankone_layers, effective_hash,
                   prepare_rank_shapes, resolve_config, restore_rng, save_checkpoint)

ROOT = Path(__file__).resolve().parent
CONFIGS = ("a0_8l_d1024_baseline", "a0_8l_dual_softmax_rankone",
           "a0_8l_yoco_hier_qo_experts", "qwen06b_mid_split_experts")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def errors(result, reference):
    delta = result.detach().float() - reference.detach().float()
    return {"max_abs": float(delta.abs().max()),
            "relative_l2": float(delta.norm() / reference.detach().float().norm().clamp_min(1e-20))}


def checked_errors(result, reference, limit):
    measured = errors(result, reference)
    require(all(v < limit for v in measured.values()), f"{measured} must both be below {limit}")
    return measured


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_original(stem):
    filepath = ROOT / "provenance" / "original" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"audit_original_{stem}", filepath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def config(name):
    return resolve_config(ROOT / "configs" / f"{name}.json")


def tiny(*, split=True, pool=False, experts=False, smooth=False, router="annealed_gate"):
    """Small FP32 oracle has GQA, three layers and two different consumer layers."""
    source = config(CONFIGS[-1])
    fields = {f.name for f in dataclasses.fields(Qwen3Config)}
    dims = {"hidden_size": 32, "intermediate_size": 48, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8, "num_hidden_layers": 3,
            "vocab_size": 73, "max_seq_len": 16}
    unknown = set(dims) - fields
    require(not unknown, f"Qwen3Config fixture fields missing {unknown}")
    cfg = copy.deepcopy(source)
    model_cfg = {k: v for k, v in cfg["model"].items()
                 if k not in {"split_attention", "shared_kv_pool", "hier_qo_experts", "a0_moe"}}
    model_cfg.update(dims)
    if split:
        model_cfg["split_attention"] = {"enabled": True, "target_layers": [0, 1, 2],
                                        "fusion": "smooth_gate" if smooth else "direct", "gamma_init": 0.}
    if pool:
        model_cfg["shared_kv_pool"] = {"enabled": True, "producer_last_layer": 0}
    if experts:
        model_cfg["hier_qo_experts"] = {"enabled": True, "target_layers": [1, 2],
            "router_mode": router, "num_experts": 4, "rank": 2, "hard_after_steps": 0,
            "top_k": 1, "temperature_start": 1., "temperature_end": 1., "anneal_steps": 1,
            "load_balance_weight": 0., "ortho_loss_weight": 0.}
    cfg["model"] = model_cfg
    cfg["rankone"] = dict(enabled=True, target_layers=[0, 1, 2],
                          target_suffixes=["q_proj", "k_proj", "v_proj", "o_proj"],
                          expert_scale_mode="fixed_at_extraction", geometry_step_mode="grouped",
                          step0_check=False, expert_mutual_orthogonality=True,
                          forward_mode="factorized", strategy="fixed_exact",
                          extraction_interval_optimizer_steps=10000, threshold_tolerance=1e-6)
    return cfg


def build(cfg, device="cpu"):
    with torch.device(device):
        model = Qwen3LM(Qwen3Config(**cfg["model"]))
        if cfg["rankone"].get("enabled"):
            configure_rankone_layers(model, cfg)
    return model


def sample(seed=117, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(0, 73, (2, 9), generator=g).to(device)
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


def optimizer(model, cfg=None):
    if cfg is None:
        return GeometryAdamW(model, 0.001, weight_decay=0., step_mode="grouped")
    opt = cfg["optimizer"]
    return GeometryAdamW(model, float(opt["lr"]), (float(opt["beta1"]), float(opt["beta2"])),
                         float(opt["eps"]), float(opt["weight_decay"]),
                         cfg["rankone"].get("geometry_step_mode", "interleaved"))


def update(model, opt, cfg, x, y, step=0):
    opt.zero_grad()
    logits, raw, metrics = model(x, step=step, return_details=True, monitor=True)
    loss, lm, _ = architecture_objective(logits, y, raw, cfg)
    loss.backward()
    gradnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 100., error_if_nonfinite=True)
    require(math.isfinite(float(loss.detach())) and float(gradnorm) > 0, "invalid update")
    opt.step()
    return float(lm.detach()), metrics


@torch.no_grad()
def extract_to(model, rank, opt=None, step=1):
    """Fixture only: place tau between singular values to request an exact target rank."""
    names = set()
    for name, proj in rankone_modules(model):
        delta = rank - proj.rank
        if delta <= 0:
            continue
        singular = torch.linalg.svdvals(proj.projected_residual().float())
        threshold = (singular[delta - 1] + singular[delta]) * 0.5
        proj.tau.copy_(threshold)
        names.add(name)
    result = spectral_check(model, step, 1e-6, names, "audit_controlled_spectrum", "batch")
    require(result.changed and result.events, f"spectral_check did not extract rank {rank}")
    if opt is not None:
        opt.on_extraction(result.replacements)
    require(all(m.rank == rank for _, m in rankone_modules(model)), "extracted rank mismatch")
    return result


def test1():
    old_rank = load_original("rankone")
    old_model = load_original("model")
    modes = []
    x = torch.randn(2, 5, 13)
    for orth in (True, False):
        for method in ("factorized", "combined_factorized", "materialized"):
            for scale in ("fixed_at_extraction", "fixed_tau", "learnable"):
                w, bias = torch.randn(11, 13) * .15, torch.randn(11) * .1
                layer = RankOneLinear(w, bias, scale)
                ref = old_rank.RankOneLinear(w, bias, scale)
                a, s, vh = torch.linalg.svd(w, full_matrices=False)
                for mod in (layer, ref):
                    mod.forward_mode = method
                    mod.expert_mutual_orthogonality = orth
                    mod.tau.copy_(s[0])
                    mod.append(a[:, 0], vh[0], s[0])
                common, residual = layer.forward_split(x)
                audit = checked_errors(common + residual, ref(x), 1e-5)
                require(torch.equal(layer(x), ref(x)), "legacy RankOneLinear forward changed")
                modes.append(dict(orth=orth, mode=method, scale=scale, **audit))
    cfg = tiny(split=False)
    kwargs = {k: v for k, v in cfg["model"].items() if k in {f.name for f in dataclasses.fields(old_model.Qwen3Config)}}
    ref_model = old_model.Qwen3LM(old_model.Qwen3Config(**kwargs)).eval()
    x, _ = sample()
    dense_cfg = copy.deepcopy(cfg)
    dense_cfg["rankone"]["enabled"] = False
    dense = build(dense_cfg).eval()
    dense.load_state_dict(ref_model.state_dict(), strict=True)
    require(torch.equal(dense(x), ref_model(x)), "disabled dense path changed")
    old_rank.convert_rankone(ref_model, tuple(cfg["rankone"]["target_suffixes"]), "fixed_at_extraction")
    current = build(cfg).eval()
    extract_to(current, 1)
    # The reference lives in a separate Python module with its own RankOneLinear class.
    for name, layer in old_rank.rankone_modules(ref_model):
        src = current.get_submodule(name)
        layer.u = torch.nn.Parameter(torch.empty_like(src.u))
        layer.v = torch.nn.Parameter(torch.empty_like(src.v))
        layer.expert_scales = torch.empty_like(src.expert_scales)
    ref_model.load_state_dict(current.state_dict(), strict=True)
    canonical = ref_model(x)
    require(torch.equal(canonical, current(x)), "disabled rank-one path changed")
    smooth = build(tiny(smooth=True)).eval()
    prepare_rank_shapes(smooth, {n: m.rank for n, m in rankone_modules(current)})
    match = smooth.load_state_dict(current.state_dict(), strict=False)
    require(not match.unexpected_keys and all(k.endswith("gamma") for k in match.missing_keys),
            f"unexpected gate-only checkpoint mapping: {match}")
    zero_gate = checked_errors(smooth(x), canonical, 1e-5)
    return {"legacy_dense_bitwise_equal": True, "legacy_rankone_bitwise_equal": True,
            "zero_gamma_logits": zero_gate, "split": modes}


def dynamic_steps(wrapped, model, opt, cfg, worker=0, rewrap=None):
    x, y = sample(421 + worker)
    pre_loss, pre = update(wrapped, opt, cfg, x, y)
    rows = []
    for r in (1, 4):
        # Broadcast spectral_check's threshold on every worker via identical synced weights.
        result = extract_to(model, r, opt, step=r)
        if rewrap is not None:
            del wrapped
            wrapped = rewrap(model)
        loss, meta = update(wrapped, opt, cfg, x, y, step=r)
        leakage = max(float(m.diagnostics()["residual_leakage_ratio"]) for _, m in rankone_modules(model))
        require(leakage < 1e-5, f"residual leakage {leakage}")
        require(any(v.get("common_active") for v in meta["layers"].values()),
                "rank>0 failed to enable the independent common path")
        for name, module in rankone_modules(model):
            for side in ("u", "v"):
                state = opt.state[f"{name}.{side}"]
                require(state["exp_avg"].shape == getattr(module, side).shape and
                        len(state["age"]) == r and int(state["age"][-1]) == 1,
                        f"Adam state expansion failed in {name}.{side}")
        rows.append({"rank": r, "loss": loss, "residual_leakage_ratio": leakage,
                     "extraction_events": len(result.events)})
    require(not any(v.get("common_active") for v in pre["layers"].values()), "rank-zero path ran common")
    return {"rank0_loss": pre_loss, "transitions": rows}


def ddp_worker(rank, rendezvous, receipt):
    torch.set_num_threads(1)
    torch.manual_seed(29)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        cfg = tiny()
        model = build(cfg)
        def wrap(m):
            return DDP(m, find_unused_parameters=True, broadcast_buffers=True)
        summary = dynamic_steps(wrap(model), model, optimizer(model), cfg, rank, wrap)
        hashes = [None, None]
        dist.all_gather_object(hashes, effective_hash(model))
        require(hashes[0] == hashes[1], "DDP workers diverged after rank expansion")
        if rank == 0:
            Path(receipt).write_text(json.dumps(dict(summary, common_hash=hashes[0])), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test2():
    cfg = tiny()
    model = build(cfg)
    local = dynamic_steps(model, model, optimizer(model), cfg)
    cfg["rankone"]["expert_mutual_orthogonality"] = False
    unconstrained = build(cfg)
    independently_normalized = dynamic_steps(unconstrained, unconstrained, optimizer(unconstrained), cfg)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        receipt = root / "ddp.json"
        mp.spawn(ddp_worker, (root.joinpath("gloo-store").resolve().as_uri(), str(receipt)),
                 nprocs=2, join=True)
        return {"stiefel": local, "independent_unit_columns": independently_normalized,
                "two_gloo_workers": json.loads(receipt.read_text(encoding="utf-8"))}

@torch.no_grad()
def test3():
    x, _ = sample()
    trials = []
    for pool, leaves in ((False, False), (True, False), (True, True)):
        cfg = tiny(pool=pool, experts=leaves)
        model = build(cfg).eval()
        extract_to(model, 1)
        if leaves:
            for attn in expert_layers(model):
                for leaf in [*attn.experts.q_leaves, *attn.experts.o_leaves]:
                    leaf.b.normal_(std=.04)
        if pool:
            bank = model.layers[0].self_attn
            with patch.object(bank, "make_kv", wraps=bank.make_kv) as make_kv:
                original, _, monitor = model(x, step=8, return_details=True, monitor=True)
                require(make_kv.call_count == 1, "producer K/V recomputed for consumers")
            for index in (1, 2):
                layer = model.layers[index].self_attn
                require(monitor["layers"][str(index)]["kv_source_layer"] == 0 and
                        not hasattr(layer, "k_proj") and not hasattr(layer, "v_proj"),
                        f"consumer {index} failed shared-K/V ownership")
        else:
            original, _, monitor = model(x, step=8, return_details=True, monitor=True)
        require(all("common" in v and "residual" in v for v in monitor["layers"].values()),
                "causality fixture did not run both attention branches")
        maximum = 0.
        for end in (1, 4, 7):
            amended = x.clone()
            amended[:, end:] = (amended[:, end:] + 1) % 73
            second = model(amended, step=8)
            maximum = max(maximum, checked_errors(second[:, :end], original[:, :end], 1e-6)["max_abs"])
            require(not torch.equal(second[:, end:], original[:, end:]), "suffix perturbation had no effect")
        trials.append({"pool": pool, "leaves": leaves, "prefix_max_abs": maximum})
    control_routes = {}
    for mode in ("oracle", "random_fixed", "readout_only"):
        check = tiny(split=mode != "readout_only", experts=True, router=mode)
        fixture = build(check).eval()
        labels = torch.tensor([0, 3]) if mode == "oracle" else None
        if mode == "readout_only":
            require(all(not p.requires_grad for l in fixture.layers for p in l.self_attn.parameters()),
                    "readout control leaves a trainable attention parameter")
            banks = list(fixture.readout.values())
        else:
            extract_to(fixture, 1)
            banks = [a.experts for a in expert_layers(fixture)]
        for bank in banks:
            for leaf in [*bank.q_leaves, *bank.o_leaves]:
                leaf.b.normal_(std=.04)
        a = fixture(x, family_id=labels, step=8)
        amended = x.clone()
        amended[:, 4:] = (amended[:, 4:] + 1) % 73
        b = fixture(amended, family_id=labels, step=8)
        control_routes[mode] = checked_errors(a[:, :4], b[:, :4], 1e-6)
    return {"prefix_lengths": [1, 4, 7], "trials": trials, "control_routes": control_routes}


def expert_layers(model):
    return [layer.self_attn for layer in model.layers if getattr(layer.self_attn, "experts", None) is not None]


def gradnorm(parameters, *, selected=True):
    params = list(parameters)
    require(params and all(p.grad is not None for p in params), "missing gradient")
    values = [float(p.grad.detach().float().norm()) for p in params]
    require(all(math.isfinite(x) and (x > 0 if selected else x == 0) for x in values),
            f"unexpected gradient norms (selected={selected}): {values}")
    return values


def test4():
    cfg = tiny(smooth=True, experts=True, pool=True)
    model = build(cfg)
    extract_to(model, 1)
    x, y = sample()
    layers = expert_layers(model)
    require(len(layers) == 2, "expected two expert layers")
    for a in layers:
        e = a.experts
        require(all(torch.count_nonzero(leaf.b) == 0 for leaf in [*e.q_leaves, *e.o_leaves]),
                "B must be zero initialized")
        with torch.no_grad():
            # Nonzero deltas and nonzero gamma expose all differentiable paths.
            # At the exact identity initialization several task derivatives vanish by design.
            for leaf in [*e.q_leaves, *e.o_leaves]:
                leaf.b.normal_(std=.15)
            a.gamma.fill_(.6)
            e.router.up.bias.zero_()
            e.router.up.bias[0] = 2.0
            e.router.up.weight.mul_(.1)
    logits, raw, observed = model(x, step=8, return_details=True, monitor=True)
    # Deliberately isolate task gradients from cross-leaf regularization and balance.
    F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.flatten()).backward()
    results = []
    for a in layers:
        e = a.experts
        require(e.router.down.out_features == 8, "router bottleneck not 8-D")
        results.append(dict(shared_root=gradnorm([a.q_proj.residual, a.o_proj.residual]),
            selected=gradnorm([*e.q_leaves[0].parameters(), *e.o_leaves[0].parameters()]),
            inactive=gradnorm((p for leaf in [*e.q_leaves[1:], *e.o_leaves[1:]] for p in leaf.parameters()),
                              selected=False),
            router=gradnorm(e.router.parameters()), gamma=gradnorm([a.gamma])))
    cfg["model"]["hier_qo_experts"]["ortho_loss_weight"] = .35
    other = build(cfg)
    prepare_rank_shapes(other, {n: m.rank for n, m in rankone_modules(model)})
    other.load_state_dict(model.state_dict())
    leaves = [p for a in expert_layers(other) for group in (a.experts.q_leaves, a.experts.o_leaves)
              for leaf in group for p in leaf.parameters()]
    pred, aux, _ = other(x, step=8, return_details=True, monitor=True)
    _, _, weighted = architecture_objective(pred, y, aux, cfg)
    objective = weighted["orthogonality"]
    require(float(objective.detach()) > 0, "orthogonality component missing")
    objective.backward()
    largest_grad = max(float(p.grad.norm()) for p in leaves if p.grad is not None)
    require(math.isfinite(largest_grad) and largest_grad > 0, "orthogonality has no finite gradient")
    def overlap():
        vals = [a.experts.geometry()[1] for a in expert_layers(other)]
        return float(torch.stack(vals).mean().detach())
    before = overlap()
    snapshots = [p.detach().clone() for p in leaves]
    with torch.no_grad():
        for lr in (.01, .003, .001, .0003, .0001):
            for p, saved in zip(leaves, snapshots):
                if p.grad is not None:
                    p.copy_(saved - lr * p.grad)
            after = overlap()
            if after < before:
                break
    require(after < before, f"leaf subspace overlap did not shrink: {before} -> {after}")
    return {"top1_task_grads_per_layer": results, "overlap_before": before, "overlap_after": after,
            "orth_max_grad_norm": largest_grad, "orth_gradient_step_lr": lr}


def test5():
    cfg = tiny(smooth=True, pool=True, experts=True)
    cfg["model"]["split_attention"]["gamma_init"] = .3
    cfg["model"]["hier_qo_experts"]["hard_after_steps"] = 12
    first = build(cfg)
    opt = optimizer(first)
    scheduler = ExtractionScheduler(cfg["rankone"], first)
    x, y = sample()
    update(first, opt, cfg, x, y, 0)
    events = extract_to(first, 1, opt).events
    update(first, opt, cfg, x, y, 1)
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "checkpoint.pt"
        con = {"sequence_length": int(x.size(1)), "tokens_per_optimizer_step": int(y.numel())}
        save_checkpoint(dest, first, opt, 2, 0, 1, con, events, scheduler=scheduler)
        state = torch.load(dest, map_location="cpu", weights_only=False)
        second = build(cfg)
        prepare_rank_shapes(second, state["rankone_ranks"], state.get("rankone_blocks"))
        second.load_state_dict(state["model"], strict=True)
        second_opt = optimizer(second)
        second_opt.load_state_dict(state["optimizer"])
        second_scheduler = ExtractionScheduler(cfg["rankone"], second)
        second_scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng_states"][0])
        before = checked_errors(first(x, step=2), second(x, step=2), 1e-12)
        first_hash = effective_hash(first)
        require(first_hash == effective_hash(second), "effective hash mismatch on load")
        update(first, opt, cfg, x, y, 2)
        update(second, second_opt, cfg, x, y, 2)
        changed = [n for n, p in first.named_parameters() if not torch.equal(p, second.get_parameter(n))]
        require(not changed, f"post-resume parameter mismatch: {changed}")
        require(opt.state.keys() == second_opt.state.keys(), "optimizer state keys differ")
        for name, vals in opt.state.items():
            for key, val in vals.items():
                require(torch.equal(val, second_opt.state[name][key]), f"optimizer state mismatch {name}.{key}")
        next_hash = effective_hash(first)
        require(next_hash != first_hash and effective_hash(second) == next_hash, "one-step effective hash mismatch")
        return {"saved_rank": max(state["rankone_ranks"].values()), "resume_logits": before,
                "parameter_max_abs_after_next_step": 0., "compared_parameters": len(list(first.parameters())),
                "checkpoint_effective_hash": first_hash, "next_step_effective_hash": next_hash}


def ledger_entry(name):
    cfg = config(name)
    model = build(cfg, "meta")
    params = dict(model.named_parameters())  # Deduplicated; tied output reads the full embedding weight.
    total = sum(p.numel() for p in params.values())
    attention = sum(p.numel() for k, p in params.items() if ".self_attn." in k)
    qo_added = sum(p.numel() for k, p in params.items()
                   if ".self_attn.experts." in k or k.startswith("readout."))
    gates = sum(p.numel() for k, p in params.items() if k.endswith((".gamma", ".alpha_res", ".log_input_scale")))
    all_soft = total
    all_hard = total
    # Independent token-local MoE accounting: each leaf in a group has identical size.
    for layer in model.layers:
        mlp = layer.mlp
        if hasattr(mlp, "experts"):
            sizes = [sum(p.numel() for p in leaf.parameters()) for leaf in mlp.experts]
            require(len(set(sizes)) == 1, "heterogeneous FFN experts need routing-distribution accounting")
            k = int(cfg["model"]["a0_moe"].get("top_k", 2))
            inactive = (len(sizes) - k) * sizes[0]
            all_soft -= inactive
            all_hard -= inactive
        attn = layer.self_attn
        e = getattr(attn, "experts", None)
        if e is not None:
            n = len(e.q_leaves)
            leaf_size = sum(p.numel() for leaf in (e.q_leaves[0], e.o_leaves[0]) for p in leaf.parameters())
            all_hard -= (n - e.router.top_k) * leaf_size
    return {"name": name, "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            "trainable_total": total, "active_soft_per_token": all_soft,
            "active_hard_per_token": all_hard, "attention_params": attention,
            "attention_pct": 100 * attention / total, "added_experts_and_gates": qo_added + gates,
            "added_pct": 100 * (qo_added + gates) / total, "rank_at_count": 0}


def test6():
    rows = [ledger_entry(name) for name in CONFIGS]
    require(rows[0]["trainable_total"] == 507_988_992, f"A0 reference total differs: {rows[0]}")
    require(rows[0]["active_hard_per_token"] == 281_496_576, f"A0 activated differs: {rows[0]}")
    return {"ledger": rows, "convention": "Unique trainable parameters in full-logit forward. "
            "Rank-zero initialization; tied vocabulary counted once; sparse FFN always top-2; "
            "both Q/O soft and post-anneal top-k reported. Aux/regularization excluded. "
            "These are routed parameter counts, not measured FLOPs."}

def one_smoke(name, out, device, batch, length):
    from a0_moe import update_load_bias
    from architecture_metrics import open_tensorboard, UpdateMetrics

    cfg = config(name)
    torch.manual_seed(1130)
    torch.cuda.manual_seed(1130)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build(cfg, device)
    opt = optimizer(model, cfg)
    model.train()
    generator = torch.Generator().manual_seed(1130)
    sequence = torch.randint(model.cfg.vocab_size, (batch, length + 1), generator=generator).to(device)
    x, y = sequence[:, :-1].contiguous(), sequence[:, 1:].contiguous()
    selected_layers = cfg["model"]["split_attention"]["target_layers"]
    first_split = selected_layers[0]
    pool = cfg["model"].get("shared_kv_pool", {})
    owner = min(first_split, int(pool["producer_last_layer"])) if pool.get("enabled") else first_split
    extract_names = {f"layers.{first_split}.self_attn.q_proj", f"layers.{owner}.self_attn.k_proj",
                     f"layers.{owner}.self_attn.v_proj"}
    missing = extract_names.difference(dict(rankone_modules(model)))
    require(not missing, f"smoke is missing required rank-one projections {missing}")
    writer = open_tensorboard(out, rank=0, resume_step=0)
    steps, event_count = [], 0
    verification = []
    try:
        with (out / "history.jsonl").open("x", encoding="utf-8") as history:
            def record(row):
                history.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                history.flush()
            for step in range(1, 21):
                synchronize(device)
                start = time.perf_counter()
                opt.zero_grad()
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    logits, raw, monitor = model(x, step=step - 1, return_details=True, monitor=True)
                    # The LM entrypoint deliberately returns FP32 for loss in certain head modes.
                    loss, lm, weighted = architecture_objective(logits.float(), y, raw, cfg)
                metric = UpdateMetrics(device)
                metric.add(y, lm, loss, raw, weighted)
                valid, metric_values = metric.reduce(expected_tokens=y.numel())
                loss.backward()
                gradnorm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                    float(cfg["optimizer"].get("grad_clip", 1.0)), error_if_nonfinite=True)
                require(torch.isfinite(loss.detach()).item(), f"nonfinite total at update {step}")
                opt.step()
                update_load_bias(model)
                if step == 5:
                    result = spectral_check(model, step, module_names=extract_names,
                        reason="single_smoke_boundary", extraction_mode="batch")
                    require(result.changed and {e["module"] for e in result.events} == extract_names,
                            f"step 5 extraction failed for {extract_names}")
                    opt.on_extraction(result.replacements)
                    event_count = len(result.events)
                    for entry in result.events:
                        record(entry)
                synchronize(device)
                elapsed = time.perf_counter() - start
                stats = {k: v for k, v in monitor.items() if isinstance(v, (int, float))}
                require("k_erank" in stats and all(math.isfinite(v) for v in stats.values()),
                        f"monitor missing singular-spectrum evidence at step {step}")
                tokens = y.numel() * step
                components = {k: {"raw": float(v.detach()), "weighted": float(weighted[k].detach())}
                              for k, v in raw.items()}
                row = {"event": "smoke_update", "step": step, "tokens_seen": tokens,
                       "lm_loss": float(lm.detach()), "total_loss": float(loss.detach()),
                       "grad_norm": float(gradnorm), "step_seconds": elapsed,
                       "peak_allocated_mib_to_date": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                       **stats}
                record(dict(event="spectral_monitor", step=step, training_tokens_seen=tokens,
                            sample="rank0_last_microbatch_pre_update", **monitor))
                record(dict(row, components=components))
                metric.write(writer, metric_values, valid, step, tokens, opt.defaults["lr"])
                if step > 5:
                    verification.append(any(v.get("common_active") for v in monitor["layers"].values()))
                steps.append(row)
                print(f"    {name}: {step:02}/20  LM={row['lm_loss']:.7f}  erank={row['k_erank']:.5f}  "
                      f"{elapsed:.3f}s  max_alloc={row['peak_allocated_mib_to_date']:.1f}MiB", flush=True)
    finally:
        writer.close()
    start_loss = statistics.mean(r["lm_loss"] for r in steps[:3])
    end_loss = statistics.mean(r["lm_loss"] for r in steps[-3:])
    require(end_loss < start_loss, f"fixed-batch mean LM loss failed to decrease: {start_loss} -> {end_loss}")
    require(all(verification) and event_count > 0, "common branch never activated after step 5")
    if cfg["model"].get("hier_qo_experts", {}).get("enabled"):
        require(any("expert_overlap" in row for row in steps[1:]), "leaf geometry never observed")
    return {"name": name, "dimensions": cfg["model"], "synthetic_batch": batch, "sequence_length": length,
            "optimizer": "native GeometryAdamW", "precision": "torch.autocast(cuda, bfloat16)",
            "device": torch.cuda.get_device_name(device), "first3_mean": start_loss, "last3_mean": end_loss,
            "extraction_boundary": 5, "extraction_events": event_count, "steps": steps,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024**2),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024**2),
            "median_step_seconds": statistics.median(r["step_seconds"] for r in steps)}


def test7(out, device, batch, length):
    require(device.type == "cuda" and torch.cuda.is_available(), "test 7 requires a CUDA-compatible accelerator")
    torch.cuda.set_device(device)
    require(torch.cuda.is_bf16_supported(), "device lacks BF16 autocast support")
    smokes = []
    for name in CONFIGS[1:3]:
        run_dir = out / name
        run_dir.mkdir()
        smokes.append(one_smoke(name, run_dir, device, batch, length))
        gc.collect()
        torch.cuda.empty_cache()
    return {"smokes": smokes, "data": "seeded random next-token batch reused across 20 updates per model",
            "limits": "Engineering sanity check with a constant LR and one controlled extraction boundary. "
                      "Time includes synchronized forward/backward, optimizer, diagnostics and extraction; no formal training."}


TESTS = [
    ("Legacy paths, split algebra and gamma-zero identity", test1),
    ("Rank 0→1→4, GeometryAdamW and CPU DDP rebuild", test2),
    ("Causal suffix invariance, shared KV and leaves", test3),
    ("Hard top-1 gradient isolation and orthogonal regularization", test4),
    ("Checkpoint reload and one-step optimizer trajectory", test5),
    ("Four full-architecture initial/active parameter ledgers", test6),
    ("Two full-A0 20-update CUDA BF16 synthetic smokes", test7),
]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", type=int, nargs="+", default=list(range(1, 8)),
                        choices=range(1, 8), help="Explicit subset for debugging; unselected cases are NOT RUN.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory for raw receipts.")
    parser.add_argument("--device", default="cuda:0", help="BF16 CUDA device for test 7; tests 1–5 use CPU.")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=16)
    args = parser.parse_args()
    if args.micro_batch < 1 or args.sequence_length < 2:
        parser.error("micro-batch ≥ 1 and sequence-length ≥ 2 are required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    receipt = {"schema_version": 1, "hardware": {"platform": platform.platform(),
               "python": sys.version.split()[0], "torch": torch.__version__, "cuda_runtime": torch.version.cuda},
               "tests": [], "ledger": [], "smokes": []}
    def write():
        tmp = out / "audit_results.tmp"
        tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False),
                       encoding="utf-8")
        tmp.replace(out / "audit_results.json")
    def note(line):
        print(line, flush=True)
        with (out / "audit.log").open("a", encoding="utf-8") as file:
            file.write(line + "\n")
    failed = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for i, (label, fn) in enumerate(TESTS, 1):
        item = {"id": i, "name": label, "status": "NOT RUN"}
        receipt["tests"].append(item)
        if i not in args.tests:
            write()
            continue
        torch.manual_seed(1357 + i)
        start = time.perf_counter()
        try:
            evidence = fn(out, device, args.micro_batch, args.sequence_length) if i == 7 else fn()
            item.update(status="PASS", evidence=evidence)
            if i == 6:
                receipt["ledger"] = evidence["ledger"]
            if i == 7:
                receipt["smokes"] = evidence["smokes"]
        except Exception as error:
            failed = True
            item.update(status="FAIL", error=str(error), traceback=traceback.format_exc())
        item["elapsed_seconds"] = time.perf_counter() - start
        note(f"[{i}/7] {item['status']}  {label}  {item['elapsed_seconds']:.3f}s")
        if item["status"] == "FAIL":
            note(item["traceback"])
        elif i < 7:
            note(json.dumps(item["evidence"], ensure_ascii=False))
        write()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(run())



