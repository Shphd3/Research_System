"""Same frozen A0 trunk, nested full-vocabulary supervised rank diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from conditional_capacity_readout_refit import (
    A0_RUN, DATA, EOS, PREFIX, SEQUENCE, TREE, DenseAlignedMoE, capture, confirmation_panel,
    indices, load_model, loss, verify,
)


SAMPLE_SIZES = (1024, 4096, 16384)
SEED = 291129
BANDS = ("overall", "rare_word", "sae_low", *(f"sae_{i}" for i in range(10)))
BATCH = 256
LR = .02
L2 = .5
SUBSPACE_LR = .0005


def freeze_panel(seed, evaluation_sequences):
    confirmation = confirmation_panel(indices(112940)["eval"], 112940 + 1729, evaluation_sequences)
    manifest = json.loads((TREE / "e16_tree_manifest.json").read_text())
    verify(DATA / "DEV_tokens.npy", manifest["dev_tokens_sha256"])
    verify(DATA / "EVAL_tokens.npy", manifest["eval_tokens_sha256"])
    all_dev = np.load(DATA / "DEV_tokens.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    # Nested document-prefix panels. Validation comes from a disjoint source interval.
    dev_sequence_sets = {"fit": rng.choice(np.arange(32, 680), 128, replace=False),
                         "validation": rng.choice(np.arange(760, 1024), 32, replace=False)}
    dev = {name: seq[:, None] * SEQUENCE + np.arange(PREFIX) for name, seq in dev_sequence_sets.items()}
    ends = np.flatnonzero(all_dev == EOS)
    docs = {name: np.unique(np.searchsorted(ends, np.r_[p.ravel(), p.ravel() + 1])) for name, p in dev.items()}
    assert not np.intersect1d(docs["fit"], docs["validation"]).size
    return dev, all_dev, confirmation, {"nested_sizes": list(SAMPLE_SIZES), "dev_tokens_sha256": manifest["dev_tokens_sha256"],
        "eval_tokens_sha256": manifest["eval_tokens_sha256"], "dev_sequences": {name: ids.tolist() for name, ids in dev_sequence_sets.items()},
        "dev_documents": {name: len(ids) for name, ids in docs.items()}, "first_dev_input_positions": PREFIX,
        "confirm_sequence_ids": confirmation["seq_ids"].tolist(), "eligible_eval_sequences": confirmation["eligible_full_sequences"],
        "eval_documents": confirmation["documents"], "eval_offsets": "128 uniform sample locations per sequence; complete 2048 causal inputs"}


def capture_all(out, milestone, seed, evaluation_sequences):
    dev, all_dev, confirmation, panel = freeze_panel(seed, evaluation_sequences)
    model, meta = load_model(DenseAlignedMoE, A0_RUN, milestone)
    print(f"{milestone}: verified A0", flush=True)
    h, targets = {}, {}
    for name, p in dev.items():
        h[name] = capture(model, torch.as_tensor(all_dev[p].astype(np.int64))).clone()
        targets[name] = torch.as_tensor(all_dev[p + 1].astype(np.int64)).flatten()
        print(f"{milestone}: {name} {len(h[name])} states", flush=True)
    meta["head_states"] = list(model.output_weight.shape)
    head = model.output_weight.detach().bfloat16().clone()
    h["eval"] = capture(model, confirmation["input_ids"], confirmation["offsets"]).clone()
    targets["eval"] = confirmation["targets"]
    print(f"{milestone}: eval {len(h['eval'])} states", flush=True)
    temporary = out / f"frozen_a0_{milestone}.pt.tmp"
    torch.save({"hidden": h, "head": head, "targets": targets, "meta": meta, "panel": panel,
                "eval_mask": confirmation["masks"], "eval_offsets": confirmation["offsets"].numpy()}, temporary)
    temporary.replace(temporary.with_suffix(""))


def score(h, y, head, complement=None, rotation=None):
    if rotation is not None:
        h = (h.float() + complement.float() @ rotation).bfloat16()
    return loss(h, y, head.bfloat16())


def supervised(h, targets, initial, size, permutation, complement=None):
    native = initial.float()
    weights = native.clone()
    rotation = None if complement is None else torch.zeros(complement["fit"].shape[-1], weights.shape[-1])
    n_steps = len(permutation.split(BATCH))
    dev_steps = {1, max(n_steps // 4, 1), max(n_steps // 2, 1), n_steps}

    def evaluate(set_name, head, rotate):
        aliases = None if complement is None else complement[set_name]
        return score(h[set_name], targets[set_name], head, aliases, rotate)

    initial_validation = evaluate("validation", weights, rotation).mean(dtype=np.float64)
    trace = [{"step": 0, "dev_nll": float(initial_validation)}]
    best = (float("inf"), None, None, None)
    batches = []
    for step, sample in enumerate(permutation.split(BATCH), 1):
        x = h["fit"][sample]
        if rotation is not None:
            rotation.requires_grad_(True)
            x = (x.float() + complement["fit"][sample].float() @ rotation).bfloat16()
        bf = weights.bfloat16().requires_grad_()
        objective = F.cross_entropy(F.linear(x, bf).float(), targets["fit"][sample])
        grads = torch.autograd.grad(objective, (bf,) if rotation is None else (bf, rotation))
        with torch.no_grad():
            weights.lerp_(native, 1 - 1 / (1 + LR * L2))
            weights.add_(grads[0], alpha=-LR / (1 + LR * L2))
            if rotation is not None:
                rotation.mul_(1 / (1 + SUBSPACE_LR * L2)).add_(grads[1], alpha=-SUBSPACE_LR / (1 + SUBSPACE_LR * L2))
                rotation.requires_grad_(False)
        batches.append(float(objective.detach()))
        if step in dev_steps:
            validation = float(evaluate("validation", weights, rotation).mean(dtype=np.float64))
            trace.append({"step": step, "dev_nll": validation})
            if validation < best[0]:
                best = validation, weights.clone(), None if rotation is None else rotation.clone(), step
    assert best[-1] > 0
    best_score, fitted, fitted_rotation, step = best
    selected = step if best_score < initial_validation else 0
    native_evaluation = evaluate("eval", native, None)
    fitted_evaluation = evaluate("eval", fitted, fitted_rotation)
    displacement = fitted - native
    delta_frobenius = float(torch.linalg.vector_norm(displacement))
    scale = float(torch.dot(displacement.flatten(), native.flatten()) / torch.dot(native.flatten(), native.flatten()))
    directional = float(torch.linalg.vector_norm(displacement.add_(native, alpha=-scale)))
    assert directional > 1e-4
    info = {"selected_step": selected, "best_nonzero_step": step, "trace": trace, "supervised_fit_token_count": size,
            "processed_supervised_tokens": size, "batch_loss": batches, "batch": BATCH, "vocab_parameters": native.numel(),
            "auxiliary_blend_parameters": 0 if fitted_rotation is None else fitted_rotation.numel(),
            "head_residual_norm": delta_frobenius, "head_residual_norm_without_global_scale": directional,
            "subspace_blend_norm": 0. if fitted_rotation is None else float(torch.linalg.vector_norm(fitted_rotation)),
            "learning_rate": LR, "l2_anchor": L2, "input_blend_learning_rate": None if fitted_rotation is None else SUBSPACE_LR}
    return {"step0": native_evaluation, "best_nonzero": fitted_evaluation,
            "selected": fitted_evaluation if selected else native_evaluation}, info


def rank_basis(h, size):
    chosen = h[:size].float()
    _, vectors = torch.linalg.eigh((chosen.T @ chosen).double())
    return vectors.flip(1).float().contiguous()


def fixed_basis(h, size, method):
    if method == "random":
        generator = torch.Generator().manual_seed(SEED + 900)
        return torch.linalg.qr(torch.randn(1024, 1024, generator=generator)).Q
    if method == "pca":
        return rank_basis(h["fit"], size)
    raise ValueError(method)


def run_fit(out, milestone, seeds):
    cached = torch.load(out / f"frozen_a0_{milestone}.pt", map_location="cpu", mmap=True, weights_only=False)
    hidden, y, original = (cached[key] for key in ("hidden", "targets", "head"))
    native = loss(hidden["eval"], y["eval"], original)
    print(f"{milestone}: frozen native EVAL done", flush=True)
    raw = {"native_unmodified": native}
    details = []
    # Fix orientation from the same unlabeled DEV fit pool for all labeled sample sizes.
    axes = fixed_basis(hidden, SAMPLE_SIZES[-1], "pca")
    rotated = {name: (h.float() @ axes).bfloat16() for name, h in hidden.items()}
    reprojected = (original.float() @ axes).contiguous()
    for size in SAMPLE_SIZES:
        modes = ["full1024", "learned896", "pca896"]
        if size == SAMPLE_SIZES[-1]:
            modes.append("random896")
        order = torch.randperm(size, generator=torch.Generator().manual_seed(seeds + size))
        for mode in modes:
            width = 1024 if mode == "full1024" else 896
            working, head = rotated, reprojected
            if mode == "random896":
                random = fixed_basis(hidden, size, "random")
                working = {name: (h.float() @ random).bfloat16() for name, h in hidden.items()}
                head = (original.float() @ random).contiguous()
            x = {name: matrix[:, :width].contiguous() for name, matrix in working.items()}
            a = head[:, :width].contiguous()
            blend = {name: matrix[:, width:].contiguous() for name, matrix in working.items()} if mode == "learned896" else None
            losses, info = supervised(x, y, a, size, order, blend)
            info.update(mode=mode, size=size, structural_max_rank=width)
            details.append(info)
            raw.update({f"{size}_{mode}_{variant}": a for variant, a in losses.items()})
            print(f"{milestone}: {size} {mode} chosen {info['selected_step']}, best nonzero {info['best_nonzero_step']}, "
                  f"DEV {min(row['dev_nll'] for row in info['trace']):.6f}", flush=True)
    np.savez_compressed(out / f"supervised_rank_{milestone}_position_losses.npz", seq_ids=cached["panel"]["confirm_sequence_ids"],
                        offsets=cached["eval_offsets"], targets=y["eval"].numpy(), **raw)
    result = dict(tokens=milestone, checkpoint=cached["meta"], panel=cached["panel"], arms=details,
                  common_basis="PCA fit once per checkpoint, to all 16,384 unlabeled DEV fit positions, including covariates outside the smaller labeled prefixes; fixed common initialization of all three nested supervised budgets.",
                  rank_contract="All vocabulary rows and all readout coordinates are supervised. PCA modes share the same orthobasis and their common initial matrix columns. PCA896 fixes input subspace; learned896 learns a 128x896 map from discarded to retained coordinates and keeps output rank <=896; random896 fixes a same-rank orthobasis. No bias.",
                  dtype="Frozen BF16 model, FP32 master head, BF16 full-vocabulary matrix products, FP32 NLL. Validation includes step zero; best nonzero is also scored.")
    summarize(out, result, raw, cached["eval_mask"], seeds + 6)


def fit_all_labels(out, milestone, seed):
    cached = torch.load(out / f"frozen_a0_{milestone}.pt", map_location="cpu", mmap=True, weights_only=False)
    hidden, y, original = (cached[key] for key in ("hidden", "targets", "head"))
    axes = rank_basis(hidden["fit"], SAMPLE_SIZES[-1])
    states = {case: (h.float() @ axes).bfloat16().contiguous() for case, h in hidden.items()}
    native_rotated = (original.float() @ axes).contiguous()
    raw = {"native_unmodified": loss(hidden["eval"], y["eval"], original)}
    details = []
    for width in (1024, 896):
        mode = "full1024" if width == 1024 else "learned896"
        anchor = native_rotated[:, :width].contiguous()
        working = anchor.bfloat16().requires_grad_()
        gradients = torch.zeros_like(anchor)
        remainder = {case: state[:, width:].contiguous() for case, state in states.items()}
        x = {case: state[:, :width].contiguous() for case, state in states.items()}
        rotation = None if width == 1024 else torch.zeros(1024 - width, width, requires_grad=True)
        rotation_grad = None if rotation is None else torch.zeros_like(rotation)
        base_validation = float(score(x["validation"], y["validation"], anchor).mean(dtype=np.float64))
        base_eval = score(x["eval"], y["eval"], anchor)
        for start in range(0, SAMPLE_SIZES[-1], BATCH):
            stop = start + BATCH
            selection = slice(start, stop)
            inp = x["fit"][selection]
            if rotation is not None:
                inp = (inp.float() + remainder["fit"][selection].float() @ rotation).bfloat16()
            objective = F.cross_entropy(F.linear(inp, working).float(), y["fit"][selection])
            gradients_here = torch.autograd.grad(objective, (working,) if rotation is None else (working, rotation))
            gradients.add_(gradients_here[0])
            if rotation_grad is not None:
                rotation_grad.add_(gradients_here[1])
            if stop not in SAMPLE_SIZES:
                continue
            best = (float("inf"), None, None, None, None)
            grouped_grad = gradients / (stop // BATCH)
            main_scales = (.005, .025, .1)
            config = [(step, ratio) for step in main_scales for ratio in ((0.,) if rotation is None else (.025, .25))]
            history = [{"head_step_size": 0.0, "relative_rotation_step": 0.0, "dev_nll": base_validation}]
            for step, ratio in config:
                head = anchor.add(grouped_grad, alpha=-step / (1 + step * L2))
                blend = None if rotation is None else rotation_grad * (-step * ratio / ((stop // BATCH) * (1 + step * ratio * L2)))
                dev = float(score(x["validation"], y["validation"], head, remainder["validation"], blend).mean(dtype=np.float64))
                history.append({"head_step_size": step, "relative_rotation_step": ratio, "dev_nll": dev})
                if dev < best[0]:
                    best = dev, head, blend, step, ratio
            best_dev, head, blend, step, ratio = best
            assert head is not None
            actual = score(x["eval"], y["eval"], head, remainder["eval"], blend)
            selected = best_dev < base_validation
            design = dict(mode=mode, size=stop, structural_max_rank=width, selected_step=int(selected),
                          best_nonzero_step=1, best_nonzero_head_step=step, best_nonzero_relative_rotation_step=ratio,
                          total_training_positions_in_exact_supervised_gradient=stop,
                          selected_applied_supervised_gradient_positions=stop if selected else 0,
                          validation_trace=history, head_residual_norm=float(torch.linalg.vector_norm(head - anchor)),
                          subspace_blend_norm=0.0 if blend is None else float(torch.linalg.vector_norm(blend)))
            details.append(design)
            raw.update({f"{stop}_{mode}_step0": base_eval, f"{stop}_{mode}_best_nonzero": actual,
                        f"{stop}_{mode}_selected": actual if selected else base_eval})
            print(f"{milestone}: {mode} full gradient on {stop}: best nonzero step size {step}, "
                  f"relative rotation {ratio}, DEV {best_dev:.6f} from {base_validation:.6f}, selected {selected}", flush=True)
    np.savez_compressed(out / f"all_label_rank_{milestone}_position_losses.npz", seq_ids=cached["panel"]["confirm_sequence_ids"],
                        offsets=cached["eval_offsets"], targets=y["eval"].numpy(), **raw)
    report = dict(tokens=milestone, checkpoint=cached["meta"], panel=cached["panel"], arms=details,
                  optimization="Exact minibatch mean of full-vocabulary supervised loss gradients at initial heads; each displayed nonzero update averages all n frozen FIT positions; one gradient/proximal step with DEV-only choice of scale and relative rank rotation. Widths share prior initialization, samples and selection metric; compare 0 step and best nonzero.",
                  dtype="BF16 matrix products, FP32 loss and master accumulation")
    summarize(out, report, raw, cached["eval_mask"], seed + 6, prefix="all_label_rank")


def summarize(out, result, raw, masks, seed, prefix="supervised_rank"):
    n = list(masks.values())[0].shape[0]
    draws = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=6000).astype(np.float64)
    rows = []
    for band in BANDS:
        mask = masks[band].astype(np.float64)
        counts = mask.sum(axis=1)
        den = draws @ counts
        assert np.all(den > 0)
        per_seq = {key: (value * mask).sum(axis=1) for key, value in raw.items()}
        for arm in result["arms"]:
            size, mode = arm["size"], arm["mode"]
            for criterion in ("step0", "best_nonzero", "selected"):
                arm_nll = per_seq[f"{size}_{mode}_{criterion}"]
                full = per_seq[f"{size}_full1024_{criterion}"]
                base = per_seq[f"{size}_{mode}_step0"]
                full_base = per_seq[f"{size}_full1024_step0"]
                for comparison, delta in (("rank_minus_matched_full", arm_nll - full),
                                          ("minus_native", arm_nll - per_seq["native_unmodified"]),
                                          ("minus_own_step0", arm_nll - base),
                                          ("rank_penalty_change_from_step0", (arm_nll - base) - (full - full_base))):
                    lo, hi = np.quantile((draws @ delta) / den, [.025, .975])
                    rows.append(dict(tokens=result["tokens"], fit_positions=size, mode=mode, criterion=criterion, band=band,
                                     contrast=comparison, weight=int(counts.sum()), eligible_sequences=int(np.count_nonzero(counts)),
                                     arm_loss=float(arm_nll.sum() / counts.sum()), delta=float(delta.sum() / counts.sum()),
                                     ci_low=float(lo), ci_high=float(hi)))
    result["bootstrap"] = "6000 paired full EVAL sequence draws; intervals conditional on frozen fit/validation panels"
    result["bands"] = rows
    point = result["tokens"]
    temporary = out / f"{prefix}_{point}.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(temporary.with_suffix(""))
    with (out / f"{prefix}_{point}.csv").open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def refresh(out, milestone, seed):
    cached = torch.load(out / f"frozen_a0_{milestone}.pt", map_location="cpu", mmap=True, weights_only=False)
    for prefix in ("supervised_rank", "all_label_rank"):
        path = out / f"{prefix}_{milestone}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        assert result["panel"] == cached["panel"]
        with np.load(out / f"{prefix}_{milestone}_position_losses.npz") as original:
            np.testing.assert_array_equal(original["offsets"], cached["eval_offsets"])
            np.testing.assert_array_equal(original["targets"], cached["targets"]["eval"].numpy())
            raw = {key: original[key] for key in original.files if key not in ("seq_ids", "offsets", "targets")}
        summarize(out, result, raw, cached["eval_mask"], seed + 6, prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--milestone", type=int, choices=(1_000_000_000, 3_000_000_000), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-sequences", type=int, default=96)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--all-label-gradient", action="store_true")
    parser.add_argument("--refresh-contrasts", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.capture:
        capture_all(args.out, args.milestone, SEED, args.eval_sequences)
    elif args.refresh_contrasts:
        refresh(args.out, args.milestone, SEED)
    elif args.all_label_gradient:
        fit_all_labels(args.out, args.milestone, SEED)
    else:
        run_fit(args.out, args.milestone, SEED)


if __name__ == "__main__":
    main()
