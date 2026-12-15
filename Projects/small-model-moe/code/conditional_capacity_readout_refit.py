"""Refit both frozen students' full vocabulary readouts on source-disjoint DEV/EVAL."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from conditional_capacity_e16 import DATA, TREE, rare_word_flags
from moe_baseline.model import DenseAlignedMoE
from narrow_moe import NarrowResidualMoE
from plot_narrow896_losses import A0_RUN, CANDIDATE_RUN, EVAL_WEIGHTS, WEIGHTS_SHA, load_position_losses, verify


PREFIX = 128
EOS = 151645
SEQUENCE = 2048
PANEL = {"fit": 96, "validation": 32, "eval": 96}
TEMPERATURE_INVERSES = np.array([.8, .9, .95, 1., 1.05, 1.1, 1.2])
BATCH = 256
LR = .035
ANCHOR_L2 = .5
NAMES = ("native", "temperature", "refit")


def indices(seed):
    rng = np.random.default_rng(seed)
    ranges = (np.arange(32, 680), np.arange(760, 1024), np.arange(1024))
    return {name: np.sort(rng.choice(r, n, replace=False)) for (name, n), r in zip(PANEL.items(), ranges)}


def panel(seed):
    lineage = json.loads((TREE / "e16_tree_manifest.json").read_text())
    available = {}
    for split in ("DEV", "EVAL"):
        token_path = DATA / f"{split}_tokens.npy"
        verify(token_path, lineage[f"{split.lower()}_tokens_sha256"])
        available[split] = np.load(token_path, mmap_mode="r")
    verify(EVAL_WEIGHTS, WEIGHTS_SHA)
    selected = indices(seed)
    tokens, targets, positions, documents = {}, {}, {}, {}
    for name, seq_ids in selected.items():
        source = available["EVAL" if name == "eval" else "DEV"]
        positions[name] = SEQUENCE * seq_ids[:, None] + np.arange(PREFIX)
        tokens[name] = torch.as_tensor(source[positions[name]].astype(np.int64))
        targets[name] = torch.as_tensor(source[positions[name] + 1].astype(np.int64))
        ends = np.flatnonzero(source == EOS)
        documents[name] = np.unique(np.searchsorted(ends, positions[name] + 1)).tolist()
    assert not set(documents["fit"]).intersection(documents["validation"])
    weights = np.load(EVAL_WEIGHTS, mmap_mode="r").reshape(-1, 10)[positions["eval"]].astype(np.int64)
    masks = {"overall": np.ones_like(positions["eval"]), "rare_word": rare_word_flags()[targets["eval"].numpy()],
             "sae_low": weights[..., :3].sum(axis=2)}
    masks.update({f"sae_{i}": weights[..., i] for i in range(10)})
    specification = {"sequences": {key: value.tolist() for key, value in selected.items()},
                     "documents": {key: len(value) for key, value in documents.items()},
                     "prefix": PREFIX, "DEV_sha": lineage["dev_tokens_sha256"],
                     "EVAL_sha": lineage["eval_tokens_sha256"], "EVAL_weights_sha": WEIGHTS_SHA, "seed": seed,
                     "DEV_fit_validation_document_overlap": 0, "DEV_EVAL_source_documents_do_not_overlap": True}
    return tokens, targets, masks, selected["eval"], specification


@torch.inference_mode()
def capture(model, tokens, offsets=None):
    hidden = []
    before = [block.moe.load_bias.clone() for block in model.blocks]
    batch_size = 8 if offsets is None else 2
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start:start + batch_size]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, stream = model.forward_features(batch)
        if offsets is not None:
            stream = stream[torch.arange(len(batch))[:, None], offsets[start:start + batch_size]]
        hidden.append(stream.flatten(0, 1).bfloat16())
    assert all(torch.equal(prior, block.moe.load_bias) for prior, block in zip(before, model.blocks))
    output = torch.cat(hidden).clone()
    assert output.isfinite().all()
    return output


def load_model(model_class, run, milestone):
    location = run / "milestones" / f"token_{milestone:012d}"
    manifest = json.loads((location / "manifest.json").read_text())
    assert manifest["complete"] and manifest["tokens_seen"] == milestone
    checkpoint = location / "state.pt"
    expected = next(row["sha256"] for row in manifest["files"] if row["path"] == "state.pt")
    verify(checkpoint, expected)
    try:
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    except RuntimeError as error:
        if "mmap" not in str(error).lower():
            raise
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["tokens_seen"] == milestone
    with torch.device("meta"):
        model = model_class(state["extra_training_state"]["model_config"])
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.eval().requires_grad_(False)
    metadata = {"path": str(checkpoint), "sha256": expected, "step": int(manifest["optimizer_step"])}
    return model, metadata


@torch.no_grad()
def loss(h, y, head, multiplier=1.):
    return np.concatenate([F.cross_entropy(F.linear(a, head).float().mul_(multiplier), b,
                                          reduction="none").numpy()
                           for a, b in zip(h.split(128), y.flatten().split(128))]).reshape(y.shape)


@torch.no_grad()
def select_temperature(h, y, head):
    # A fixed evenly spaced calibration subsample, with the same positions on both arms.
    sums = np.zeros(len(TEMPERATURE_INVERSES))
    labels = y.flatten()[::6]
    for a, b in zip(h[::6].split(128), labels.split(128)):
        logits = F.linear(a, head).float()
        for i, temperature in enumerate(TEMPERATURE_INVERSES):
            sums[i] += F.cross_entropy(logits * temperature, b, reduction="sum").item()
    values = sums / len(labels)
    return float(TEMPERATURE_INVERSES[values.argmin()]), values.tolist(), len(labels)


def fit(activation, targets, native, inverse_temp, seed, epochs):
    anchor = native.float() * inverse_temp
    parameter = anchor.clone()
    h, y = activation["fit"], targets["fit"].flatten()
    generator = torch.Generator().manual_seed(seed)
    steps_per_epoch = (len(y) + BATCH - 1) // BATCH
    milestones = {steps_per_epoch // 4, steps_per_epoch // 2, *range(steps_per_epoch, (epochs + 1) * steps_per_epoch, steps_per_epoch)}
    trace = [{"step": 0, "dev_nll": float(loss(activation["validation"], targets["validation"],
                                             parameter.bfloat16()).mean(dtype=np.float64))}]
    best, best_score, best_step = None, float("inf"), None
    for epoch in range(epochs):
        for batch_index, idx in enumerate(torch.randperm(len(y), generator=generator).split(BATCH), 1):
            step = epoch * steps_per_epoch + batch_index
            working = parameter.bfloat16().requires_grad_()
            objective = F.cross_entropy(F.linear(h[idx], working).float(), y[idx])
            gradient, = torch.autograd.grad(objective, working)
            with torch.no_grad():
                parameter.lerp_(anchor, 1 - 1 / (1 + LR * ANCHOR_L2))
                parameter.add_(gradient, alpha=-LR / (1 + LR * ANCHOR_L2))
            if step not in milestones:
                continue
            dev = float(loss(activation["validation"], targets["validation"], parameter.bfloat16()).mean(dtype=np.float64))
            trace.append({"step": step, "dev_nll": dev})
            print(f"  full head step {step} DEV validation NLL {dev:.6f}", flush=True)
            if dev < best_score:
                best, best_score, best_step = parameter.clone(), dev, step
    assert best is not None and best_step > 0
    residual = best - anchor
    # Remove the best global scale component to verify the fitted map changes direction.
    alpha = float(torch.dot(residual.flatten(), anchor.flatten()) / torch.dot(anchor.flatten(), anchor.flatten()))
    total = float(torch.linalg.vector_norm(residual))
    direction = float(torch.linalg.vector_norm(residual.add_(anchor, alpha=-alpha)))
    assert direction > 1e-3
    return best.bfloat16(), {"selected_step": best_step, "candidate_steps": trace, "parameters": best.numel(),
                            "anchor_L2": ANCHOR_L2, "learning_rate": LR, "epochs": epochs, "batch": BATCH,
                            "residual_frobenius": total, "residual_orthogonal_to_global_scale_frobenius": direction,
                            "scaled_anchor_frobenius": float(torch.linalg.vector_norm(anchor)),
                            "global_scale_coefficient_in_residual": alpha,
                            "fit_rule": "minibatch SGD, proximal L2 toward temperature-adjusted original head",
                            "selection_rule": "lowest whole DEV validation NLL among nonzero full-head steps; step zero reported separately"}


def evaluate(arm, run, model_class, milestone, tokens, targets, seed, epochs, confirmation):
    model, metadata = load_model(model_class, run, milestone)
    print(f"{milestone} {arm}: checkpoint verified", flush=True)
    activation = {}
    for split in tokens:
        activation[split] = capture(model, tokens[split]).clone()
        print(f"  {split}: {len(activation[split])} frozen positions", flush=True)
    if confirmation:
        activation["confirmation"] = capture(model, confirmation["input_ids"], confirmation["offsets"]).clone()
        print(f"  disjoint full-prefix confirmation: {len(activation['confirmation'])} frozen positions", flush=True)
    original_head = model.output_weight.detach().bfloat16().contiguous().clone()
    del model
    assert not any(value.is_inference() for value in activation.values())
    inverse_temp, scores, samples = select_temperature(activation["fit"], targets["fit"], original_head)
    print(f"  DEV selected inverse temperature {inverse_temp}", flush=True)
    fitted_head, optimization = fit(activation, targets, original_head, inverse_temp, seed, epochs)
    original = loss(activation["eval"], targets["eval"], original_head)
    scale = loss(activation["eval"], targets["eval"], original_head, inverse_temp)
    refit = loss(activation["eval"], targets["eval"], fitted_head)
    metadata.update(optimization, inverse_temperature=inverse_temp, temperature_grid=TEMPERATURE_INVERSES.tolist(),
                    temperature_fit_nll=scores, temperature_fit_positions=samples)
    metadata["selected_step_if_zero_allowed"] = min(optimization["candidate_steps"], key=lambda row: row["dev_nll"])["step"]
    additional = {}
    if confirmation:
        h, y = activation["confirmation"], confirmation["targets"]
        additional = dict(zip(NAMES, [loss(h, y, original_head), loss(h, y, original_head, inverse_temp), loss(h, y, fitted_head)]))
    return dict(zip(NAMES, [original, scale, refit])), metadata, additional


def confirmation_panel(previous_seq_ids, seed, n):
    path = DATA / "EVAL_tokens.npy"
    source = np.load(path, mmap_mode="r")
    document_end = np.flatnonzero(source == EOS)
    token_positions = np.arange(1024)[:, None] * SEQUENCE + np.arange(SEQUENCE)
    full_document_ids = np.searchsorted(document_end, token_positions + 1)
    prior_documents = np.unique(full_document_ids[previous_seq_ids, :PREFIX])
    excluded = np.isin(full_document_ids, prior_documents).any(axis=1)
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(np.flatnonzero(~excluded), n, replace=False))
    sampled_offsets = np.array([np.sort(rng.choice(SEQUENCE, PREFIX, replace=False)) for _ in ids])
    positions = ids[:, None] * SEQUENCE + sampled_offsets
    weights = np.load(EVAL_WEIGHTS, mmap_mode="r").reshape(-1, 10)[positions].astype(np.int64)
    targets = source[positions + 1].astype(np.int64)
    masks = {"overall": np.ones_like(positions), "rare_word": rare_word_flags()[targets],
             "sae_low": weights[..., :3].sum(axis=2)}
    masks.update({f"sae_{i}": weights[..., i] for i in range(10)})
    return {"seq_ids": ids, "input_ids": torch.as_tensor(source[token_positions[ids]].astype(np.int64)),
            "targets": torch.as_tensor(targets), "offsets": torch.as_tensor(sampled_offsets), "masks": masks,
            "documents": len(np.unique(full_document_ids[ids])), "seed": seed,
            "eligible_full_sequences": int(np.count_nonzero(~excluded))}


def summarize(losses, masks, seed, metadata=None):
    shape = losses["A0"]["native"].shape
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(shape[0], np.full(shape[0], 1. / shape[0]), size=6000)
    results = {}
    for name, mask in masks.items():
        den = mask.sum(axis=1).astype(np.float64)
        denominator = draws @ den
        if den.sum() == 0 or np.any(denominator == 0):
            raise ValueError(f"No held-out support in paired bootstrap for {name}")
        sums = {arm: {mode: (row * mask).sum(1, dtype=np.float64) for mode, row in modes.items()}
                for arm, modes in losses.items()}
        boot = {}

        def metric(key, by_sequence):
            bootstrap = (draws @ by_sequence) / denominator
            lo, hi = np.quantile(bootstrap, [.025, .975])
            boot[key] = bootstrap
            return {"nll": float(by_sequence.sum() / den.sum()), "ci_low": float(lo), "ci_high": float(hi)}

        item = {"weights": int(den.sum()), "sequences": int(np.count_nonzero(den))}
        for mode in NAMES:
            a0, narrow = sums["A0"][mode], sums["Narrow896"][mode]
            item[mode] = {"A0": metric(mode + "_A0", a0), "Narrow896": metric(mode + "_Narrow896", narrow),
                          "gap": metric(mode + "_gap", narrow - a0)}
        for arm in ("A0", "Narrow896"):
            item[arm + "_refit_minus_native"] = metric(arm + "_refit_minus_native", sums[arm]["refit"] - sums[arm]["native"])
        for mode in ("temperature", "refit"):
            recovered = (sums["Narrow896"]["native"] - sums["A0"]["native"]) - (sums["Narrow896"][mode] - sums["A0"][mode])
            item[mode + "_recovery"] = metric(mode + "_recovery", recovered)
        if metadata is not None:
            selected_modes = {arm: "refit" if metadata[arm]["selected_step_if_zero_allowed"] else "temperature"
                              for arm in metadata}
            selected_gap = sums["Narrow896"][selected_modes["Narrow896"]] - sums["A0"][selected_modes["A0"]]
            cumulative_gap = sums["Narrow896"]["native"] - sums["A0"]["native"]
            item["allow_zero_gap"] = metric("allow_zero_gap", selected_gap)
            item["allow_zero_recovery"] = metric("allow_zero_recovery", cumulative_gap - selected_gap)
        initial = item["native"]["gap"]
        if initial["ci_low"] > .001:
            fraction = boot["refit_recovery"] / boot["native_gap"]
            item["refit_recovery_fraction"] = {
                "value": item["refit_recovery"]["nll"] / initial["nll"],
                "ci_low": float(np.quantile(fraction, .025)), "ci_high": float(np.quantile(fraction, .975))}
        else:
            item["refit_recovery_fraction"] = None
        results[name] = item
    return results


def check_native_archive(milestone, seq_ids, losses, offsets=None):
    receipts = [json.loads(path.read_text()) for path in CANDIDATE_RUN.glob("eval_*.json")]
    receipt = next(row for row in receipts if row["tokens"] == milestone)
    source_a0 = receipt["paired_a0"]
    comparisons = {}
    for name, archive in (("A0", source_a0), ("Narrow896", receipt)):
        native_full = load_position_losses(Path(archive["position_file"]), archive["position_sha256"])
        native_subset = native_full[seq_ids, :PREFIX] if offsets is None else native_full[seq_ids[:, None], offsets]
        difference = losses[name]["native"] - native_subset
        comparisons[name] = {"archive_nll": float(native_subset.mean()), "cpu_nll": float(losses[name]["native"].mean()),
                             "mean_error": float(difference.mean()), "mean_abs_error": float(np.abs(difference).mean())}
    return comparisons


def audit_confirmation(out, seed, seq_ids, n, milestones):
    sampled = confirmation_panel(seq_ids, seed + 1729, n)
    source = np.load(DATA / "EVAL_tokens.npy", mmap_mode="r")
    ends = np.flatnonzero(source == EOS)
    indices = np.arange(1024)[:, None] * SEQUENCE + np.arange(SEQUENCE)

    def prefix_documents(selection):
        return np.unique(np.searchsorted(ends, np.r_[selection.ravel(), selection.ravel() + 1]))

    overlap = np.intersect1d(prefix_documents(indices[seq_ids, :PREFIX]),
                             prefix_documents(indices[sampled["seq_ids"]]))
    assert len(overlap) == 0
    positions = sampled["seq_ids"][:, None], sampled["offsets"].numpy()
    np.testing.assert_array_equal(source[indices[positions] + 1], sampled["targets"].numpy())
    draws = np.random.default_rng(seed + 1729).multinomial(n, np.ones(n) / n, size=6000)
    frozen = {"sequence_ids": sampled["seq_ids"].tolist(), "documents": sampled["documents"],
              "input_target_document_overlap_with_initial_panel": 0,
              "eligible_full_sequences": sampled["eligible_full_sequences"], "sampled_sequences": n,
              "sequence_inclusion_probability_given_no_overlap": n / sampled["eligible_full_sequences"],
              "sampled_offsets_per_sequence": PREFIX,
              "offset_inclusion_probability_given_sequence": PREFIX / SEQUENCE,
              "weights": "uniform sequence and position inclusion within the conditional frame; SAE NLL uses frozen event weights",
              "archive_check_by_milestone": {}}
    raw_contrasts = {"seq_ids": sampled["seq_ids"], "offsets": positions[1], "targets": sampled["targets"].numpy(),
                     "sae_band_activation_event_weights": np.stack([sampled["masks"][f"sae_{band}"] for band in range(10)], axis=-1)}
    receipts = [json.loads(p.read_text()) for p in CANDIDATE_RUN.glob("eval_*.json")]
    for token in milestones:
        path = out / f"readout_{token}_confirmation_positions.npz"
        with np.load(path) as result:
            np.testing.assert_array_equal(result["seq_ids"], sampled["seq_ids"])
            np.testing.assert_array_equal(result["offsets"], positions[1])
            np.testing.assert_array_equal(result["targets"], sampled["targets"].numpy())
            cpu = {name: result[name].astype(np.float64) for name in result.files
                   if name.startswith(("A0_", "Narrow896_"))}
        reference = next(row for row in receipts if row["tokens"] == token)
        actual = {}
        for arm, archive in (("A0", reference["paired_a0"]), ("Narrow896", reference)):
            actual[arm] = load_position_losses(Path(archive["position_file"]), archive["position_sha256"])[positions]
        cpu_gap = cpu["Narrow896_native"] - cpu["A0_native"]
        archive_gap = actual["Narrow896"] - actual["A0"]
        refit_gap = cpu["Narrow896_refit"] - cpu["A0_refit"]
        raw_contrasts[f"tokens_{token}_archive_position_gap"] = archive_gap
        raw_contrasts[f"tokens_{token}_cpu_native_position_gap"] = cpu_gap
        raw_contrasts[f"tokens_{token}_cpu_refit_position_gap"] = refit_gap
        raw_contrasts[f"tokens_{token}_cpu_position_recovery"] = cpu_gap - refit_gap
        bands = {}
        for name, mask in sampled["masks"].items():
            totals = mask.sum(axis=1, dtype=np.float64)

            def weighted(value):
                by_seq = (mask * value).sum(axis=1, dtype=np.float64)
                ci = np.quantile((draws @ by_seq) / (draws @ totals), [.025, .975])
                return {"nll": float(by_seq.sum() / totals.sum()), "ci_low": float(ci[0]), "ci_high": float(ci[1])}

            bands[name] = {"weights": int(totals.sum()), "archive_gap": weighted(archive_gap),
                           "cpu_native_gap": weighted(cpu_gap), "cpu_gap_minus_archive_gap": weighted(cpu_gap - archive_gap),
                           "A0_cpu_minus_archive": weighted(cpu["A0_native"] - actual["A0"]),
                           "Narrow896_cpu_minus_archive": weighted(cpu["Narrow896_native"] - actual["Narrow896"])}
        frozen["archive_check_by_milestone"][str(token)] = bands
    (out / "confirmation_panel_provenance.json").write_text(json.dumps(frozen, indent=2) + "\n")
    np.savez_compressed(out / "confirmation_pointwise_contrasts.npz", **raw_contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--milestones", nargs="+", type=int, default=[3_000_000_000, 1_000_000_000])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=112940)
    parser.add_argument("--confirm-milestone", type=int)
    parser.add_argument("--confirm-sequences", type=int, default=96)
    parser.add_argument("--audit-confirmation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    assert args.epochs >= 1
    args.out.mkdir(parents=True, exist_ok=True)
    tokens, targets, masks, seq_ids, specification = panel(args.seed)
    if args.audit_confirmation:
        audit_confirmation(args.out, args.seed, seq_ids, args.confirm_sequences, args.milestones)
        return
    for milestone in args.milestones:
        confirmation = confirmation_panel(seq_ids, args.seed + 1729, args.confirm_sequences) if milestone == args.confirm_milestone else None
        receipts, losses, confirmation_losses = {}, {}, {}
        for name, run, model_class in (("A0", A0_RUN, DenseAlignedMoE),
                                       ("Narrow896", CANDIDATE_RUN, NarrowResidualMoE)):
            losses[name], receipts[name], confirmation_losses[name] = evaluate(
                name, run, model_class, milestone, tokens, targets, args.seed, args.epochs, confirmation)
        comparisons = check_native_archive(milestone, seq_ids, losses)
        summary = summarize(losses, masks, args.seed, receipts)
        output = {"tokens": milestone, "panel": specification, "arms": receipts, "native_archive_cpu_check": comparisons,
                  "bootstrap": "6,000 paired whole-EVAL-sequence resamples; pointwise 95% intervals",
                  "note": "128-token initial prefixes of 96 EVAL sequences. BF16 CPU forward and full-vocabulary linear heads, FP32 softmax and parameter master copy.",
                  "bands": summary}
        raw = {f"{arm}_{mode}": values for arm, modes in losses.items() for mode, values in modes.items()}
        np.savez_compressed(args.out / f"readout_{milestone}_positions.npz", seq_ids=seq_ids, targets=targets["eval"].numpy(), **raw)
        if confirmation:
            offsets = confirmation["offsets"].numpy()
            seqs = confirmation["seq_ids"]
            output["confirmation"] = {"seq_ids": seqs.tolist(), "seed": confirmation["seed"],
                "documents_in_full_prefixes": confirmation["documents"],
                "eligible_full_sequences": confirmation["eligible_full_sequences"],
                "sequence_inclusion_probability_given_no_overlap": len(seqs) / confirmation["eligible_full_sequences"],
                "offset_inclusion_probability_given_sequence": PREFIX / SEQUENCE,
                "selection": "exclude every source document shared with the initial EVAL panel; independently choose 128 offsets per sampled sequence uniformly across 2048 causal inputs",
                "native_archive_cpu_check": check_native_archive(milestone, seqs, confirmation_losses, offsets),
                "bands": summarize(confirmation_losses, confirmation["masks"], args.seed + 1729, receipts)}
            raw = {f"{arm}_{mode}": values for arm, modes in confirmation_losses.items() for mode, values in modes.items()}
            raw["position_gap_recovery"] = ((raw["Narrow896_native"] - raw["A0_native"]) -
                                             (raw["Narrow896_refit"] - raw["A0_refit"]))
            band_weights = np.stack([confirmation["masks"][f"sae_{band}"] for band in range(10)], axis=-1)
            np.savez_compressed(args.out / f"readout_{milestone}_confirmation_positions.npz", seq_ids=seqs,
                                offsets=offsets, targets=confirmation["targets"].numpy(), weights=band_weights, **raw)
        temporary = args.out / f"readout_{milestone}.json.tmp"
        temporary.write_text(json.dumps(output, indent=2) + "\n")
        temporary.replace(temporary.with_suffix(""))
        print(json.dumps({key: summary[key] for key in ("overall", "rare_word", "sae_low")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
