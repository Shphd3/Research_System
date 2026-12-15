"""Frozen A0 vocabulary-readout loss under an 896-dimensional projection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from conditional_capacity_e16 import DATA, EXP, SEQ, TREE, digest, rare_word_flags
from moe_baseline.model import DenseAlignedMoE


STATE = EXP / "20261031_dense_order_aligned_moe_baseline/runs/formal/milestones/token_000500000000"
ASSET = "checkpoint_moe_baseline_exact_500m_20261031"
SEQUENCES, PREDICTIONS = 64, 128
D_MODEL, REMOVED = 1024, 128
RANDOM_SEEDS = (17, 18, 19)


def panel():
    root = json.loads((TREE / "e16_tree_manifest.json").read_text())
    indices = np.arange(SEQUENCES)[:, None] * SEQ + np.arange(PREDICTIONS)
    x, y = {}, None
    for split in ("DEV", "EVAL"):
        path = DATA / f"{split}_tokens.npy"
        assert digest(path) == root[f"{split.lower()}_tokens_sha256"]
        flat = np.load(path, mmap_mode="r")
        x[split] = torch.from_numpy(flat[indices].astype(np.int64))
        if split == "EVAL":
            y = torch.from_numpy(flat[indices + 1].astype(np.int64))
    identity = dict(checkpoint_asset=ASSET, sequence_ids=list(range(SEQUENCES)), prediction_offsets=list(range(PREDICTIONS)),
                    forward_crops="first 128 input tokens, predict the next token at each offset",
                    DEV_token_sha256=root["dev_tokens_sha256"], EVAL_token_sha256=root["eval_tokens_sha256"],
                    targets_used_to_fit_directions=False, random_seeds=RANDOM_SEEDS,
                    fitted_signal="un-centered second moment of final RMSNorm output in DEV")
    return x, y, identity


@torch.inference_mode()
def capture(model, data):
    hidden = []
    for batch in data.split(8):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, stream = model.forward_features(batch)
        hidden.append(stream.float().flatten(0, 1))
    result = torch.cat(hidden)
    assert result.shape == (SEQUENCES * PREDICTIONS, D_MODEL)
    assert result.isfinite().all()
    return result


def project(hidden, complement):
    target = hidden.double()
    # Subtract the projection on the discarded subspace to retain its orthogonal complement.
    return (target - (target @ complement) @ complement.T).float()


@torch.inference_mode()
def ce(hidden, targets, head):
    losses = []
    for h, y in zip(hidden.split(64), targets.flatten().split(64)):
        logits = F.linear(h.to(torch.bfloat16), head).float()
        losses.append(F.cross_entropy(logits, y, reduction="none"))
    result = torch.cat(losses).double().numpy().reshape(targets.shape)
    assert np.isfinite(result).all()
    return result


def paired_bands(before, after, masks, sample):
    bands = {}
    for band_name, band in masks.items():
        count = band.sum(axis=1)
        old = (before * band).sum(axis=1)
        new = (after * band).sum(axis=1)
        delta = new - old
        draws = delta[sample].sum(1) / count[sample].sum(1)
        low, high = np.quantile(draws, [.025, .975])
        bands[band_name] = dict(before_nll=float(old.sum() / count.sum()), after_nll=float(new.sum() / count.sum()),
                                delta_nll=float(delta.sum() / count.sum()), ci_low=float(low), ci_high=float(high),
                                before_weight=int(count.sum()), after_weight=int(count.sum()),
                                eligible_sequences=int(np.count_nonzero(count)))
    return bands


def masks_for(targets):
    is_rare = rare_word_flags()[targets.numpy()]
    return {"overall": np.ones_like(is_rare, dtype=bool), "rare_word": is_rare}


def random_complement(seed):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(D_MODEL, REMOVED))
    return torch.from_numpy(np.linalg.qr(vectors)[0])


def summarize(train, heldout, targets, head):
    x = train.double()
    spectrum, axes = torch.linalg.eigh(x.T @ x)
    assert (spectrum >= -1e-6).all()
    complements = {"PCA_896": axes[:, :REMOVED].contiguous()}
    for seed in RANDOM_SEEDS:
        complements[f"random_896_seed_{seed}"] = random_complement(seed)
    for basis in complements.values():
        torch.testing.assert_close(basis.T @ basis, torch.eye(REMOVED, dtype=basis.dtype), rtol=0, atol=1e-10)
    original = ce(heldout, targets, head)
    identity = (heldout[:PREDICTIONS].double() @ torch.eye(D_MODEL, dtype=torch.float64)).float()
    assert np.array_equal(original[:1], ce(identity, targets[:1], head))
    bands = masks_for(targets)
    is_rare = bands["rare_word"]
    heldout_norm = heldout.double().square().sum(1).numpy()
    calibration_norm = train.double().square().sum().item()
    rng = np.random.default_rng(112981)
    sample = rng.integers(SEQUENCES, size=(6000, SEQUENCES))
    output = {}
    paired_positions = {"unmodified": original}
    for name, basis in complements.items():
        candidate = project(heldout, basis)
        retained = candidate.double().square().sum(1).numpy()
        errors = ce(candidate, targets, head)
        paired_positions[name] = errors
        candidate_energy = dict(dev_total=project(train, basis).double().square().sum().item() / calibration_norm,
                                eval_total=float(retained.sum() / heldout_norm.sum()),
                                eval_rare=float(retained[is_rare.ravel()].sum() / heldout_norm[is_rare.ravel()].sum()))
        output[name] = dict(energy_retained=candidate_energy, band_nll=paired_bands(original, errors, bands, sample))
    return output, paired_positions, spectrum.flip(0).tolist(), int(is_rare.sum())


def scale_controls(root, specification, heldout, targets, head):
    sources = ["a0_500m_projection_panel.json", "a0_500m_frozen_projection.json", "a0_500m_projection_position_losses.npz"]
    before = {name: digest(root / name) for name in sources}
    assert json.loads((root / sources[0]).read_text()) == json.loads(json.dumps(specification))
    prior_measurement = json.loads((root / sources[1]).read_text())
    ratio = (D_MODEL - REMOVED) / D_MODEL
    dev_alpha = prior_measurement["results"]["PCA_896"]["energy_retained"]["dev_total"]
    masks = masks_for(targets)
    rng = np.random.default_rng(112981)
    boot = rng.integers(SEQUENCES, size=(6000, SEQUENCES))
    results, positions = {}, {}
    with np.load(root / sources[2]) as original:
        assert np.array_equal(original["target_ids"], targets.numpy())
        reference = original["unmodified"]
        assert np.array_equal(reference[:1], ce(heldout[:PREDICTIONS], targets[:1], head))
        for name, alpha in (("full_rank_scalar_896_over_1024", ratio), ("full_rank_scalar_PCA_DEV_energy", dev_alpha)):
            losses = ce((heldout.double() * alpha).float(), targets, head)
            positions[name] = losses
            results[name] = dict(input_scale=alpha, rank=D_MODEL, compared_to_original=paired_bands(reference, losses, masks, boot))
        for seed in RANDOM_SEEDS:
            variant = f"random_896_seed_{seed}"
            name = f"{variant}_expected_scale_restored"
            compensated = project(heldout, random_complement(seed)) / ratio
            losses = ce(compensated, targets, head)
            positions[name] = losses
            results[name] = dict(input_scale=1 / ratio, rank=D_MODEL - REMOVED,
                                 compared_to_original=paired_bands(reference, losses, masks, boot),
                                 compared_to_same_unscaled_projection=paired_bands(original[variant], losses, masks, boot))
    assert all(digest(root / name) == sha for name, sha in before.items())
    receipt = dict(scope="post-hoc scale controls on exactly the frozen A0 projection evaluation; scalar values are analytic or DEV-only",
                   original_sources_sha256=before, rank_fraction=ratio, dev_PCA_retained_energy=dev_alpha,
                   rationale="the Haar projector has expectation rank_fraction times identity; division corrects expected linear logit scale, not expected squared norm",
                   results=results)
    np.savez_compressed(root / "a0_500m_scale_control_position_losses.npz", **positions)
    (root / "a0_500m_projection_scale_controls.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale-controls", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    checkpoint = STATE / "state.pt"
    manifest = json.loads((STATE / "manifest.json").read_text())
    record = next(row for row in manifest["files"] if row["path"] == "state.pt")
    assert manifest["complete"] and manifest["tokens_seen"] == 500_000_000 and digest(checkpoint) == record["sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    with torch.device("meta"):
        model = DenseAlignedMoE(state["extra_training_state"]["model_config"])
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.eval().requires_grad_(False)
    inputs, targets, specification = panel()
    specification.update(checkpoint=str(checkpoint), checkpoint_sha256=record["sha256"],
                         optimizer_step=int(manifest["optimizer_step"]), training_tokens=int(manifest["tokens_seen"]))
    if args.scale_controls:
        heldout = capture(model, inputs["EVAL"])
        scale_controls(args.out, specification, heldout, targets, model.output_weight.detach().bfloat16())
        return
    (args.out / "a0_500m_projection_panel.json").write_text(json.dumps(specification, indent=2) + "\n")
    print("Panel frozen and checkpoint identity verified", flush=True)
    train = capture(model, inputs["DEV"])
    print("DEV residuals ready", flush=True)
    heldout = capture(model, inputs["EVAL"])
    print("EVAL residuals ready", flush=True)
    output, position_losses, spectrum, rare = summarize(train, heldout, targets, model.output_weight.detach().bfloat16())
    measurements = dict(scope="instantaneous frozen A0 intervention at final RMSNorm output, no update and no upstream change",
                        dtype="CPU BF16 trunk and native tied head, FP32 CE, FP64 DEV second moment",
                        samples_per_split=SEQUENCES * PREDICTIONS, rare_EVAL_targets=rare,
                        paired_bootstrap="6,000 complete-sequence resamples, before/after use identical scoreable positions",
                        identity_validation="first full sequence exactly equal after identity multiplication",
                        random_projection="orthogonal complement of 128 Haar axes",
                        spectrum_descending=spectrum, results=output)
    np.savez_compressed(args.out / "a0_500m_projection_position_losses.npz",
                        target_ids=targets.numpy(), **position_losses)
    (args.out / "a0_500m_frozen_projection.json").write_text(json.dumps(measurements, indent=2) + "\n")
    print(json.dumps({name: output[name] for name in output}, indent=2))


if __name__ == "__main__":
    main()
