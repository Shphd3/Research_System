"""Compare online router loads around the Common switch and a frozen paired panel."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from plot_training_status import LAYERS, load_array, rows


def shares(counts):
    return counts / counts.sum(axis=-1, keepdims=True)


def dispersion(counts):
    proportions = shares(counts)
    maxima = proportions.max(axis=-1)
    effective = np.exp(-(proportions * np.log(proportions.clip(1e-300))).sum(axis=-1))
    return maxima, effective


def compare(counts, thresholds=(0.75, 0.95)):
    top, effective = dispersion(counts)
    result = dict(
        busiest_share=top.mean(axis=(-2, -1)).tolist(),
        effective_experts=effective.mean(axis=(-2, -1)).tolist(),
        heads_less_concentrated=int((top[1] < top[0]).sum()),
        heads_by_threshold={str(q): (top > q).sum(axis=(-2, -1)).tolist() for q in thresholds},
    )
    for layer, idx in zip(LAYERS, range(len(LAYERS))):
        winners = top[:, idx].argmax(axis=-1)
        peak_expert = counts[:, idx].argmax(axis=-1)
        result[str(layer)] = dict(
            busiest_share=top[:, idx].mean(axis=-1).tolist(),
            effective_experts=effective[:, idx].mean(axis=-1).tolist(),
            max_head=winners.tolist(),
            max_expert=peak_expert[np.arange(2), winners].tolist(),
            max_share=top[np.arange(2), idx, winners].tolist(),
        )
    return result


def paired_panel(file):
    with np.load(file) as saved:
        counts = saved["loads"]
        sequences = int(saved["sequences"].size)
        route_changes = int(saved["changed"].sum())
    result = compare(counts.sum(axis=0))
    resamples = 2_000
    rng = np.random.default_rng(20261206)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=resamples)
    pooled = (weights @ counts.reshape(len(counts), -1)).reshape(resamples, *counts.shape[1:])
    top, effective = dispersion(pooled)
    delta = top[:, 1] - top[:, 0]
    gain = effective[:, 1] - effective[:, 0]
    result.update(sequences=sequences, bootstrap_resamples=resamples,
                  same_inputs=True, fixed_gates=True, switch_fraction=route_changes / int(counts[:, 0].sum()),
                  busiest_delta_ci95=np.quantile(delta.mean(axis=(-2, -1)), [0.025, 0.975]).tolist(),
                  effective_delta_ci95=np.quantile(gain.mean(axis=(-2, -1)), [0.025, 0.975]).tolist())
    for layer, idx in zip(LAYERS, range(len(LAYERS))):
        result[str(layer)]["busiest_delta_ci95"] = np.quantile(delta[:, idx].mean(axis=-1), [0.025, 0.975]).tolist()
    return result


def online_window(original, candidate):
    result = compare(np.stack([load_array(seq).sum(axis=0) for seq in (original, candidate)]))
    result["windows"] = [{"first_step": seq[0]["optimizer_step"], "last_step": seq[-1]["optimizer_step"],
                          "valid_tokens": sum(row["effective_tokens_per_update"] for row in seq)}
                         for seq in (original, candidate)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=32)
    args = parser.parse_args()
    if args.window <= 0:
        raise ValueError("Training window must be positive")
    old_path = args.root / "formal/detail/history.jsonl"
    new_path = args.root / "formal_common/detail/history.jsonl"
    frozen_path = args.root / "audit_router_common/post_rankone_5000_confirm/paired.npz"
    old, new = rows(old_path), rows(new_path)
    n = min(len(old), len(new), args.window)
    if not n or old[-1]["optimizer_step"] + 1 != new[0]["optimizer_step"]:
        raise ValueError("Expected contiguous original and Common-scored runs")
    metrics = dict(
        checked_utc=datetime.now(timezone.utc).isoformat(),
        original_history=str(old_path), common_history=str(new_path), frozen_5000_panel=str(frozen_path),
        last_step=new[-1]["optimizer_step"], last_tokens=new[-1]["tokens_seen"], common_updates=len(new),
        model_scores=["original", "Common frequency discount"],
        first_window=online_window(old[-n:], new[:n]), latest_window=online_window(old[-n:], new[-n:]),
        fixed_checkpoint_5000=paired_panel(frozen_path),
    )
    with args.out.open("x") as result:
        json.dump(metrics, result, indent=2, allow_nan=False)
        result.write("\n")


if __name__ == "__main__":
    main()
