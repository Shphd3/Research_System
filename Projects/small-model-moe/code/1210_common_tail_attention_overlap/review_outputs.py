#!/usr/bin/env python3
"""Review completed layer receipts and resample the saved v1 gradient Gram."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import json

import numpy as np


def first_order_eval(path, report, step):
    with np.load(path) as data:
        gram, strata, roles = data["gram"], data["stratum"], data["split"]
    n_common, rank = report["common_gradient_rows"], report["primary_rank"]
    eigenvalue, basis = np.linalg.eigh(gram[:n_common, :n_common])
    basis = basis[:, -rank:] / np.sqrt(eigenvalue[-rank:])
    expected = {"raw": 0., "projected": 0., "norm_matched_raw": 0.}
    for name, weight in zip(report["strata"], report["weights"], strict=True):
        fit = np.flatnonzero((strata == name) & (roles == "tail_fit"))
        heldout = np.flatnonzero((strata == name) & (roles == "tail_eval"))
        both = gram[np.ix_(fit, heldout)].mean()
        fit_pc = gram[fit, :n_common].mean(axis=0) @ basis
        heldout_pc = gram[heldout, :n_common].mean(axis=0) @ basis
        update = step["stratum"][name]
        eta = update["eta"]
        ratio = update["projected_displacement_norm"] / update["raw_displacement_norm"]
        expected["raw"] -= weight * eta * both
        expected["projected"] -= weight * eta * (both - fit_pc @ heldout_pc)
        expected["norm_matched_raw"] -= weight * eta * ratio * both
    return expected


def bootstrap_kappa(path, report, role, seed, replicates):
    with np.load(path) as data:
        gram = data["gram"]
        strata = data["stratum"]
        phases = data["split"]
        document_pair = data["group"]
    n_common, rank = report["common_gradient_rows"], report["primary_rank"]
    eigenvalue, basis = np.linalg.eigh(gram[:n_common, :n_common])
    basis = basis[:, -rank:] / np.sqrt(eigenvalue[-rank:])
    rng = np.random.default_rng(seed)
    numerator = np.zeros(replicates)
    denominator = np.zeros(replicates)
    for stratum, weight in zip(report["strata"], report["weights"], strict=True):
        idx = np.flatnonzero((strata == stratum) & (phases == "tail_" + role))
        groups, group_index = np.unique(document_pair[idx], return_inverse=True)
        membership = (np.arange(len(groups))[:, None] == group_index[None, :]).astype(np.float64)
        group_counts = rng.multinomial(len(groups), np.repeat(1 / len(groups), len(groups)), size=replicates)
        weights = group_counts @ membership
        weights /= weights.sum(axis=1, keepdims=True)
        numerator += weight * ((weights @ gram[idx, :n_common] @ basis) ** 2).sum(axis=1)
        denominator += weight * ((weights @ gram[np.ix_(idx, idx)]) * weights).sum(axis=1)
    return np.quantile(numerator / denominator, [0.025, 0.975]).tolist()


def evidence_rows(run, config):
    output = []
    for name, spec in config["checkpoints"].items():
        root = run / "models" / name
        if not (root / "receipt.json").exists():
            continue
        receipt = json.loads((root / "receipt.json").read_text())
        if receipt["status"] != "COMPLETED" or receipt["layers"] != spec["layers"]:
            raise ValueError(f"Receipt did not complete the declared layers: {root}")
        for idx in spec["layers"]:
            layer = root / f"L{idx}"
            attention = json.loads((layer / "a.json").read_text())
            kappa = json.loads((layer / "kappa.json").read_text())
            step = json.loads((layer / "one_step.json").read_text())
            qualification = json.loads((layer / "qualification.json").read_text())
            rank = str(attention["primary_rank"])
            with np.load(layer / "a_per_query.npz") as data:
                a = data["a_r" + rank]
                values = data["remove_common_delta_nll"]
                positive_queries = a.mean(axis=1) > 0
                tail_rows = len(a)
                fraction = float((a > 0).mean())
                assert np.isclose(fraction, attention["a_distribution"][rank]["fraction_positive"])
                assert np.isclose(values.mean(), attention["paired_interventions"]["remove_common_delta_nll"]["mean"])
                percentile = float((a <= 1.5).mean())
                positive_queries_info = {
                    "rows": int(positive_queries.sum()),
                    "all_rows": tail_rows,
                    "delta_nll": float(values[positive_queries].mean()) if positive_queries.any() else None,
                }
            steps = step["relative_steps"]["0.0001"]["comparisons"]
            with np.load(layer / "step_per_query.npz") as data:
                group_losses = np.stack([
                    data[f"1e-04_{i}_raw_common"] for i in range(len(kappa["strata"]))
                ])
                per_query_common_change = kappa["weights"] @ group_losses
                common_query_worse_fraction = float((per_query_common_change > 0).mean())
            output.append({
                "model": name, "layer": idx, "asset": spec["asset"], "queries": tail_rows,
                "pairs": attention["paired_interventions"]["remove_common_delta_nll"]["pairs"],
                "query_heads": attention["query_heads"], "rank": int(rank),
                "a": attention["a_distribution"][rank],
                "a_1p5_empirical_percentile": percentile,
                "a_effects": attention["paired_interventions"],
                "query_mean_a_positive_exploratory": positive_queries_info,
                "kappa_fit": kappa["tail"]["fit"]["ranks"][rank]["kappa"],
                "kappa_eval": kappa["tail"]["eval"]["ranks"][rank]["kappa"],
                "kappa_eval_ci95_fixed_common_basis": bootstrap_kappa(
                    layer / "gradient_gram.npz", kappa, "eval", config["seed"], config["analysis"]["bootstrap_replicates"]
                ),
                "random_kappa_eval": kappa["tail"]["eval"]["random"][rank],
                "kappa_eval_all_ranks": {k: v["kappa"] for k, v in kappa["tail"]["eval"]["ranks"].items()},
                "step_primary": steps, "step_small": step["relative_steps"]["5e-05"]["comparisons"],
                "primary_raw_common_query_worse_fraction_exploratory": common_query_worse_fraction,
                "step_primary_tail_nll_first_order": first_order_eval(
                    layer / "gradient_gram.npz", kappa, step["relative_steps"]["0.0001"]
                ),
                "step_baseline": {
                    "common": step["common_baseline_nll"], "tail": step["tail_baseline_nll"],
                },
                "qualification": qualification,
                "actual_dtype": receipt["dtype"], "run_wall_seconds": receipt["wall_seconds"],
                "peak_allocated_bytes": receipt["peak_allocated_bytes"], "receipt": str(root / "receipt.json"),
                "outputs": str(layer),
            })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rows = evidence_rows(args.run, config)
    if not rows:
        raise ValueError("No completed measurements")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with (args.out / "headline.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "layer", "a_median", "a_gt_zero", "delta_evidence_mass",
                         "delta_tail_nll_remove_common", "kappa_eval", "raw_common_delta_nll",
                         "raw_tail_delta_nll", "projected_common_delta_nll", "projected_tail_delta_nll"])
        for row in rows:
            effect = row["a_effects"]
            step = row["step_primary"]
            writer.writerow([
                row["model"], row["layer"], row["a"]["quantile_10_25_50_75_90"][2], row["a"]["fraction_positive"],
                effect["remove_common_delta_mass"]["mean"], effect["remove_common_delta_nll"]["mean"],
                row["kappa_eval"], step["raw"]["common_delta_nll"]["mean"], step["raw"]["tail_delta_nll"]["mean"],
                step["projected"]["common_delta_nll"]["mean"], step["projected"]["tail_delta_nll"]["mean"],
            ])
    print((args.out / "headline.csv").read_text(), end="")


if __name__ == "__main__":
    main()
