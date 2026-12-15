"""Sequence-paired uncertainty for frozen-teacher NLL and expert diagnostics."""
import argparse
from pathlib import Path
import json

import numpy as np

from composition import CONFIGS, E
from evaluate import BINS, BINS_SHA
from inputs import rare_word_flags
from metrics import adjusted_rand, aggregate, bootstrap, contingency, record, write_rows
from replay import PREVIOUS, SEED, SEQ, digest

ARMS = ("native", "global", "dense_full", "fixed", "random", "oracle", "balanced_oracle", "dev_price_oracle", "sae")
TRACKS = {"equal_active_rank": ((1, 128), (2, 64), (4, 32)), "fixed_expert_rank": ((1, 64), (2, 64), (3, 64), (4, 64))}


def sample_denominators(out, v):
    if digest(BINS) != BINS_SHA:
        raise ValueError("Frozen SAE band weights disagree")
    path = PREVIOUS / "EVAL_function.npz"
    with np.load(path) as ref:
        original = np.isin(v["positions"], ref["positions"])
    band = np.load(BINS, mmap_mode="r").reshape(-1, 10)[v["positions"]]
    weight = v["sample_weight"]
    return dict(overall=weight,
                content=weight * v["content"],
                rare_target=weight * v["rare"],
                rare_historical=weight * rare_word_flags()[v["targets"]],
                sae_low=weight * band[:, :3].sum(1),
                sae_mid=weight * band[:, 3:7].sum(1),
                sae_high=weight * band[:, 7:].sum(1),
                legacy_content=v["content"] & original,
                legacy_rare_target=v["rare"] & original)


def ratios(est, base):
    return np.divide(est, base, out=np.full_like(est, np.nan, dtype=float), where=base > 0)


def arms_summary(out, v, weights, runs):
    rows = []
    inv, draws = bootstrap(v["positions"] // SEQ)
    native = np.load(out / "native.npz")["nll"]
    for cohort, band in weights.items():
        total = aggregate(band, inv, draws)
        n, units = int(np.count_nonzero(band)), draws.shape[1]
        mean = {}
        for (k, rank, mode), run in runs.items():
            name = f"k{k}_r{rank}_{mode}"
            def emit(model, metric, score, ref=""):
                record(rows, score, panel="Frozen EVAL", cohort=cohort, model=f"{name}/{model}", metric=metric,
                       reference=ref, n=n, units=units)

            values = dict(native=aggregate(native * band, inv, draws) / total)
            for arm in ARMS[1:]:
                values[arm] = aggregate(run[arm] * band, inv, draws) / total
                mse = aggregate(run[arm + "_mse"] * band, inv, draws) / total
                emit(arm, "MLP_MSE", mse)
            for arm, val in values.items():
                mean[(k, rank, mode, arm)] = val
                emit(arm, "NLL", val)
                if arm != "native":
                    emit(arm, "NLL_delta", val - values["native"], "native")
                if arm in ("random", "oracle", "balanced_oracle", "dev_price_oracle", "sae"):
                    for reference in ("fixed", "global", "random"):
                        if reference != arm:
                            emit(arm, "NLL_delta", val - values[reference], reference)
            for upper in ("oracle", "balanced_oracle"):
                for reference in ("fixed", "random", "global"):
                    benefit = values[reference] - values[upper]
                    emit(upper, "oracle_NLL_gain", benefit, reference)
                    if np.all(benefit > 0):
                        emit("sae", "retained_oracle_gain", ratios(values[reference] - values["sae"], benefit),
                             f"{upper}/{reference}")
            hit_bal = (run["sae_ids"][:, :, None] == run["balanced_ids"][:, None, :]).sum((1, 2))
            hit_oracle = (run["sae_ids"][:, :, None] == run["oracle_ids"][:, None, :]).sum((1, 2))
            for target, common in (("balanced_oracle", hit_bal), ("oracle", hit_oracle)):
                emit("sae", "Topk_membership_recall", aggregate(common * band, inv, draws) / (k * total), target)
                emit("sae", "Topk_exact_set", aggregate((common == k) * band, inv, draws) / total, target)
            mse_alpha = np.square(run["sae_alpha"] - run["balanced_alpha"]).sum(1)
            a_energy = np.square(run["balanced_alpha"]).sum(1)
            emit("sae", "relative_coefficient_MSE",
                 ratios(aggregate(mse_alpha * band, inv, draws), aggregate(a_energy * band, inv, draws)),
                 "balanced_oracle")
        for (k, rank) in CONFIGS:
            for arm in ("oracle", "balanced_oracle", "sae"):
                values = mean[k, rank, "relative", arm] - mean[k, rank, "raw", arm]
                record(rows, values, panel="Frozen EVAL", cohort=cohort, model=f"k{k}_r{rank}_relative/{arm}",
                       metric="objective_NLL_delta", reference="raw", n=n, units=units)
        for track, choices in TRACKS.items():
            for i, (k, rank) in enumerate(choices):
                for j in range(i):
                    k0, r0 = choices[j]
                    for mode in ("raw", "relative"):
                        for arm in ("oracle", "balanced_oracle", "dev_price_oracle", "fixed", "random", "sae", "global"):
                            delta = mean[k, rank, mode, arm] - mean[k0, r0, mode, arm]
                            record(rows, delta, panel=track, cohort=cohort, model=f"k{k}_r{rank}_{mode}/{arm}",
                                   metric="k_NLL_delta", reference=f"k{k0}_r{r0}_{mode}", n=n, units=units)
                            if track == "equal_active_rank" and j == 0 and cohort == "rare_target":
                                lo, hi = np.quantile(delta[1:], [.0125, .9875])
                                rows[-1].update(ci_low=float(lo), ci_high=float(hi), metric="k_NLL_delta_97.5")
                                record(rows, delta, panel=track, cohort=cohort, model=f"k{k}_r{rank}_{mode}/{arm}",
                                       metric="k_NLL_delta", reference=f"k{k0}_r{r0}_{mode}", n=n, units=units)
    return rows


def analyze_load(rows, model, arm, ids, v, norm, norm_cut, mask, cohort):
    pos = v["positions"][mask]
    inverse, draws = bootstrap(pos // SEQ)
    load = []
    energy = norm[mask] ** 2
    weight = v["sample_weight"][mask]
    n = len(pos)
    for expert in range(E):
        member = (ids[mask] == expert).any(1)
        count = aggregate(member * weight, inverse, draws)
        load.append(count)
        metrics = dict(load_per_uniform=ratios(count, aggregate(weight, inverse, draws) * ids.shape[1] / E),
                       mean_output_norm=ratios(aggregate(member * norm[mask] * weight, inverse, draws), count),
                       rare_target_fraction=ratios(aggregate(member * v["rare"][mask] * weight, inverse, draws), count),
                       format_input_fraction=ratios(aggregate(member * v["format_input"][mask] * weight, inverse, draws), count),
                       format_target_fraction=ratios(aggregate(member * v["format_target"][mask] * weight, inverse, draws), count),
                       high_norm_fraction=ratios(aggregate(member * (norm[mask] >= norm_cut) * weight, inverse, draws), count),
                       format_input_energy_share=ratios(aggregate(member * v["format_input"][mask] * energy * weight,
                                                                  inverse, draws),
                                                        aggregate(member * energy * weight, inverse, draws)))
        for metric, value in metrics.items():
            record(rows, value, panel="Expert diagnostics", cohort=cohort, model=f"{model}/{arm}/e{expert}",
                   metric=metric, n=int(member.sum()), units=draws.shape[1])
    all_load = np.stack(load, axis=1)
    fraction = all_load / all_load.sum(1, keepdims=True)
    uniform = fraction * E
    entropy = -np.sum(fraction * np.log(np.maximum(fraction, 1e-20)), axis=1)
    for metric, value in dict(effective_experts=np.exp(entropy), min_load_per_uniform=uniform.min(1),
                              max_load_per_uniform=uniform.max(1)).items():
        record(rows, value, panel="Expert diagnostics", cohort=cohort, model=f"{model}/{arm}",
               metric=metric, n=n, units=draws.shape[1])


def diagnostics(out, d, v, runs):
    rows = []
    norm = np.linalg.norm(v["teacher"], axis=1)
    norm_cut = float(np.quantile(np.linalg.norm(d["teacher"], axis=1), .95))
    masks = dict(overall=np.ones(len(norm), dtype=bool))
    # The old content panel occupies exactly the original eligible stratum; explicit IDs avoid proxying with weights.
    with np.load(PREVIOUS / "EVAL_function.npz") as a:
        masks["legacy_content"] = v["content"] & np.isin(v["positions"], a["positions"])
    for (k, rank, mode), run in runs.items():
        name = f"k{k}_r{rank}_{mode}"
        for arm, field in (("oracle", "oracle_ids"), ("balanced_oracle", "balanced_ids"),
                           ("dev_price_oracle", "frozen_price_ids"), ("sae", "sae_ids"), ("random", "random_ids")):
            for cohort, mask in masks.items():
                analyze_load(rows, name, arm, run[field], v, norm, norm_cut, mask, cohort)
        inv, w = bootstrap(v["positions"] // SEQ)
        total = aggregate(v["sample_weight"], inv, w)
        common = run["refit_overlap"]
        ari = adjusted_rand(contingency(run["refit_dom_a"], run["refit_dom_b"], inv, w, E, E))
        stability = dict(topk_refit_Jaccard=aggregate(common / (2 * k - common) * v["sample_weight"], inv, w) / total,
                         dominant_refit_ARI=ari)
        for metric, value in stability.items():
            record(rows, value, panel="Refit stability", cohort="overall", model=name, metric=metric,
                   n=len(common), units=w.shape[1])
        idx = run["rank_indices"]
        ri, rw = bootstrap(v["positions"][idx] // SEQ)
        for metric in ("participation_rank", "residual_participation_rank", "stable_rank", "rank_above_1pct"):
            value = aggregate(run[metric], ri, rw) / rw.sum(1)
            record(rows, value, panel="Effective rank", cohort="sequence_sample", model=name, metric=metric,
                   n=len(idx), units=rw.shape[1])
    with np.load(out / "unbalanced_load.npz") as source:
        for arm in ("previous", "fresh"):
            for cohort, mask in masks.items():
                analyze_load(rows, "unbalanced_k1_r64", arm, source[arm], v, norm, norm_cut, mask, cohort)
    return rows, norm_cut


def run(out):
    with np.load(out / "EVAL_panel.npz") as source:
        v = dict(source)
    with np.load(out / "DEV_panel.npz") as source:
        d = {"teacher": source["teacher"]}
    runs = {}
    for k, rank in CONFIGS:
        for mode in ("raw", "relative"):
            with np.load(out / f"k{k}_r{rank}_{mode}_eval.npz") as result:
                runs[k, rank, mode] = dict(result)
    rows = arms_summary(out, v, sample_denominators(out, v), runs)
    diagnostics_rows, norm_cut = diagnostics(out, d, v, runs)
    write_rows(out / "summary.csv", rows + diagnostics_rows)
    write_rows(out / "expert_diagnostics.csv", diagnostics_rows)
    (out / "statistics.json").write_text(json.dumps(dict(bootstrap=1000, E=E, norm_cut=norm_cut,
        sample=len(v["positions"]), positions_represented=float(v["sample_weight"].sum()),
        sequences=len(np.unique(v["positions"] // SEQ)), seed=SEED, paired=True), indent=2))
    print(f"Wrote {len(rows)} performance rows and {len(diagnostics_rows)} diagnostics", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
