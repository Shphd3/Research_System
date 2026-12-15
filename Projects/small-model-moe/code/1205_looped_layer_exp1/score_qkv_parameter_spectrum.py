"""Aggregate frozen parameter-spectrum probes by teacher feature frequency."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
from scipy.sparse import csr_matrix

from experiment1 import TokenSequences
from plot_kv_loop_review import header, table
from plot_run import write_figure
from probe_qkv_parameter_spectrum import CONTEXT, MATRICES, SPECTRAL_BANDS, EDGES, FORKS, make_panel
from score_feature_frequency_bands import confidence

GROUPS = ("high", "middle", "low")
VOCAB = 50257
FAMILY_SIZE = 9 * sum(2 * r + 1 for r, *_ in FORKS)
CUTOFF = NormalDist().inv_cdf(1 - .05 / (2 * FAMILY_SIZE))


def panel_weights(run, indices, positions):
    replay = run / "artifacts/pairwise_review_20261207"
    with np.load(run / "teacher_sae/heldout_labels.npz", allow_pickle=False) as teacher:
        old_eligible = (teacher["calibration_counts"] >= 32) & (teacher["calibration_sequences_per_feature"] >= 8)
    with np.load(replay / "teacher_frequency_annotations.npz", allow_pickle=False) as archive:
        features = archive["features"][indices[:, None], positions]
        low, high = archive["low_ids"], archive["high_ids"]
        calibration = archive["calibration_counts"]
    ids = np.flatnonzero(old_eligible)
    f_lookup = np.full(30001, -1, dtype=np.int32)
    f_lookup[ids] = np.arange(len(ids))
    mapped = f_lookup[features.reshape(-1, features.shape[-1])]
    row, slot = np.nonzero(mapped >= 0)
    membership = csr_matrix((np.ones(len(row)), (row, mapped[row, slot])),
                            shape=(mapped.shape[0], len(ids)))
    sequence_counts = np.stack([np.asarray(membership[i:i + positions.shape[1]].sum(axis=0))[0]
                                for i in range(0, membership.shape[0], positions.shape[1])])
    feature_counts = sequence_counts.sum(axis=0)
    support = (feature_counts >= 8) & ((sequence_counts > 0).sum(axis=0) >= 4)
    feature_group = np.full(30000, 1, dtype=np.int8)
    feature_group[high] = 0
    feature_group[low] = 2
    weights = np.zeros((len(ids), len(GROUPS)))
    metadata = []
    for index, name in enumerate(GROUPS):
        group = feature_group[ids] == index
        valid = group & support
        sizes = int(valid.sum())
        weights[valid, index] = 1.0 / (sizes * feature_counts[valid])
        metadata.append(dict(group=name, calibration_eligible_features=int(group.sum()), panel_features=sizes,
                             active_events=int(feature_counts[valid].sum()),
                             calibration_count_min=int(calibration[ids[group]].min()),
                             calibration_count_max=int(calibration[ids[group]].max())))
    token_weights = np.asarray(membership @ weights)
    np.testing.assert_allclose(token_weights.sum(axis=0), 1., atol=1e-10)
    for index, row in enumerate(metadata):
        row["distinct_panel_positions"] = int(np.count_nonzero(token_weights[:, index]))
    return membership, sequence_counts, feature_counts, weights, token_weights, metadata


class Evaluation:
    def __init__(self, run, indices, positions):
        (self.membership, self.sequence_counts, self.feature_counts, self.weights,
         token_weights, self.metadata) = panel_weights(run, indices, positions)
        corpus = TokenSequences(str(run / "input/bins"), "heldout", CONTEXT)
        tokens = corpus.get(indices.tolist()).numpy()
        self.targets = tokens[np.arange(len(indices))[:, None], positions + 1]
        target = self.targets.ravel()
        self.target_counts = np.bincount(target, minlength=VOCAB)
        by_target = np.stack([np.bincount(target, weights=x, minlength=VOCAB) for x in token_weights.T], axis=1)
        target_weights = np.divide(by_target, self.target_counts[:, None], out=np.zeros_like(by_target),
                                   where=self.target_counts[:, None] > 0)
        self.position_weights = token_weights.reshape(*self.targets.shape, len(GROUPS))
        self.reference_weights = target_weights[self.targets]

    def estimate(self, values, center=False):
        values = values.reshape(-1, self.targets.size).astype(np.float64)
        if center:
            for i, value in enumerate(values):
                sums = np.bincount(self.targets.ravel(), weights=value, minlength=VOCAB)
                average = np.divide(sums, self.target_counts, out=np.zeros_like(sums), where=self.target_counts > 0)
                values[i] -= average[self.targets.ravel()]
        feat_means = (self.membership.T @ values.T).T / self.feature_counts.clip(min=1)
        native = np.einsum("vst,stg->vsg", values.reshape(-1, *self.targets.shape),
                           self.position_weights, optimize=True)
        influence = native - np.stack([
            (feat_means * self.weights[:, g]) @ self.sequence_counts.T for g in range(len(GROUPS))
        ], axis=-1)
        if center:
            influence -= np.einsum("vst,stg->vsg", values.reshape(-1, *self.targets.shape),
                                   self.reference_weights, optimize=True)
        result = native.sum(axis=1)
        np.testing.assert_allclose(influence.sum(axis=1), 0, atol=2e-9)
        return result, influence


def interval(row, key, value, influence, simultaneous=False):
    se = float(confidence(influence))
    row[key] = float(value)
    row[f"{key}_lo"] = float(value - 1.96 * se)
    row[f"{key}_hi"] = float(value + 1.96 * se)
    if simultaneous:
        row[f"{key}_sim_lo"] = float(value - CUTOFF * se)
        row[f"{key}_sim_hi"] = float(value + CUTOFF * se)


def summarize(result_dir, evaluation, indices, positions):
    rows, gap_rows, pair_rows, spectra, per_arm = [], [], [], [], {}
    for stage, fork, step, *_ in FORKS:
        for arm, depth in (("fixed", stage), ("added", stage + 1)):
            tag = f"{step}_r{depth}_{arm}"
            receipt = json.loads((result_dir / f"{tag}.json").read_text())
            assay = dict(stage=stage, fork_step=fork, end_step=step, arm=arm, loops=depth)
            with np.load(result_dir / f"{tag}.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(indices, z["sequence_indices"])
                np.testing.assert_array_equal(positions, z["sequence_positions"])
                losses, intensity = z["loss"], z["perturbation_rms"]
                for letter in MATRICES:
                    spectrum = z[f"s_{letter}"]
                    energy = spectrum.astype(np.float64) ** 2
                    for band, lo, hi in zip(SPECTRAL_BANDS, EDGES, EDGES[1:]):
                        spectra.append(dict(**assay, matrix=letter, band=band, rank_first=lo+1, rank_last=hi,
                                            singular_max=float(spectrum[lo]), singular_min=float(spectrum[hi-1]),
                                            weight_energy_share=float(energy[lo:hi].sum() / energy.sum())))
            diff = losses[1:] - losses[:1]
            raw, raw_if = evaluation.estimate(diff)
            adjusted, adj_if = evaluation.estimate(diff, center=True)
            base, _ = evaluation.estimate(losses[:1])
            for i, (cycle, letter, band, mode) in enumerate(receipt["conditions"][::2]):
                random = 2 * i + 1
                real = 2 * i
                assert mode == "spectral" and receipt["conditions"][random] == [cycle, letter, band, "random"]
                case = dict(**assay, loop_pass=cycle, matrix=letter, band=band, perturbation_rms=float(intensity[i]))
                value = adjusted[real] - adjusted[random]
                effect_if = adj_if[real] - adj_if[random]
                per_arm[stage, arm, cycle, letter, band] = (value, effect_if, adjusted[real], adj_if[real])
                for g, support in enumerate(evaluation.metadata):
                    nll = float(base[0, g])
                    row = dict(**case, **support, native_nll=nll, ablated_nll=nll + float(raw[real, g]))
                    interval(row, "penalty", raw[real, g], raw_if[real, :, g])
                    interval(row, "random_penalty", raw[random, g], raw_if[random, :, g])
                    interval(row, "adjusted_penalty", adjusted[real, g], adj_if[real, :, g])
                    interval(row, "adjusted_excess", value[g], effect_if[:, g])
                    rows.append(row)
                lo, hi = 2, 0
                row = dict(**case)
                interval(row, "raw_low_minus_high", raw[real, lo] - raw[real, hi],
                         raw_if[real, :, lo] - raw_if[real, :, hi])
                interval(row, "adjusted_low_minus_high", adjusted[real, lo] - adjusted[real, hi],
                         adj_if[real, :, lo] - adj_if[real, :, hi], simultaneous=True)
                interval(row, "excess_low_minus_high", value[lo] - value[hi],
                         effect_if[:, lo] - effect_if[:, hi], simultaneous=True)
                gap_rows.append(row)
            print(f"{tag}: aggregated {len(receipt['conditions']) // 2} interventions", flush=True)
        for cycle in range(1, stage + 1):
            for letter in MATRICES:
                for band in SPECTRAL_BANDS:
                    added, ai, raw_a, rai = per_arm[stage, "added", cycle, letter, band]
                    fixed, fi, raw_f, rfi = per_arm[stage, "fixed", cycle, letter, band]
                    for g, name in enumerate(GROUPS+("low_minus_high",)):
                        case = dict(stage=stage, end_step=step, loop_pass=cycle, matrix=letter, band=band, group=name)
                        if name == "low_minus_high":
                            interval(case, "added_minus_fixed", (added[2]-fixed[2])-(added[0]-fixed[0]),
                                     (ai[:, 2]-fi[:, 2])-(ai[:, 0]-fi[:, 0]))
                            interval(case, "spectral_added_minus_fixed", (raw_a[2]-raw_f[2])-(raw_a[0]-raw_f[0]),
                                     (rai[:, 2]-rfi[:, 2])-(rai[:, 0]-rfi[:, 0]))
                        else:
                            interval(case, "added_minus_fixed", added[g] - fixed[g], ai[:, g] - fi[:, g])
                            interval(case, "spectral_added_minus_fixed", raw_a[g] - raw_f[g], rai[:, g] - rfi[:, g])
                        pair_rows.append(case)
    return rows, gap_rows, pair_rows, spectra


def plot(rows, result_dir):
    tags = [(matrix, band) for matrix in MATRICES for band in SPECTRAL_BANDS]
    all_vals = np.array([r["adjusted_excess"] for r in rows])
    acc = max(abs(all_vals.min()), abs(all_vals.max()))
    global_scale = SymLogNorm(linthresh=3e-4, vmin=-acc, vmax=acc, base=10)
    for stage, start, step, *_ in FORKS:
        use = [r for r in rows if r["stage"] == stage]
        pass_names = [(arm, r) for arm, depth in (("fixed", stage), ("added", stage+1))
                      for r in range(1, depth+1)]
        titles = [name.capitalize() + "-frequency features" for name in GROUPS]
        keys = ("penalty", "adjusted_excess")
        fig, axes = plt.subplots(2, 3, figsize=(14.1, 6.1))
        fig.subplots_adjust(top=.76, bottom=.24, left=.11, right=.899, hspace=.54, wspace=.21)
        header(fig, f"Q/K/V weight spectrum  |  R={stage} vs R={stage+1}  ·  {start//1000}k–{step//1000}k",
               "Single-pass 25% attenuation  •  Teacher SAE activation frequency fixed on training calibration")
        map_ = {(r["arm"], r["loop_pass"], r["matrix"], r["band"], r["group"]): r for r in use}
        raw_max = max(abs(r["penalty"]) for r in rows)
        text_labels = [f"{arm.capitalize()} · pass {r}" for arm, r in pass_names]
        for i, key in enumerate(keys):
            used_norm = SymLogNorm(linthresh=3e-4, vmin=-raw_max, vmax=raw_max) if i == 0 else global_scale
            for j, name in enumerate(GROUPS):
                ax = axes[i, j]
                values = np.array([[map_[arm, r, m, b, name][key] for m, b in tags] for arm, r in pass_names])
                heat = ax.imshow(values, cmap="RdBu_r", norm=used_norm, interpolation="nearest", aspect="auto")
                if i == 0:
                    ax.set_title(titles[j], fontsize=11, weight="bold")
                ax.axhline(stage-.5, color="white", lw=2)
                ax.set_xticks(range(9), [m + "\n" + b[0].upper() for m, b in tags], fontsize=8)
                ax.set_yticks(range(len(pass_names)), text_labels if j == 0 else [""] * len(pass_names), fontsize=8)
                ax.tick_params(length=0)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                for x in (2.5, 5.5):
                    ax.axvline(x, color="white", lw=1)
            label = ("Raw NLL penalty" if i == 0 else "Same-target excess penalty")
            bar_ax = fig.add_axes([.916, .56 if i==0 else .24, .013, .20])
            cbar = fig.colorbar(heat, cax=bar_ax)
            cbar.set_ticks([t for t in (-.1, -.01, -.001, 0, .001, .01, .1) if used_norm.vmin < t < used_norm.vmax])
            cbar.set_label(label, fontsize=9)
            cbar.ax.tick_params(labelsize=8)
        fig.text(.02, .11, "S / M / W = strong / middle / weak singular-value bands. Red = higher NLL penalty.",
                 fontsize=9, color="#455875")
        fig.text(.02, .058, "Bottom row subtracts the equal-amplitude random control, then centers by target token ID. "
                            "Both rows use symmetric log scales shared across stages.", fontsize=9, color="#455875")
        write_figure(fig, result_dir, f"stage_{stage}_qkv_parameter_bands")


def plot_frequency_gap(contrasts, result_dir):
    maximum = max(abs(row["excess_low_minus_high"]) for row in contrasts)
    scale = SymLogNorm(linthresh=3e-4, vmin=-maximum, vmax=maximum)
    tags = [(matrix, band) for matrix in MATRICES for band in SPECTRAL_BANDS]
    fig, axes = plt.subplots(1, 3, figsize=(14.1, 4.85))
    fig.subplots_adjust(top=.71, bottom=.25, left=.105, right=.902, wspace=.43)
    header(fig, "Which Q/K/V weight directions selectively support low-frequency contexts?",
           "Low-frequency minus high-frequency NLL penalty  •  Same target ID and equal-amplitude random correction")
    for ax, (stage, _, end, *_) in zip(axes, FORKS):
        cases = {(row["arm"], row["loop_pass"], row["matrix"], row["band"]): row
                 for row in contrasts if row["stage"] == stage}
        passes = [(arm, r) for arm, depth in (("fixed", stage), ("added", stage+1))
                  for r in range(1, depth+1)]
        grid = [[cases[arm, r, m, b] for m, b in tags] for arm, r in passes]
        values = np.array([[row["excess_low_minus_high"] for row in line] for line in grid])
        heat = ax.imshow(values, cmap="RdBu_r", norm=scale, interpolation="nearest", aspect="auto")
        for y, line in enumerate(grid):
            for x, row in enumerate(line):
                if row["excess_low_minus_high_sim_lo"] > 0 or row["excess_low_minus_high_sim_hi"] < 0:
                    ax.plot(x, y, "o", ms=3.7, color="#141c28", markeredgecolor="white", markeredgewidth=.45)
        ax.set_title(f"R={stage} vs R={stage+1}  ·  {end//1000}k", fontsize=11, weight="bold")
        ax.set_xticks(range(9), [m + "\n" + b[0].upper() for m, b in tags], fontsize=8)
        ax.set_yticks(range(len(passes)), [f"{arm.capitalize()} · pass {r}" for arm, r in passes], fontsize=8)
        ax.tick_params(length=0)
        ax.axhline(stage-.5, lw=2, color="white")
        for x in (2.5, 5.5):
            ax.axvline(x, color="white", lw=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes([.92, .27, .013, .42])
    colorbar = fig.colorbar(heat, cax=cax)
    colorbar.set_label("Extra penalty (nats/token)", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)
    fig.text(.02, .135, "Red means that weakening the direction harms low-frequency feature contexts more.",
             fontsize=9, color="#455875")
    fig.text(.02, .08, "Dots mark 95% simultaneous intervals excluding zero. S / M / W = strong / middle / weak.",
             fontsize=9, color="#455875")
    write_figure(fig, result_dir, "qkv_parameter_frequency_contrast")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay = args.run / "artifacts/pairwise_review_20261207/teacher_frequency_annotations.npz"
    with np.load(replay, allow_pickle=False) as z:
        indices, positions = make_panel(z["aligned"])
    evaluation = Evaluation(args.run, indices, positions)
    print("Panel groups:", evaluation.metadata, flush=True)
    rows, contrasts, paired, spectra = summarize(args.output, evaluation, indices, positions)
    table(args.output / "feature_group_support.csv", evaluation.metadata)
    table(args.output / "qkv_parameter_band_nll.csv", rows)
    table(args.output / "low_vs_high.csv", contrasts)
    table(args.output / "matched_pass_added_vs_fixed.csv", paired)
    table(args.output / "weight_spectrum_bands.csv", spectra)
    plot(rows, args.output)
    plot_frequency_gap(contrasts, args.output)


if __name__ == "__main__":
    main()
