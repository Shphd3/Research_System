"""Compare read and vocabulary-write geometry of frozen E16 HIFER feature pairs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from conditional_capacity_e16 import digest
from hifer_pair_selection import SEED, save_csv
from hifer_pair_teacher import vocabulary_geometry

PERCENTILE = .95
NEAR_ZERO = .05
NEAR_ORTHOGONAL = .05
GROUPS = ("A", "B", "C", "D")
COLORS = {"A": "#2c6bed", "B": "#e67e22", "C": "#279778", "D": "#9a9fa8"}


def cosine_rows(x, y):
    denominator = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.clip(np.sum(x * y, axis=1, dtype=np.float64) / denominator, -1., 1.)


def geometry(pairs, context, device):
    ids = np.unique(pairs[["feature_a", "feature_b"]])
    dec, gamma_dirs, gram, tokens = vocabulary_geometry(ids, device)
    a, b = (pairs[c].to_numpy() for c in ("feature_a", "feature_b"))
    ia, ib = np.searchsorted(ids, a), np.searchsorted(ids, b)
    counts = context["count"]
    np.testing.assert_array_equal(counts[a], pairs.count_a)
    np.testing.assert_array_equal(counts[b], pairs.count_b)
    means = context["means"].astype(np.float64)
    mean_a, mean_b = means[a], means[b]
    pairs["decoder_cosine"] = cosine_rows(dec[ia].astype(np.float64), dec[ib].astype(np.float64))
    pairs["context_cosine"] = cosine_rows(mean_a, mean_b)
    center = context["global_mean"]
    pairs["context_centered_cosine"] = cosine_rows(mean_a - center, mean_b - center)
    left, right = gamma_dirs[ia].astype(np.float64), gamma_dirs[ib].astype(np.float64)
    pairs["write_cosine"] = np.clip(np.einsum("ij,ij->i", left @ gram, right), -1., 1.)
    intersections = np.array([len(np.intersect1d(tokens[x], tokens[y], assume_unique=True))
                              for x, y in zip(ia, ib)])
    pairs["write_top50_shared"] = intersections
    pairs["write_top50_jaccard"] = intersections / (100 - intersections)
    assert np.isfinite(pairs.select_dtypes("number").to_numpy()).all()


def quadrants(pairs, thresholds):
    write = pairs.write_cosine.to_numpy()
    pairs["write_positive"] = write > 0
    pairs["write_negative"] = write < 0
    pairs["write_near_zero"] = np.abs(write) <= NEAR_ZERO
    pairs["write_remainder"] = np.abs(write) > NEAR_ZERO
    for name, field, quadrant in (
        ("context", "context_cosine", "quadrant"),
        ("context_centered", "context_centered_cosine", "centered_quadrant"),
        ("decoder", "decoder_cosine", "decoder_quadrant"),
    ):
        read = pairs[field].to_numpy()
        high = read >= thresholds[field]
        orthogonal = np.abs(read) <= NEAR_ORTHOGONAL
        pairs[f"{name}_read_near_orthogonal"] = orthogonal
        pairs[f"{name}_read_intermediate"] = ~high & ~orthogonal
        pairs[f"{name}_read_high"] = high
        pairs[quadrant] = np.select(
            [high & (write > 0), high & (write < 0), ~high & (write > 0), ~high & (write < 0)],
            ["high_read_positive_write", "high_read_negative_write", "low_read_positive_write",
             "low_read_negative_write"], default="zero_write",
        )


def group_summary(pairs, out):
    measures = ("frequency_a", "frequency_b", "frequency_ratio_b_over_a", "frequency_ratio_max_min",
                "absolute_depth_diff", "shared_root_ancestry_count", "p_b_given_a", "p_a_given_b", "lift",
                "activation_cosine", "decoder_cosine", "context_cosine", "context_centered_cosine", "write_cosine",
                "write_top50_jaccard", "write_top50_shared")
    rows, regions = [], []
    for name, subset in [(g, pairs[pairs.group == g]) for g in GROUPS] + [
        (f"D_matched_{g}", pairs[(pairs.group == "D") & (pairs.matched_group == g)]) for g in GROUPS[:-1]
    ]:
        for field in measures:
            values = subset[field].to_numpy()
            low, median, high = np.quantile(values, [.25, .5, .75])
            rows.append(dict(group=name, n=len(values), feature_count=np.unique(subset[["feature_a", "feature_b"]]).size,
                             metric=field, mean=float(values.mean()), q25=float(low), median=float(median),
                             q75=float(high)))
        for field in ("quadrant", "decoder_quadrant", "centered_quadrant"):
            for region in ("high_read_positive_write", "high_read_negative_write", "low_read_positive_write",
                           "low_read_negative_write", "zero_write", "near_zero_write",
                           "remainder_outside_near_zero", "near_orthogonal_read", "intermediate_read"):
                prefix = {"quadrant": "context", "centered_quadrant": "context_centered",
                          "decoder_quadrant": "decoder"}[field]
                if region == "near_orthogonal_read":
                    hits = subset[f"{prefix}_read_near_orthogonal"]
                elif region == "intermediate_read":
                    hits = subset[f"{prefix}_read_intermediate"]
                elif region == "near_zero_write":
                    hits = subset.write_near_zero
                elif region == "remainder_outside_near_zero":
                    hits = subset.write_remainder
                else:
                    hits = subset[field] == region
                high_flag = {"quadrant": "context_read_high", "centered_quadrant": "context_centered_read_high",
                             "decoder_quadrant": "decoder_read_high"}[field]
                regions.append(dict(group=name, definition=field, region=region,
                                    n=int(hits.sum()), total=len(subset), share=float(hits.mean()),
                                    read_high_denominator=int(subset[high_flag].sum()),
                                    outside_near_zero=int((hits & subset.write_remainder).sum()),
                                    positive_deadband=int((hits & subset.write_near_zero & subset.write_positive).sum()),
                                    negative_deadband=int((hits & subset.write_near_zero & subset.write_negative).sum()),
                                    median_write=float(subset.loc[hits, "write_cosine"].median()) if hits.any() else "",
                                    median_jaccard=float(subset.loc[hits, "write_top50_jaccard"].median()) if hits.any() else ""))
    save_csv(out / "group_summary.csv", rows)
    save_csv(out / "quadrants.csv", regions)
    matching = pairs[pairs.group == "D"].merge(pairs[pairs.group != "D"], left_on="matched_pair_id", right_on="pair_id",
                                              suffixes=("_ref", "_struct"), validate="one_to_one")
    output = []
    for g in GROUPS[:-1]:
        match = matching[matching.group_struct == g]
        for field in ("count_a", "count_b", *measures[3:]):
            x, y = match[f"{field}_struct"], match[f"{field}_ref"]
            difference = (x - y).to_numpy(dtype=float)
            row = dict(group=g, n=len(match), metric=field, mean_structural=float(x.mean()),
                       mean_matched_control=float(y.mean()), mean_difference=float(difference.mean()),
                       median_difference=float(np.median(difference)))
            if field in ("count_a", "count_b"):
                ratio = np.log(x / y).abs()
                row.update(p95_absolute_log_ratio=float(ratio.quantile(.95)), max_absolute_log_ratio=float(ratio.max()))
            else:
                row.update(p95_absolute_log_ratio="", max_absolute_log_ratio="")
            output.append(row)
    save_csv(out / "matched_contrasts.csv", output)


def feature_folds(pairs):
    rng = np.random.default_rng(SEED + 1)
    ids = np.unique(pairs[["feature_a", "feature_b"]].to_numpy())
    fold = np.empty(ids.size, dtype=np.int64)
    fold[rng.permutation(len(fold))] = np.arange(len(fold)) % 5
    return fold[np.searchsorted(ids, pairs.feature_a)], fold[np.searchsorted(ids, pairs.feature_b)]


def compare_conflict(pairs, out):
    fa, fb = feature_folds(pairs)
    first, second = np.minimum(fa, fb), np.maximum(fa, fb)
    features = pairs.assign(
        log_frequency_product=np.log(pairs.frequency_a * pairs.frequency_b),
        log_frequency_ratio=np.log(pairs.frequency_ratio_max_min),
        log1p_lift=np.log1p(pairs.lift),
        symmetric_conditional=pairs[["p_b_given_a", "p_a_given_b"]].min(axis=1),
    )
    single = [
        "activation_cosine", "symmetric_conditional", "log1p_lift", "decoder_cosine",
        "context_cosine", "context_centered_cosine", "absolute_depth_diff", "same_origin",
        "log_frequency_ratio", "log_frequency_product",
    ]
    configurations = {f: [f] for f in single}
    configurations["combined_without_geometry"] = [
        "activation_cosine", "symmetric_conditional", "log1p_lift", "absolute_depth_diff",
        "same_origin", "log_frequency_ratio", "log_frequency_product",
    ]
    configurations["combined_all"] = single
    high = pairs.context_read_high.to_numpy()
    labels = pairs.write_negative.to_numpy()
    all_rows = np.ones(len(pairs), dtype=bool)
    outcomes = {
        "high_read_negative_write_all_pairs": (all_rows, high & labels),
        "negative_write_given_high_read": (high, labels),
        "write_below_minus005_given_high_read": (high, pairs.write_cosine.to_numpy() < -.05),
    }
    rows, pointwise = [], []
    for outcome, (eligible, truth) in outcomes.items():
        hist = pd.DataFrame(dict(pair_id=pairs.pair_id[eligible], feature_fold_a=fa[eligible],
                                 feature_fold_b=fb[eligible], outcome=outcome, truth=truth[eligible]))
        for key, fields in configurations.items():
            x = features[fields].to_numpy(dtype=float)
            predicted = np.full(len(x), np.nan)
            for lo in range(5):
                for hi in range(lo, 5):
                    test = eligible & (first == lo) & (second == hi)
                    if not test.any():
                        continue
                    train = eligible & (fa != lo) & (fb != lo) & (fa != hi) & (fb != hi)
                    assert train.sum() >= 100 and np.unique(truth[train]).size == 2
                    estimate = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=500))
                    estimate.fit(x[train], truth[train])
                    predicted[test] = estimate.predict_proba(x[test])[:, 1]
            assert np.isfinite(predicted[eligible]).all()
            hist[key] = predicted[eligible]
            for group in ("all", "A_B_C"):
                keep = eligible & (pairs.group.to_numpy() != "D" if group == "A_B_C" else eligible)
                observed, score = truth[keep], predicted[keep]
                rows.append(dict(outcome=outcome, comparison_group=group, model=key, n=int(keep.sum()),
                                 events=int(observed.sum()), prevalence_AP_baseline=float(observed.mean()),
                                 auroc=float(roc_auc_score(observed, score)),
                                 average_precision=float(average_precision_score(observed, score))))
        pointwise.append(hist)
    rows.sort(key=lambda row: (row["outcome"], row["comparison_group"], -row["auroc"]))
    save_csv(out / "heldout_conflict_prediction.csv", rows)
    pd.concat(pointwise, ignore_index=True).to_csv(out / "heldout_conflict_prediction_per_pair.csv", index=False)


def high_low_summary(pairs, out):
    subsets = [(group, pairs[pairs.group == group]) for group in ("A", "D", "random")]
    subsets.append(("random_min128_each",
                    pairs[(pairs.group == "random") & (pairs.count_a >= 128) & (pairs.count_b >= 128)]))
    rows = []
    for group, pair in subsets:
        for name, mask in (("all", np.ones(len(pair), dtype=bool)),
                           ("high_context_read", pair.context_read_high.to_numpy()),
                           ("high_centered_context_read", pair.context_centered_read_high.to_numpy()),
                           ("high_decoder_read", pair.decoder_read_high.to_numpy())):
            selected = pair[mask]
            n = len(selected)
            rows.append(dict(group=group, conditioning=name, all_pairs=len(pair), denominator=n,
                             positive_write=int(selected.write_positive.sum()),
                             negative_write=int(selected.write_negative.sum()),
                             below_minus005=int((selected.write_cosine < -.05).sum()),
                             near_zero_write=int(selected.write_near_zero.sum()),
                             negative_share=float(selected.write_negative.mean()) if n else "",
                             below_minus005_share=float((selected.write_cosine < -.05).mean()) if n else "",
                             context_cosine_median=float(selected.context_cosine.median()) if n else "",
                             write_cosine_median=float(selected.write_cosine.median()) if n else "",
                             write_top50_nonzero=int((selected.write_top50_jaccard > 0).sum())))
    save_csv(out / "high_low_summary.csv", rows)


def compare_predictors(pairs, out):
    """Each test pair uses a fit that excludes both of its feature folds."""
    fa, fb = feature_folds(pairs)
    first, second = np.minimum(fa, fb), np.maximum(fa, fb)
    all_predictors = {
        "frequency": [],
        "frequency_coactivation": ["activation_cosine", "p_b_given_a", "p_a_given_b", "log1p_lift"],
        "frequency_decoder": ["decoder_cosine"],
        "frequency_context": ["context_cosine"],
        "frequency_centered_context": ["context_centered_cosine"],
        "frequency_decoder_context": ["decoder_cosine", "context_cosine"],
        "frequency_all": ["activation_cosine", "p_b_given_a", "p_a_given_b", "log1p_lift",
                          "decoder_cosine", "context_cosine", "context_centered_cosine"],
    }
    predictors = pairs.assign(log_count_a=np.log(pairs.count_a), log_count_b=np.log(pairs.count_b),
                              log1p_lift=np.log1p(pairs.lift))
    y = pairs.write_cosine.to_numpy()
    label = y > 0
    matrix = {}
    for key, additional in all_predictors.items():
        fields = ["log_count_a", "log_count_b", *additional]
        x = predictors[fields].to_numpy()
        predicted = np.full(len(x), np.nan)
        for lo in range(5):
            for hi in range(lo, 5):
                test = (first == lo) & (second == hi)
                if not test.any():
                    continue
                train = (fa != lo) & (fb != lo) & (fa != hi) & (fb != hi)
                assert train.sum() >= 100
                estimator = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                estimator.fit(x[train], y[train])
                predicted[test] = estimator.predict(x[test])
        assert np.isfinite(predicted).all()
        matrix[key] = predicted
    rows = []
    for outcome in ("all", "A_B_C", *GROUPS):
        eligible = np.ones(len(pairs), dtype=bool) if outcome == "all" else (
            pairs.group.to_numpy() != "D" if outcome == "A_B_C" else pairs.group.to_numpy() == outcome)
        for key, prediction in matrix.items():
            truth, fitted = y[eligible], prediction[eligible]
            labels = label[eligible]
            rows.append(dict(group=outcome, predictor=key, n=int(eligible.sum()),
                             positive_writes=int(labels.sum()), r2=float(r2_score(truth, fitted)),
                             mae=float(mean_absolute_error(truth, fitted)),
                             spearman=float(spearmanr(truth, fitted).statistic),
                             auroc_sign=float(roc_auc_score(labels, fitted)) if 0 < labels.mean() < 1 else ""))
    save_csv(out / "heldout_prediction.csv", rows)
    frame = pd.DataFrame(dict(pair_id=pairs.pair_id, feature_fold_a=fa, feature_fold_b=fb, **matrix))
    frame.to_csv(out / "heldout_prediction_per_pair.csv", index=False)

    correlations = []
    for group in ("all", *GROUPS):
        sample = pairs if group == "all" else pairs[pairs.group == group]
        for field in ("activation_cosine", "lift", "decoder_cosine", "context_cosine", "context_centered_cosine"):
            for target in ("write_cosine", "write_top50_jaccard"):
                correlations.append(dict(group=group, n=len(sample), predictor=field, target=target,
                                         spearman=float(spearmanr(sample[field], sample[target]).statistic)))
    save_csv(out / "spearman.csv", correlations)


def plot_pairs(pairs, thresholds, out):
    fields = (("context_cosine", "Cosine of mean positive-position hidden states"),
              ("decoder_cosine", "SAE decoder cosine"),
              ("activation_cosine", "Binary same-position activation cosine"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, layout="constrained")
    for ax, (field, title) in zip(axes, fields):
        ax.axhspan(-NEAR_ZERO, NEAR_ZERO, color="#e8edf3", zorder=0)
        ax.axhline(0, color="#38465a", linewidth=.8)
        if field in thresholds:
            ax.axvline(thresholds[field], color="#38465a", linewidth=.8, linestyle="--")
        for group in ("D", "B", "C", "A"):
            batch = pairs[pairs.group == group]
            ax.scatter(batch[field], batch.write_cosine, marker="o", c=COLORS[group], s=9,
                       alpha=.40 if group != "D" else .22, linewidths=0, label=f"{group} ({len(batch)})")
        ax.set_xlabel(title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Vocabulary-write cosine")
    axes[-1].legend(loc="best", frameon=False)
    fig.savefig(out / "read_write_scatter.png", dpi=210)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    titles = (("context_cosine", "Context read cosine"), ("write_cosine", "Vocabulary-write cosine"),
              ("write_top50_jaccard", "Top-50 Jaccard"))
    for ax, (field, title) in zip(axes, titles):
        values = [np.sort(pairs.loc[pairs.group == kind, field].to_numpy()) for kind in GROUPS]
        for key, value in zip(GROUPS, values):
            ax.step(value, np.arange(1, len(value) + 1) / len(value), where="post", color=COLORS[key], label=key)
        ax.set_xlabel(title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cumulative proportion of pairs")
    axes[-1].legend(loc="lower right", frameon=False)
    fig.savefig(out / "group_geometry_ecdf.png", dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = args.out
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pairs = pd.read_csv(out / "pair_selection.csv")
    high_low = pd.read_csv(out / "high_low_selection.csv")
    all_pairs = pd.concat([pairs, high_low], ignore_index=True)
    with np.load(out / "context_means.npz") as context:
        geometry(all_pairs, context, torch.device(args.device))
        receipt = dict(positive_positions=int(context["eval_positions"]),
                       eval_token_sha256=str(context["token_sha256"]),
                       cache_probe_positions=int(context["probe_positions"]),
                       cache_probe_disagreements=int(context["probe_disagreements"]))
    pairs = all_pairs.iloc[:len(pairs)].copy()
    high_low = all_pairs.iloc[len(pairs):].copy()
    fields = ("context_cosine", "context_centered_cosine", "decoder_cosine")
    thresholds = {field: float(pairs.loc[pairs.group == "D", field].quantile(PERCENTILE)) for field in fields}
    quadrants(pairs, thresholds)
    quadrants(high_low, thresholds)
    high_low.to_csv(out / "high_low_pairs.csv", index=False)
    high_low_summary(high_low, out)
    pair_temp = out / "pairs.tmp"
    pairs.to_csv(pair_temp, index=False)
    pair_temp.replace(out / "pairs.csv")
    group_summary(pairs, out)
    compare_predictors(pairs, out)
    compare_conflict(pairs, out)
    plot_pairs(pairs, thresholds, out)
    info = {
        "selection": json.loads((out / "selection.json").read_text()),
        "context": receipt,
        "read_high_quantile_of_D": PERCENTILE, "read_high_thresholds": thresholds,
        "write_sign_threshold": 0, "write_near_zero_absolute_cosine_max": NEAR_ZERO,
        "near_orthogonal_read_absolute_cosine_max": NEAR_ORTHOGONAL,
        "conflict_prediction": "Logistic regression C=1, five fixed feature folds, each test row excludes both endpoint folds from fitting. Main conditional estimand is write cosine below zero among high-context-read pairs. Full sample composite flag includes the read threshold by definition.",
        "high_low_population": "Independent uniform Cartesian-product sample of top10 and positive bottom30 EVAL features; all thresholds are identical with the primary A/B/C/D references.",
        "context_read": "unweighted mean frozen Qwen3 layer-27 pre-MLP hidden vector over all positions with positive feature",
        "context_read_sensitivity": "same, after subtracting the mean of all EVAL positions before cosine",
        "decoder_read": "cosine of E16 SAE decoder atoms at the layer-27 pre-MLP input",
        "write": "RMSNorm applied to each decoder atom direction, then Qwen3 tied vocabulary projection; same positive scaling cancels in cosine and ranking",
        "write_top50": "set overlap of 50 highest signed projected entries",
        "predictor": "Ridge fixed alpha=10 with fit scaling and 15 pairs of feature folds. Each fit excludes both folds touched by its test pairs.",
        "boundary": "Vocabulary projection is a standalone geometric proxy at the readout. The E16 tap is before the final MLP, so this omits local MLP Jacobian, residual context, and actual loss/gradient effects.",
    }
    artifacts = ("pair_selection.csv", "pairs.csv", "group_summary.csv", "quadrants.csv", "matched_contrasts.csv",
                 "heldout_prediction.csv", "heldout_prediction_per_pair.csv", "spearman.csv",
                 "read_write_scatter.png", "group_geometry_ecdf.png", "context_means.npz",
                 "asset_access_strict.json", "high_low_selection.csv", "high_low_pairs.csv", "high_low_summary.csv",
                 "heldout_conflict_prediction.csv", "heldout_conflict_prediction_per_pair.csv")
    info["artifact_sha256"] = {p: digest(out / p) for p in artifacts}
    code = Path(__file__).parent
    info["source_sha256"] = {p: digest(code / p) for p in ("hifer_pair_teacher.py", "hifer_pair_selection.py",
                             "hifer_pair_geometry.py", "conditional_capacity_hifer_layers.py", "conditional_capacity_e16.py")}
    (out / "geometry_summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Completed {len(pairs)} EVAL pairs with thresholds {thresholds}", flush=True)


if __name__ == "__main__":
    main()
