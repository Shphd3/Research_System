"""Choose which skills should interact using within-budget cross-validation."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

from conditional_capacity_synthetic import (CONTEXTS, INPUT, NOISE, OUTPUT, SKILLS, SKILL_MASS,
                                            SIZES, THRESHOLD, truths, write_csv)


CELLS = CONTEXTS * SKILLS
GROUPS = CONTEXTS - 1 + CELLS
MODELS = ("shared", "private", "cross_validated", "same_size_random", "known_interactions")
SKILL_SETS = [left + right for left, right in product(combinations(range(4), 2), combinations(range(4, 8), 2))]


def columns_for(skills):
    columns = list(range((CONTEXTS - 1 + SKILLS) * INPUT))
    for parent, skill in product(range(1, CONTEXTS), skills):
        index = CONTEXTS - 1 + SKILLS + (parent - 1) * SKILLS + skill
        columns.extend(range(index * INPUT, (index + 1) * INPUT))
    return np.array(columns)


def design(context, skill, feature):
    count = len(context)
    parents = context > 0
    interaction = CONTEXTS - 1 + SKILLS + (context - 1) * SKILLS + skill
    group = np.r_[context[parents] - 1, CONTEXTS - 1 + skill, interaction[parents]]
    selected = np.r_[np.flatnonzero(parents), np.arange(count), np.flatnonzero(parents)]
    rows = np.repeat(selected, INPUT)
    cols = (group[:, None] * INPUT + np.arange(INPUT)).ravel()
    values = feature[selected].ravel()
    return sparse.csr_matrix((values, (rows, cols)), shape=(count, GROUPS * INPUT))


def regression_stats(x, y):
    return (x.T @ x).toarray(), x.T @ y


def slice_stats(stats, columns):
    gram, response = stats
    return gram[np.ix_(columns, columns)], response[columns]


def solve(stats):
    gram, response = stats
    values, vectors = linalg.eigh(gram, check_finite=False)
    active = values > values[-1] * 1e-10
    projected = vectors[:, active].T @ response
    return vectors[:, active] @ (projected / values[active, None])


def coefficient_loss(stats, coefficient):
    gram, response = stats
    return float(np.sum(coefficient * (gram @ coefficient - 2 * response)))


def width_replay(rng):
    results = []
    for dimension in (1000, 10000):
        radial = rng.normal(size=(128, dimension))
        cumulative = np.cumsum(np.square(radial), axis=1)
        for n in (0, dimension // 4, dimension // 2, dimension * 9 // 10, dimension):
            residual = 1 - (cumulative[:, n - 1] / cumulative[:, -1] if n else np.zeros(len(radial)))
            results.append(dict(dimension=dimension, independent_examples=n, analytic=1 - n / dimension,
                                monte_carlo_mean=float(residual.mean()),
                                monte_carlo_se=float(residual.std(ddof=1) / np.sqrt(len(radial))),
                                independent_haar_directions=len(radial)))
    return results


def one_seed(seed):
    rng = np.random.default_rng(seed)
    shared_truth, interaction_truth = truths(rng)
    truth_idx = int(rng.integers(len(SKILL_SETS)))
    truth_set = SKILL_SETS[truth_idx]
    shuffled_idx = int(rng.integers(len(SKILL_SETS)))
    truth = shared_truth.copy()
    truth[:, list(truth_set)] = interaction_truth[:, list(truth_set)]
    count = int(SIZES[-1])
    c, s = rng.integers(CONTEXTS, size=count), rng.choice(SKILLS, size=count, p=SKILL_MASS)
    z = rng.normal(size=(count, INPUT))
    y = np.einsum("ni,nij->nj", z, truth[c, s]) + rng.normal(scale=NOISE, size=(count, OUTPUT))
    matrix = design(c, s, z)
    evaluation = design(np.repeat(np.arange(CONTEXTS), SKILLS * INPUT),
                        np.tile(np.repeat(np.arange(SKILLS), INPUT), CONTEXTS),
                        np.tile(np.eye(INPUT), (CELLS, 1)))
    samples = np.arange(count)
    options = [columns_for(subset) for subset in SKILL_SETS]
    thresholds = dict.fromkeys(MODELS)
    measures, decisions = [], []
    for n in SIZES:
        total = regression_stats(matrix[:n], y[:n])
        fold_data = [regression_stats(matrix[:n][samples[:n] % 3 == fold], y[:n][samples[:n] % 3 == fold])
                     for fold in range(3)]
        fold_fits = [tuple(t - v for t, v in zip(total, validation)) for validation in fold_data]
        errors = np.zeros(len(options))
        for index, columns in enumerate(options):
            for training, validation in zip(fold_fits, fold_data):
                fitted = solve(slice_stats(training, columns))
                errors[index] += coefficient_loss(slice_stats(validation, columns), fitted)
        best = int(np.argmin(errors))
        private = np.arange((CONTEXTS - 1) * INPUT, GROUPS * INPUT)
        chosen = (columns_for(()), private, options[best], options[shuffled_idx], options[truth_idx])
        decisions.append(dict(seed=seed, examples=int(n), true_interaction=str(truth_set),
                              selected_interaction=str(SKILL_SETS[best]), random_interaction=str(SKILL_SETS[shuffled_idx]),
                              correct_interaction_count=len(set(SKILL_SETS[best]) & set(truth_set)),
                              correct_random_count=len(set(SKILL_SETS[shuffled_idx]) & set(truth_set))))
        for model, columns in zip(MODELS, chosen):
            weights = solve(slice_stats(total, columns))
            prediction = (evaluation[:, columns] @ weights).reshape(CONTEXTS, SKILLS, INPUT, OUTPUT)
            skill_risk = (np.square(truth - prediction).sum((2, 3)) / 2).mean(0)
            overall, tail = float(skill_risk @ SKILL_MASS), float(skill_risk[4:].mean())
            if thresholds[model] is None and max(overall, tail) <= THRESHOLD:
                thresholds[model] = int(n)
            measures.append(dict(seed=seed, examples=int(n), model=model, overall=overall, tail=tail,
                                 parameters=len(columns) * OUTPUT, tail_training_count=int((s[:n] >= 4).sum())))
    first = [dict(seed=seed, model=model, first_examples=thresholds[model], reached=thresholds[model] is not None)
             for model in MODELS]
    return measures, decisions, first


def aggregate(rows):
    output = []
    rng = np.random.default_rng(941)
    for n in SIZES:
        at_n = [row for row in rows if row["examples"] == n]
        for band in ("overall", "tail"):
            expected = {m: np.array([row[band] for row in at_n if row["model"] == m]) for m in MODELS}
            active = expected["cross_validated"]
            replicates = rng.integers(len(active), size=(3000, len(active)))
            for model, risk in expected.items():
                contrast = active - risk
                lo, hi = np.quantile(contrast[replicates].mean(1), [.025, .975])
                output.append(dict(examples=int(n), metric=band, model=model, median=float(np.median(risk)),
                                   paired_cv_minus_model=float(contrast.mean()), ci_low=float(lo), ci_high=float(hi)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows, choices, attainment = [], [], []
    for seed in range(2400, 2424):
        rows, decisions, first = one_seed(seed)
        all_rows.extend(rows)
        choices.extend(decisions)
        attainment.extend(first)
    write_csv(args.out / "mixed_curves.csv", all_rows)
    write_csv(args.out / "mixed_interaction_choices.csv", choices)
    write_csv(args.out / "mixed_first_attainment.csv", attainment)
    write_csv(args.out / "mixed_paired_intervals.csv", aggregate(all_rows))
    write_csv(args.out / "unknown_rank_one_width.csv", width_replay(np.random.default_rng(1129)))
    summary = {}
    for model in MODELS:
        reached = [row["first_examples"] for row in attainment if row["model"] == model and row["reached"]]
        summary[model] = dict(seeds=24, reached=len(reached), median_first=float(np.median(reached)) if reached else None)
    (args.out / "mixed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
