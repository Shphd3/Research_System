"""Exact shared-readout reduced-rank regressions under a matched storage budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from conditional_capacity_synthetic import write_csv


INPUT, OUTPUT = 8, 16
SIZES = 2 ** np.arange(7, 14)
COARSE = np.repeat(np.arange(8), [3, 3, 2, 2, 2, 2, 2, 2])
TAIL = COARSE >= 5
MASS = np.where(TAIL, .20 / TAIL.sum(), .80 / (~TAIL).sum())
MAPS = {8: COARSE, 18: np.arange(len(COARSE))}
SPECS = {"wide8": (16, 8), "narrow18": (8, 18), "wide18": (16, 18), "narrow8": (8, 8)}
WORLDS = ("shared_output_with_fine_residual", "distinct_coarse_output_subspaces")
THRESHOLD = .10


def truth_maps(rng):
    """Separate output rank from the number of distinct conditional rules."""
    orthogonal = np.linalg.qr(rng.normal(size=(OUTPUT, OUTPUT)))[0]
    shared_space = orthogonal[:, :8]
    low_rank = np.empty((len(COARSE), INPUT, OUTPUT))
    high_rank = np.empty_like(low_rank)
    for group in range(8):
        conditions = np.flatnonzero(COARSE == group)
        basis = np.linalg.qr(rng.normal(size=(INPUT * 8, 3)))[0]
        angle = np.arange(len(conditions)) * 2 * np.pi / len(conditions)
        simplex = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        small_maps = np.sqrt(.92) * basis[:, 0] + np.sqrt(.08) * (simplex @ basis[:, 1:].T)
        low_rank[conditions] = np.sqrt(OUTPUT) * small_maps.reshape(-1, INPUT, 8) @ shared_space.T
        input_axes = np.linalg.qr(rng.normal(size=(INPUT, 2)))[0]
        output_axes = orthogonal[:, 2 * group:2 * group + 2]
        high_rank[conditions] = np.sqrt(OUTPUT / 2) * (input_axes @ output_axes.T)
    for world in (low_rank, high_rank):
        np.testing.assert_allclose(np.square(world).sum(axis=(1, 2)) / OUTPUT, np.ones(len(COARSE)), atol=1e-12)
    assert np.linalg.matrix_rank(low_rank.reshape(-1, OUTPUT)) == 8
    assert np.linalg.matrix_rank(high_rank.reshape(-1, OUTPUT)) == 16
    return (low_rank, high_rank)


def risk(population_map, fit_maps, mapping):
    cell = np.square(population_map - fit_maps[mapping]).sum(axis=(1, 2)) / OUTPUT
    return float(cell @ MASS), float(cell[TAIL] @ (MASS[TAIL] / MASS[TAIL].sum()))


def projector(scatter, width):
    if width == OUTPUT:
        return np.eye(OUTPUT)
    _, axes = np.linalg.eigh(scatter)
    retained = axes[:, -width:]
    return retained @ retained.T


def population_fit(truth, mapping):
    maps = np.empty((mapping.max() + 1, INPUT, OUTPUT))
    scatter = np.zeros((OUTPUT, OUTPUT))
    for group in range(len(maps)):
        group_mask = mapping == group
        weights = MASS[group_mask]
        maps[group] = np.average(truth[group_mask], axis=0, weights=weights)
        scatter += weights.sum() * (maps[group].T @ maps[group])
    return maps, scatter


def data_fit(x, y, group_ids, groups):
    weights = np.zeros((groups, INPUT, OUTPUT))
    scatter = np.zeros((OUTPUT, OUTPUT))
    for group in range(groups):
        selected = group_ids == group
        if selected.any():
            x_g, y_g = x[selected], y[selected]
            weights[group] = np.linalg.lstsq(x_g, y_g, rcond=1e-10)[0]
            fitted = x_g @ weights[group]
            scatter += fitted.T @ fitted
    return weights, scatter


def count_spec(width, groups):
    return dict(residual_width=width, experts=groups, experts_called=1,
                parameters=width * (OUTPUT + INPUT * groups), linear_mac=width * (OUTPUT + INPUT),
                identifiable_map_dof=width * (OUTPUT + INPUT * groups - width))


def seed_run(seed):
    rng = np.random.default_rng(seed)
    truth_pair = truth_maps(rng)
    count = SIZES[-1]
    condition = rng.choice(len(COARSE), p=MASS, size=count)
    x = rng.normal(size=(count, INPUT))
    eps = rng.normal(scale=.5, size=(count, OUTPUT))
    curves, floors, attainment = [], [], []
    for truth, world in zip(truth_pair, WORLDS):
        population = {groups: population_fit(truth, mapping) for groups, mapping in MAPS.items()}
        for arm, (width, groups) in SPECS.items():
            weights, scatter = population[groups]
            full, tail = risk(truth, weights @ projector(scatter, width), MAPS[groups])
            singular_values = np.linalg.eigvalsh(scatter)[::-1].clip(0)
            floors.append(dict(seed=seed, scenario=world, arm=arm, overall_floor=full, tail_at_overall_floor=tail,
                               rank_of_population_scatter=int((singular_values > 1e-9).sum()),
                               dropped_output_energy=float(singular_values[width:].sum() / OUTPUT)))
        y = np.einsum("ni,nij->nj", x, truth[condition]) + eps
        first = dict.fromkeys(SPECS)
        for n in SIZES:
            fit = {groups: data_fit(x[:n], y[:n], mapping[condition[:n]], groups)
                   for groups, mapping in MAPS.items()}
            for arm, (width, groups) in SPECS.items():
                weights, scatter = fit[groups]
                total, tail = risk(truth, weights @ projector(scatter, width), MAPS[groups])
                curves.append(dict(seed=seed, scenario=world, arm=arm, examples=int(n), overall_risk=total,
                                   tail_risk=tail, tail_samples=int(TAIL[condition[:n]].sum()), **count_spec(width, groups)))
                if max(total, tail) <= THRESHOLD and first[arm] is None:
                    first[arm] = int(n)
        attainment.extend(dict(seed=seed, scenario=world, arm=arm, first_grid_point=point, passed=point is not None)
                           for arm, point in first.items())
    return curves, floors, attainment


def summarization(curves, floors, thresholds):
    rng = np.random.default_rng(12929)
    aggregated, classes = [], {}
    for world in WORLDS:
        summary = {}
        for arm in SPECS:
            population = [row for row in floors if row["scenario"] == world and row["arm"] == arm]
            passed = [row["first_grid_point"] for row in thresholds if row["scenario"] == world
                      and row["arm"] == arm and row["passed"]]
            summary[arm] = dict(total_pass=len(passed), seeds=len(population),
                                floor_overall_mean=float(np.mean([x["overall_floor"] for x in population])),
                                floor_tail_mean=float(np.mean([x["tail_at_overall_floor"] for x in population])),
                                first_grid_counts={str(n): passed.count(n) for n in SIZES},
                                cumulative_pass_by_grid={str(n): int(sum(point <= n for point in passed)) for n in SIZES})
        for n in SIZES:
            selected = [row for row in curves if row["scenario"] == world and row["examples"] == n]
            boot = rng.integers(24, size=(4000, 24))
            for metric in ("overall_risk", "tail_risk"):
                wide = np.array([row[metric] for row in selected if row["arm"] == "wide8"])
                for arm in SPECS:
                    values = np.array([row[metric] for row in selected if row["arm"] == arm])
                    difference = values - wide
                    ci_low, ci_high = np.quantile(difference[boot].mean(axis=1), [.025, .975])
                    aggregated.append(dict(scenario=world, examples=int(n), metric=metric, arm=arm,
                                           median=float(np.median(values)), paired_mean_minus_wide8=float(difference.mean()),
                                           ci_low=float(ci_low), ci_high=float(ci_high)))
        classes[world] = summary
    return aggregated, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    curves, floors, thresholds = [], [], []
    for seed in range(2900, 2924):
        data, population, first = seed_run(seed)
        curves.extend(data)
        floors.extend(population)
        thresholds.extend(first)
    aggregated, classes = summarization(curves, floors, thresholds)
    write_csv(args.out / "curves.csv", curves)
    write_csv(args.out / "population_floors.csv", floors)
    write_csv(args.out / "first_attainment.csv", thresholds)
    write_csv(args.out / "paired_intervals.csv", aggregated)
    metadata = dict(dimensions=dict(input=INPUT, output=OUTPUT), theta=THRESHOLD, noise_sd=.5,
                    conditions_per_coarse_class=np.bincount(COARSE).tolist(), fine_probabilities=MASS.tolist(),
                    tail_total_probability=float(MASS[TAIL].sum()), budgets={key: count_spec(*values) for key, values in SPECS.items()},
                    observation="Each arm gets the same inputs, observed conditions and output noise at every grid point. Only fixed routing and output width differ.",
                    fitting="Stable per-group least squares; apply top d eigenvectors of the accumulated fitted output scatter; learned shared output subspace",
                    comparisons=classes)
    (args.out / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
