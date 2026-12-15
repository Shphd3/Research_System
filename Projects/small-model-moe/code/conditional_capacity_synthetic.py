"""Paired Gaussian regression for reusable and context-specific prediction rules."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SIZES = np.array([32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
CONTEXTS = 4
SKILLS = 8
INPUT = OUTPUT = 4
SKILL_MASS = np.array([.20] * 4 + [.05] * 4)
NOISE = .5
THRESHOLD = .10
WORLDS = ("reusable", "context_interaction")
ARMS = ("shared_additive", "private_cell", "frequency_shuffle", "dense_equivalent")


def write_csv(path, rows):
    with path.open("w", newline="") as destination:
        output = csv.DictWriter(destination, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def truths(rng):
    width = INPUT * OUTPUT
    context = np.linalg.qr(rng.normal(size=(width, CONTEXTS)))[0].T
    skill = rng.normal(size=(SKILLS, width))
    skill -= (skill @ context.T) @ context
    skill /= np.linalg.norm(skill, axis=1, keepdims=True)
    signs = np.column_stack([rng.permutation([-1, -1, 1, 1]) for _ in range(SKILLS)])
    reusable = context[:, None, :] + skill[None, :, :]
    interaction = context[:, None, :] + signs[..., None] * skill[None, :, :]
    result = [world.reshape(CONTEXTS, SKILLS, INPUT, OUTPUT) for world in (reusable, interaction)]
    for world in result:
        np.testing.assert_allclose(np.square(world).sum(axis=(2, 3)), 2)
    return result


def shuffled_skills(rng):
    # Every parent permutes within each frequency band, preserving capacity and traffic in expectation.
    while True:
        mapping = np.array([np.r_[rng.permutation(4), rng.permutation(4) + 4] for _ in range(CONTEXTS)])
        if np.unique(mapping, axis=0).shape[0] == CONTEXTS:
            return mapping


def design(context, skill, z, arm, mapping):
    if arm == "private_cell":
        onehot = np.eye(CONTEXTS * SKILLS)[context * SKILLS + skill]
    else:
        selected = mapping[context, skill] if arm == "frequency_shuffle" else skill
        onehot = np.column_stack((np.eye(CONTEXTS)[context], np.eye(SKILLS)[selected]))
    return (onehot[..., None] * z[:, None, :]).reshape(len(z), -1)


def predicted_maps(weights, arm, mapping):
    context = np.repeat(np.arange(CONTEXTS), SKILLS * INPUT)
    skill = np.tile(np.repeat(np.arange(SKILLS), INPUT), CONTEXTS)
    features = np.tile(np.eye(INPUT), (CONTEXTS * SKILLS, 1))
    response = design(context, skill, features, arm, mapping) @ weights
    return response.reshape(CONTEXTS, SKILLS, INPUT, OUTPUT)


def run_seed(seed):
    rng = np.random.default_rng(seed)
    world_maps = truths(rng)
    count = SIZES[-1]
    context = rng.integers(CONTEXTS, size=count)
    skill = rng.choice(SKILLS, size=count, p=SKILL_MASS)
    z = rng.normal(size=(count, INPUT))
    noise = rng.normal(scale=NOISE, size=(count, OUTPUT))
    mapping = shuffled_skills(rng)
    designs = {arm: design(context, skill, z, arm, mapping) for arm in ARMS}
    rows, attainment = [], []
    for world_name, truth in zip(WORLDS, world_maps):
        targets = np.einsum("ni,nij->nj", z, truth[context, skill]) + noise
        threshold_hit = {arm: None for arm in ARMS}
        for n in SIZES:
            at_budget = []
            for arm in ARMS:
                x = designs[arm][:n]
                weights, _, rank, _ = np.linalg.lstsq(x, targets[:n], rcond=None)
                prediction = predicted_maps(weights, arm, mapping)
                normalized_excess = np.square(prediction - truth).sum(axis=(2, 3)) / 2
                skill_error = normalized_excess.mean(axis=0)
                overall = float(skill_error @ SKILL_MASS)
                tail = float(skill_error[4:].mean())
                if threshold_hit[arm] is None and max(overall, tail) <= THRESHOLD:
                    threshold_hit[arm] = int(n)
                at_budget.append(dict(seed=seed, world=world_name, arm=arm, examples=int(n),
                                      overall=overall, tail=tail, design_rank=rank,
                                      parameters=int(x.shape[1] * OUTPUT), tail_training_count=int((skill[:n] >= 4).sum())))
            np.testing.assert_allclose([at_budget[0]["overall"], at_budget[0]["tail"]],
                                       [at_budget[-1]["overall"], at_budget[-1]["tail"]], atol=1e-12)
            rows.extend(at_budget)
        attainment.extend(dict(seed=seed, world=world_name, arm=arm, first_examples=threshold_hit[arm],
                               reached=threshold_hit[arm] is not None) for arm in ARMS)
    return rows, attainment


def intervals(rows):
    rng = np.random.default_rng(701)
    output = []
    for world in WORLDS:
        for n in SIZES:
            selections = {arm: [row for row in rows if row["world"] == world and row["examples"] == n
                                and row["arm"] == arm] for arm in ARMS}
            seeds = [row["seed"] for row in selections[ARMS[0]]]
            draws = rng.integers(len(seeds), size=(4000, len(seeds)))
            for arm, selected in selections.items():
                assert [row["seed"] for row in selected] == seeds
                for group in ("overall", "tail"):
                    scores = np.array([row[group] for row in selected])
                    shared = np.array([row[group] for row in selections[ARMS[0]]])
                    difference = scores - shared
                    lo, hi = np.quantile(difference[draws].mean(axis=1), [.025, .975])
                    output.append(dict(world=world, arm=arm, examples=int(n), group=group,
                                       median=float(np.median(scores)), mean=float(scores.mean()),
                                       difference_vs_shared=float(difference.mean()), low=float(lo), high=float(hi),
                                       seeds=len(seeds)))
    return output


def known_context_check(rng):
    rows = []
    for n in (12, 24, 48, 96):
        repetitions = 12000
        x = rng.normal(size=(repetitions, n, INPUT))
        epsilon = rng.normal(scale=NOISE, size=(repetitions, n))
        gram = x.transpose(0, 2, 1) @ x
        cross = x.transpose(0, 2, 1) @ epsilon[..., None]
        errors = np.square(np.linalg.solve(gram, cross)).sum(axis=(1, 2))
        expected = NOISE**2 * INPUT / (n - INPUT - 1)
        se = errors.std(ddof=1) / np.sqrt(repetitions)
        rows.append(dict(examples_per_fit=n, observed=float(errors.mean()), theoretical=expected,
                         monte_carlo_se=float(se), trials=repetitions))
    return rows


def width_exchange_and_routing(rng):
    width = CONTEXTS * INPUT
    maps = np.eye(width).reshape(CONTEXTS, INPUT, width)

    def residual(rank):
        _, _, right = np.linalg.svd(maps.reshape(width, width), full_matrices=False)
        basis = right[:rank]
        return float(np.square(maps - (maps @ basis.T) @ basis).sum() / (CONTEXTS * INPUT))

    condition_exact = np.stack([m @ np.linalg.pinv(m) @ m for m in maps])
    condition_narrow = np.square(maps - condition_exact).sum() / (CONTEXTS * INPUT)
    skill_map = truths(rng)[0]
    errors = np.square(skill_map[:, :, None] - skill_map[:, None, :]).sum((3, 4)).mean(0) / 2
    confusion_set = (np.arange(SKILLS)[:, None] // 4 == np.arange(SKILLS)[None, :] // 4) & ~np.eye(SKILLS, dtype=bool)
    wrong = (errors * confusion_set).sum(axis=1) / 3
    noise = [dict(incorrect_skill_probability=p, overall_excess=float(p * (wrong @ SKILL_MASS)),
                  tail_excess=float(p * wrong[4:].mean())) for p in (0, .05, .15, .25)]
    return dict(shared_rank_4=residual(INPUT), shared_rank_16=residual(width),
                per_context_rank_4=float(condition_narrow),
                per_context_then_shared_rank_4_lower_bound=residual(INPUT),
                output_dimension=width, known_skill_confusion=noise)


def plot(rows, output):
    labels = {"shared_additive": "Shared additive", "private_cell": "Private cell", "frequency_shuffle": "Frequency shuffle"}
    colors = {"shared_additive": "#157d69", "private_cell": "#a95532", "frequency_shuffle": "#566ca1"}
    fig, panels = plt.subplots(2, 2, figsize=(9, 6.7), layout="constrained", sharex=True, sharey=True)
    for i, world in enumerate(WORLDS):
        for j, group in enumerate(("overall", "tail")):
            ax = panels[i, j]
            for arm in labels:
                shown = [r for r in rows if (r["world"], r["group"], r["arm"]) == (world, group, arm)]
                ax.loglog([r["examples"] for r in shown], [r["median"] for r in shown], "o-",
                          label=labels[arm], color=colors[arm], markersize=3)
            ax.axhline(THRESHOLD, color="#777777", linestyle="--", linewidth=.9)
            ax.set_title(f"{'Reusable truth' if i == 0 else 'Context interaction'} · {group}")
            ax.grid(alpha=.18)
            if i == 1:
                ax.set_xlabel("Training examples")
            if j == 0:
                ax.set_ylabel("Normalized excess MSE")
    panels[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    rows, first = [], []
    for seed in range(2400, 2424):
        measures, attainment = run_seed(seed)
        rows.extend(measures)
        first.extend(attainment)
    paired = intervals(rows)
    write_csv(root / "per_seed_curves.csv", rows)
    write_csv(root / "paired_intervals.csv", paired)
    write_csv(root / "first_attainment.csv", first)
    rng = np.random.default_rng(43)
    known = known_context_check(rng)
    width = width_exchange_and_routing(rng)
    write_csv(root / "known_context_ols.csv", known)
    (root / "width_exchange.json").write_text(json.dumps(width, indent=2) + "\n")
    plot(paired, root / "synthetic_curves.png")
    summary = {}
    for world in WORLDS:
        summary[world] = {}
        for arm in ARMS:
            reached = [r["first_examples"] for r in first if (r["world"], r["arm"]) == (world, arm) and r["reached"]]
            summary[world][arm] = dict(reached=len(reached), seeds=24, median_first=float(np.median(reached)) if reached else None)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
