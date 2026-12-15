"""Independent numerical reference, adapted from the E01 handoff appendix."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Condition:
    name: str
    model: str
    A: float
    kappa: float


def load_config(path: Path) -> tuple[dict, list[Condition]]:
    config = json.loads(path.read_text())
    conditions = [Condition(**fields) for fields in config.pop("conditions")]
    config["g0"] = float(Fraction(config["reference_gradient"]))
    return config, conditions


def zipf(config: dict) -> np.ndarray:
    ranks = np.arange(1, config["tail_clusters"] + 1, dtype=np.float64)
    mass = ranks ** -config["zipf_exponent"]
    return mass / mass.sum()


def population_reference(config: dict, condition: Condition) -> tuple[dict, dict]:
    num_clusters = config["tail_clusters"]
    ranks = np.arange(1, num_clusters + 1, dtype=np.float64)
    if condition.model == "M1":
        group_size = config["clusters_per_expert"]
        first_ranks = np.repeat(ranks[::group_size], group_size)
        rho = (first_ranks / ranks).reshape(-1, group_size)
    else:
        rho = (1.0 / ranks).reshape(1, -1)
    lam = 1.0 - condition.kappa
    gamma, g0, temp = config["gamma"], config["g0"], config["temperature"]

    U, Z, v = np.ones((3, *rho.shape))
    risks = np.empty((config["step_budget"] + 1, num_clusters))
    caps = np.zeros(rho.shape[0], dtype=np.int64)
    for step in range(config["step_budget"] + 1):
        a = 1.0 / (1.0 + np.exp(condition.A - (U - Z) / (2 * temp)))
        H = a**2 + (1.0 - a)**2
        risk = 0.5 * ((a * v - 1.0)**2 + ((1.0 - a) * v)**2)
        risks[step] = risk.ravel()
        achieved = risk.max() <= config["risk_target"]
        if achieved or step == config["step_budget"]:
            break
        delta = v * (1.0 - (2.0 * a - 1.0) * v) * a * (1.0 - a)
        nominal = gamma * rho * delta / g0
        max_nominal = np.max(np.abs(nominal), axis=1, keepdims=True)
        caps += (max_nominal[:, 0] > gamma)
        scale = gamma / np.maximum(gamma, max_nominal)
        s = lam * scale * nominal
        U, Z, v = U * (1.0 + s)**2, Z * (1.0 - s)**2, v + lam * gamma * rho * (a - H*v)

    observed = risks[:step + 1]
    status = "reached" if achieved else "censored"
    result = {
        **asdict(condition), "status": status, "steps_observed": step,
        "first_hit_step": step if achieved else None,
        "reference_exposure_4096": step * config["population_reference_batch"],
        "max_risk_before_stop": float(observed[-2].max()),
        "max_risk_at_stop": float(observed[-1].max()),
        "last_cluster_risk_at_stop": float(observed[-1, -1]),
        "worst_cluster_at_stop": int(observed[-1].argmax() + 1),
        "cap_counts": caps.tolist(),
        "first_attention_weight": float(1.0 / (1.0 + np.exp(condition.A))),
    }
    states = {"risk": observed, "U": U.ravel(), "Z": Z.ravel(), "v": v.ravel(), "a": a.ravel()}
    return result, states


def run(config_path: Path, output: Path) -> None:
    config, conditions = load_config(config_path)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for condition in conditions:
        result, states = population_reference(config, condition)
        np.savez(output / f"reference_{condition.name}.npz", **states)
        results.append(result)
        print(condition.name, result["first_hit_step"], result["max_risk_at_stop"], flush=True)

    # Re-evaluate the E01 full-precision input only to check the rounding explanation.
    unrounded = Condition("e01_unrounded_input", "D10", -0.015940383907824675, 0.65)
    rounding, _ = population_reference(config, unrounded)
    (output / "reference_summary.json").write_text(json.dumps(
        {"conditions": results, "rounding_check_only": rounding}, indent=2) + "\n")
    with (output / "reference_endpoints.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.out)
