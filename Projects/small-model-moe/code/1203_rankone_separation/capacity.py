"""Three linear architectures for an exclusive-block teacher. Run --help for modes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

# Set before importing NumPy, including when invoked from an interactive shell.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_info

K = 10
P = 1.0 / np.arange(1, K + 1)
P /= P.sum()
DENSE = "large_dense"
SMALL = "small_dense"
EXPERT = "expert_block_lr"
UNIFORM = "expert_uniform_lr"
SCALED_ARCHITECTURES = (DENSE, SMALL, EXPERT, UNIFORM)
DEFAULT_OUTPUT = Path("/data/250010109/MoE_Router/experiments/1203_rankone_separation/capacity")


def generate_batch(rng, batch, width, dtype, teacher):
    dim = K * width
    block = rng.choice(K, batch, p=P)
    coords = rng.normal(size=(batch, width)).astype(dtype)
    x = np.zeros((batch, dim), dtype=dtype)
    y = np.zeros_like(x)
    for j in np.unique(block):
        rows = np.flatnonzero(block == j)
        columns = slice(j * width, (j + 1) * width)
        x[rows, columns] = coords[rows]
        if isinstance(teacher, tuple):
            permutation, signs = teacher
            y[rows, columns] = coords[rows][:, permutation[j]] * signs[j]
        else:
            y[rows, columns] = coords[rows] @ teacher[j]
    return x, y


def learning_rates(batch, width):
    # Minimizes each block's one-step expected squared prediction error for N(0,I).
    return batch / ((batch - 1) * P + width + 2)


class Model:
    def __init__(self, name, width, batch, dtype):
        self.name = name
        self.width = width
        dim = width * K
        shape = (K, width, width)
        if name == DENSE:
            shape = (dim, dim)
        elif name == SMALL:
            shape = (width, width)
        self.weights = np.zeros(shape, dtype=dtype)
        self.rates = learning_rates(batch, width)
        if name != EXPERT:
            self.rates.fill(self.rates[0])

    def update(self, x, y):
        """SGD on a global batch mean of the half squared Euclidean output error."""
        batch = len(x)
        width = self.width
        if self.name == DENSE:
            error = x @ self.weights - y
            gradient = x.T @ error
            gradient *= self.rates[0] / batch
            self.weights -= gradient
        elif self.name == SMALL:
            # P reads the first d coordinates and Q writes the prediction to the
            # same slice. Errors on other coordinates have identically zero derivative.
            local = x[:, :width]
            error = local @ self.weights - y[:, :width]
            gradient = local.T @ error
            gradient *= self.rates[0] / batch
            self.weights -= gradient
        else:
            # Ideal dispatch uses the *input*. In this generator the other nine
            # blocks are identically zero and the first active coordinate is nonzero a.s.
            routes = np.argmax(np.abs(x[:, ::width]), axis=1)
            for j in np.unique(routes):
                rows = np.flatnonzero(routes == j)
                columns = slice(j * width, (j + 1) * width)
                local = x[rows, columns]
                error = local @ self.weights[j] - y[rows, columns]
                gradient = local.T @ error
                gradient *= self.rates[j] / batch
                self.weights[j] -= gradient

    def population_risk(self, teacher):
        width = self.width
        risk = np.ones(K)
        for j in range(K):
            columns = slice(j * width, (j + 1) * width)
            if self.name == SMALL and j != 0:
                continue
            if self.name == DENSE:
                error = self.weights[columns].copy()
                error[:, columns] -= teacher[j]  # includes every off-block weight
            else:
                local = self.weights if self.name == SMALL else self.weights[j]
                error = local - teacher[j]
            risk[j] = np.square(error).sum() / width
        return float(P @ risk)


def fingerprint():
    return {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "machine": platform.node(),
        "uname": platform.platform(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "numpy_version": np.__version__,
        "blas": threadpool_info(),
    }


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2) + "\n")


def scaled(output):
    width, batch, steps, threshold = 8, 64, 128, 0.1
    seeds = list(range(701, 709))
    summary = []
    history = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # QR gives an orthogonal map on every block. Only the generator and exact
        # evaluator access it. The models initialize all trainable weights to zero.
        teacher = np.array([np.linalg.qr(rng.normal(size=(width, width)))[0] for _ in range(K)])
        models = {name: Model(name, width, batch, np.float64) for name in SCALED_ARCHITECTURES}
        first = {}
        maximum_matched_gap = 0.0
        for step in range(steps + 1):
            risks = {name: model.population_risk(teacher) for name, model in models.items()}
            history.append({"seed": seed, "step": step, **risks})
            for name, risk in risks.items():
                if risk <= threshold:
                    first.setdefault(name, step)
            maximum_matched_gap = max(maximum_matched_gap, abs(risks[DENSE] - risks[UNIFORM]))
            if step < steps:
                x, y = generate_batch(rng, batch, width, np.float64, teacher)
                for model in models.values():
                    model.update(x, y)
        summary.append({"seed": seed, "first_step": {k: first.get(k) for k in models},
                        "terminal": risks, "maximum_dense_uniform_risk_gap": maximum_matched_gap})
    with (output / "scaled_curve.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    assert max(r["maximum_dense_uniform_risk_gap"] for r in summary) < 1e-12
    assert all(r["first_step"][SMALL] is None for r in summary)
    write_json(output / "scaled.json", {
        **fingerprint(), "K": K, "d": width, "D": width*K, "batch": batch, "steps": steps,
        "seed_set": seeds, "threshold": threshold, "probabilities": P.tolist(),
        "analytic_small_floor": 1 - P[0], "block_learning_rates": learning_rates(batch, width).tolist(),
        "loss_for_reporting": "E||prediction-target||^2 / d; zero-init value 1",
        "global_learning_rate_rule": "MSE-optimal for most frequent block",
        "runs": summary,
    })


def micro_one(output, name, cpu):
    # One fresh process per model. Data generation and allocation occur outside
    # the timers; first-touch, allocator and GEMM effects are warmed before timing.
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    width, batch, warm, repeats = 1000, 16, 2, 7
    rng = np.random.default_rng(709)
    teacher = (np.array([rng.permutation(width) for _ in range(K)]),
               rng.choice(np.array([-1., 1.], dtype=np.float32), size=(K, width)))
    batches = [generate_batch(rng, batch, width, np.float32, teacher) for _ in range(warm + repeats)]
    model = Model(name, width, batch, np.float32)
    durations = []
    for i, (x, y) in enumerate(batches):
        start = time.perf_counter_ns()
        model.update(x, y)
        elapsed = (time.perf_counter_ns() - start) / 1e9
        if i >= warm:
            durations.append(elapsed)
    result = {
        **fingerprint(), "name": name, "K": K, "d": width, "D": width*K,
        "seed": 709, "batch": batch, "warmup_steps": warm, "timed_steps": repeats,
        "trainable_parameters": model.weights.size, "weight_bytes": model.weights.nbytes,
        "kernel_train_MACs_per_sample": 2 * (K * width if name == DENSE else width) ** 2,
        "seconds_per_step": durations, "median_seconds": float(np.median(durations)),
        "rss_high_water_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "observed_examples_per_second": batch / float(np.median(durations)),
        "weights_finite": bool(np.isfinite(model.weights.ravel()[::width]).all()),
    }
    write_json(output / (name + "_width1000.json"), result)



def threshold_prediction(width, batch, threshold=0.1):
    # E[R(t)] = sum_j p_j rho_j(eta)^t for the noiseless exclusive-block generator.
    # Convexity in a scalar eta follows from nonnegative convex rho_j and t >= 1.
    a = P * ((batch - 1) * P + width + 2) / batch
    local = P / a
    cap = 2 * local.min()

    def optimum(t):
        lo, hi = 0.0, cap
        for _ in range(70):
            lr = (lo + hi) / 2
            rho = 1 - 2 * P * lr + a * lr**2
            derivative = P @ ((a * lr - P) * rho**(t-1))
            if derivative < 0:
                lo = lr
            else:
                hi = lr
        return (lo + hi) / 2

    def risk(t, rates):
        rho = 1 - 2 * P * rates + a * rates**2
        return float(P @ rho**t)

    records = {}
    rules = {"optimal_stable_uniform": optimum,
             "head_optimal_uniform": lambda t: local[0],
             "block_optimal": lambda t: local}
    for name, schedule in rules.items():
        lo, hi = 0, 1
        while risk(hi, schedule(hi)) > threshold:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if risk(mid, schedule(mid)) > threshold:
                lo = mid
            else:
                hi = mid
        selected = schedule(hi)
        records[name] = {
            "steps_to_expected_risk_threshold": hi, "examples": hi * batch,
            "rates_at_first_expected_crossing": np.asarray(selected).tolist(),
            "expected_risk_at_crossing": risk(hi, selected),
            "expected_risk_previous_step_same_rates": risk(hi-1, selected),
            "lowest_expected_risk_previous_step_within_rule": risk(hi-1, schedule(hi-1)),
        }
    return {"d": width, "D": K*width, "B": batch, "threshold": threshold,
            "uniform_mean_square_stability_upper_bound": cap, "rules": records}


def supplemental(output):
    predictions = [threshold_prediction(8, 64), threshold_prediction(1000, 16),
                   threshold_prediction(1000, 64)]
    rule = predictions[0]["rules"]["optimal_stable_uniform"]
    eta = rule["rates_at_first_expected_crossing"]
    original = json.loads((output / "scaled.json").read_text())
    first_steps, risks = [], []
    for seed in original["seed_set"]:
        rng = np.random.default_rng(seed)
        width, batch = original["d"], original["batch"]
        teacher = np.array([np.linalg.qr(rng.normal(size=(width, width)))[0] for _ in range(K)])
        model = Model(DENSE, width, batch, np.float64)
        model.rates.fill(eta)
        risk_path = []
        for step in range(original["steps"] + 1):
            risk_path.append(model.population_risk(teacher))
            if step < original["steps"]:
                x, y = generate_batch(rng, batch, width, np.float64, teacher)
                model.update(x, y)
        first_steps.append(next((t for t, r in enumerate(risk_path)
                                 if r <= original["threshold"]), None))
        risks.append(risk_path)
    with (output / "tuned_global_curve.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "step", "tuned_global_dense_risk"])
        for seed, risk_path in zip(original["seed_set"], risks):
            writer.writerows((seed, i, r) for i, r in enumerate(risk_path))
    write_json(output / "supplemental.json", {
        **fingerprint(), "baseline_source_sha256": original["script_sha256"],
        "selection": "Analytic scalar minimizing expected population MSE at the earliest feasible step, over all stable positive scalar learning rates; zero training draws used for selection.",
        "crossing_definition": "Analytic threshold is first time expected risk crosses; observed threshold computed separately per paired seed.",
        "predictions": predictions, "observed_scaled_tuned_dense": {
            "seeds": original["seed_set"], "eta": eta, "first_step": first_steps,
            "first_example": [original["batch"] * t if t is not None else None for t in first_steps],
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scaled", "micro", "micro-one", "supplemental"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--name", choices=(DENSE, SMALL, EXPERT))
    parser.add_argument("--cpu", type=int, help="pin each microbenchmark to this one allowed CPU")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "scaled":
        scaled(args.output)
    elif args.mode == "supplemental":
        supplemental(args.output)
    elif args.mode == "micro-one":
        if args.name is None:
            parser.error("micro-one requires --name")
        micro_one(args.output, args.name, args.cpu)
    else:
        for name in (SMALL, EXPERT, DENSE):
            command = [sys.executable, __file__, "micro-one", "--output", str(args.output), "--name", name]
            if args.cpu is not None:
                command += ["--cpu", str(args.cpu)]
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
