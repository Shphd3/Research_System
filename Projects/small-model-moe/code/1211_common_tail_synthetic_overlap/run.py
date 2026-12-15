"""Replay the explicitly parameterized Attention experiment."""

import argparse
import csv
import hashlib
import json
import platform
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from audit import run_audits
from model import Attention
from reference import load_config, run as run_reference, zipf


TRACE_FIELDS = [
    "max_risk", "zipf_mean_risk", "cluster90_risk", "pre_step_global_sample_loss",
    "pre_step_sgd_objective", "delta_b_Q", "delta_b_K", "delta_b_V",
    "delta_theta_R_Q", "delta_theta_R_K", "delta_theta_R_V",
    "max_nominal_QK", "min_QK_scale", "n_capped_blocks",
]


class BatchStream:
    """Draw each batch as the exact histogram of iid (i,z,z') examples."""

    def __init__(self, config, pairs, budget):
        self.pairs = pairs
        self.clusters = config["tail_clusters"]
        self.budget = budget
        self.hist = np.empty((budget, len(pairs), self.clusters, 4), dtype=np.uint16)
        self.rngs = [np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, batch])))
                     for batch, seed in pairs]
        self.p = np.repeat(zipf(config) / 4, 4)
        self.filled = 0

    def batch(self, step):
        if step == self.filled:
            end = min(self.budget, step + 512)
            for index, ((batch, _), rng) in enumerate(zip(self.pairs, self.rngs)):
                self.hist[step:end, index] = rng.multinomial(
                    batch, self.p, size=end - step
                ).reshape(-1, self.clusters, 4)
            self.filled = end
        return self.hist[step]

    def archive(self, output, rows):
        for index, (batch, seed) in enumerate(self.pairs):
            used = max(row["steps_observed"] for row in rows if (row["batch"], row["seed"]) == (batch, seed))
            np.savez_compressed(output / f"hist_B{batch}_seed{seed}.npz", counts=self.hist[:used, index])


def tensorboard(output, trace, rows, finite):
    for n, row in enumerate(rows):
        model_run = row["name"]
        if finite:
            model_run += f"_B{row['batch']}_seed{row['seed']}"
        final = row["steps_observed"]
        stride = 100 if final > 100 else 1
        steps = np.unique(np.r_[0, 1, np.arange(stride, final, stride), final])
        writer = SummaryWriter(output / "tensorboard" / model_run)
        for step in steps[steps <= final]:
            row_step = trace[step, n]
            writer.add_scalar("updates/tail_risk_max", row_step[0], step)
            if finite:
                writer.add_scalar("samples/tail_risk_max", row_step[0], step * row["batch"])
                writer.add_scalar("progress/samples_seen", step * row["batch"], step)
            if step:
                writer.add_scalar("updates/train_global_half_mse", row_step[3], step)
                writer.add_scalar("updates/train_total_loss", row_step[4], step)
                writer.add_scalar("updates/parameter_delta_b_l2", np.linalg.norm(row_step[5:8]), step)
        writer.close()


def block_update_norms(x):
    return x[:, :, :2].square().sum(dim=(1, 2)).sqrt(), x[:, :, 2:4].square().sum(dim=(1, 2)).sqrt(), x[:, :, 4].square().sum(dim=1).sqrt()


def training(config, conditions, root, mode, budget=None):
    finite = mode in ("finite", "smoke")
    output = root / mode
    output.mkdir(parents=True, exist_ok=True)
    if budget is None:
        budget = config["step_budget"]
    seeds = config["seeds"] if mode != "smoke" else config["seeds"][:1]
    pairs = [(batch, seed) for batch in config["batch_sizes"] for seed in seeds] if finite else [(None, None)]

    layout = [condition for condition in conditions for _ in pairs]
    stream_id = np.tile(np.arange(len(pairs)), len(conditions))
    model = Attention(config, layout)
    if finite:
        stream = BatchStream(config, pairs, budget)
    else:
        population_weights = model.pi[..., None].expand(-1, -1, 4) / 4
    if mode == "population":
        references = [np.load(root / f"reference_{c.name}.npz")["risk"] for c in conditions]
        reference_last_step = np.array([len(ref) - 1 for ref in references])
        risk_error = np.zeros(len(conditions))

    trace = np.full((budget + 1, len(layout), len(TRACE_FIELDS)), np.nan, dtype=np.float64)
    clip_trace = np.ones((budget, len(layout), model.num_experts), dtype=np.float64)
    active = torch.ones(len(layout), dtype=torch.bool)
    hit_steps = np.zeros(len(layout), dtype=np.int64)
    risks = model.sign_losses(model.scores(model.effective()), model.effective()).mean(dim=-1)
    trace[0, :, :3] = torch.stack((risks.amax(dim=1), risks @ model.p, risks[:, -1]), dim=1).numpy()
    if mode == "population":
        risk_error = np.max(np.abs(risks.numpy() - np.stack([ref[0] for ref in references])), axis=1)

    start = time.perf_counter()
    for step in range(1, budget + 1):
        counts = None
        if finite:
            counts = torch.from_numpy(stream.batch(step - 1)[stream_id].astype(np.float64))
            weights, _ = model.counts_to_weights(counts)
        else:
            weights = population_weights
        risks, loss, sample_loss, clip, nominal, delta_b, delta_r = model.step(weights, active, counts)
        clip_trace[step-1] = clip.numpy()
        capped = clip < 1.0
        cap_count = torch.where(model.is_mixture[:, 0], capped.sum(dim=1), capped[:, 0].long())
        max_risk = risks.amax(dim=1)
        trace[step] = torch.stack((
            max_risk, risks @ model.p, risks[:, -1], sample_loss, loss,
            *block_update_norms(delta_b), *block_update_norms(delta_r),
            nominal.abs().amax(dim=1), clip.amin(dim=1), cap_count,
        ), dim=1).numpy()

        if mode == "population":
            reference_values = np.stack([ref[min(step, len(ref)-1)] for ref in references])
            risk_error = np.maximum(risk_error, np.max(np.abs(risks.numpy() - reference_values), axis=1))

        hits = active & (max_risk <= config["risk_target"])
        hit_steps[hits.numpy()] = step
        active &= torch.logical_not(hits)
        if step % 2500 == 0 or not active.any():
            progress = {"step": step, "completed": int((hit_steps > 0).sum()),
                        "runs": len(layout), "wall_seconds": round(time.perf_counter() - start, 2)}
            (output / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
            print(mode, progress, flush=True)
        if not active.any():
            break

    common_gain = model.common_gains().numpy()
    rows = []
    for n, condition in enumerate(layout):
        achieved = bool(hit_steps[n])
        observed = int(hit_steps[n]) if achieved else step
        batch, seed = pairs[stream_id[n]]
        row = {
            **asdict(condition), "batch": batch, "seed": seed,
            "status": "reached" if achieved else "censored", "steps_observed": observed,
            "first_hit_step": int(hit_steps[n]) if achieved else None,
            "samples": observed * batch if finite else None,
            "reference_exposure_4096": None if finite else observed * config["population_reference_batch"],
            "max_risk_before_stop": float(trace[observed-1, n, 0]),
            "max_risk_at_stop": float(trace[observed, n, 0]),
            "worst_cluster_at_stop": int(risks[n].argmax()) + 1,
            "mean_risk_at_stop": float(trace[observed, n, 1]),
            "cluster90_risk_at_stop": float(trace[observed, n, 2]),
            "max_common_abs_error": float(np.abs(common_gain[n]-1.0).max()),
            "common_half_mse": float(0.5 * ((common_gain[n]-1.0)**2).mean()),
            "capped_updates": int((trace[1:observed+1, n, -1] > 0).sum()),
            "capped_block_updates": int(trace[1:observed+1, n, -1].sum()),
            "max_nominal_QK": float(trace[1:observed+1, n, -3].max()),
            "min_QK_scale": float(trace[1:observed+1, n, -2].min()),
            "first_delta_b_Q": float(trace[1, n, 5]),
            "first_delta_b_K": float(trace[1, n, 6]),
            "first_delta_b_V": float(trace[1, n, 7]),
        }
        if mode == "population":
            row["max_risk_discrepancy_vs_reference"] = float(risk_error[n])
        if finite:
            h = stream.hist[:observed, stream_id[n]]
            cluster_counts = h.sum(axis=-1)
            row["counts_cluster_1_90"] = [int(cluster_counts[:, j].sum()) for j in (0, -1)]
            assert int(cluster_counts.sum()) == row["samples"]
            if condition.model == "M1":
                exp_counts = cluster_counts.reshape(-1, model.num_experts, model.group_size).sum(axis=-1)
                row["expert_total_samples"] = exp_counts.sum(axis=0).tolist()
                row["expert_empty_batches"] = (exp_counts == 0).sum(axis=0).tolist()
                row["expert_empty_events"] = sum(row["expert_empty_batches"])
                row["expert_capped_updates"] = (clip_trace[:observed, n] < 1.0).sum(axis=0).tolist()
        rows.append(row)

    assert all(row["max_common_abs_error"] == 0.0 for row in rows)
    if mode == "population":
        assert np.array_equal(hit_steps, reference_last_step)
        assert float(risk_error.max()) < 1e-10
    wall_seconds = time.perf_counter() - start
    print(mode, "training finished, saving evidence", round(wall_seconds, 2), flush=True)
    (output / "summary.json").write_text(json.dumps({"runs": rows, "train_wall_seconds": wall_seconds}, indent=2) + "\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "endpoints.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        output / "trace.npz", fields=TRACE_FIELDS, trace=trace[:step+1],
        QK_block_scale=clip_trace[:step],
    )
    np.savez_compressed(
        output / "end_states.npz", theta_C=model.theta_c.numpy(), theta_R=model.theta_r.numpy(),
        b=model.effective().numpy(), final_risks=risks.numpy(), common_gain=common_gain,
    )
    if finite and mode != "smoke":
        stream.archive(output, rows)
    tensorboard(output, trace, rows, finite)
    print(mode, "evidence saved", flush=True)


def write_manifest(config_path, output, stage, threads):
    files = [*Path(__file__).parent.glob("*.py"), config_path]
    manifest = {
        "stage": stage, "utc_time": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "torch": torch.__version__, "device": "cpu",
        "torch_threads": threads, "dtype": "float64",
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    (output / f"manifest_{stage}.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", default="all", choices=("all", "smoke", "population", "finite"))
    parser.add_argument("--threads", default=1, type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config, conditions = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "smoke"):
        run_audits(config, conditions, args.out)
        training(config, [c for c in conditions if c.name in ("k65", "separated")], args.out, "smoke", budget=5)
    if args.stage in ("all", "population"):
        if not (args.out / "reference_summary.json").exists():
            run_reference(args.config, args.out)
        training(config, conditions, args.out, "population")
    if args.stage in ("all", "finite"):
        training(config, conditions, args.out, "finite")
    write_manifest(args.config, args.out, args.stage, args.threads)


if __name__ == "__main__":
    main()
