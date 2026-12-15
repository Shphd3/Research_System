"""Learning-rate sweep on the unchanged E02 synthetic Attention model."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).resolve().parent
E02 = HERE.parent / "1211_common_tail_synthetic_overlap"
sys.path.insert(0, str(E02))
from model import Attention, DTYPE
from reference import Condition, load_config
from run import BatchStream, block_update_norms


FIELDS = ("risk_max", "sample_half_mse", "optimizer_objective", "delta_Q", "delta_K",
          "delta_V", "capped", "QK_scale_min")


def read_settings():
    config = json.loads((HERE / "config.json").read_text())
    base, existing = load_config(E02 / "config.json")
    separated = next(c for c in existing if c.model == "M1")
    variants = [
        Condition(f"d10_k{int(100*k):02d}", "D10", config["shared_A"], k)
        for k in config["shared_kappa"]
    ] + [Condition("m1", separated.model, separated.A, separated.kappa)]
    return config, base, variants


def scan_hash():
    paths = [HERE/"scan.py", HERE/"config.json", *(E02/name for name in (
        "config.json", "model.py", "run.py", "reference.py"))
    ]
    return {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def build_trials(base, variants, multipliers):
    condition_list = [condition for condition in variants for _ in multipliers]
    model = Attention(base, condition_list)
    mult = torch.tensor(multipliers * len(variants), dtype=DTYPE)[:, None]
    model.eta_qk *= mult
    model.eta_v *= mult
    return model, list(zip(condition_list, multipliers * len(variants)))


def adam_moments(first, second, clock, grad, mask, beta1, beta2, eps):
    first = torch.where(mask, beta1*first + (1-beta1)*grad, first)
    second = torch.where(mask, beta2*second + (1-beta2)*grad.square(), second)
    t = clock.clamp_min(1).to(DTYPE)
    first_hat = first / (1-beta1**t)
    second_hat = second / (1-beta2**t)
    direction = torch.where(mask, first_hat / (second_hat.sqrt() + eps), 0.0)
    return first, second, direction


class AdamStep:
    def __init__(self, model, parameters):
        self.model = model
        self.parameters = parameters
        self.first = torch.zeros_like(model.theta_r)
        self.second = torch.zeros_like(model.theta_r)
        self.clock = torch.zeros((len(model.A), model.num_experts), dtype=torch.long)

    def __call__(self, weights, active, counts, expert_counts):
        model = self.model
        theta = model.theta_r.detach().requires_grad_()
        before = model.effective(theta_r=theta)
        losses = model.sign_losses(model.scores(before), before)
        objectives = (losses * weights).sum(dim=(-2, -1))
        grad, = torch.autograd.grad(objectives.sum(), theta)
        with torch.no_grad():
            awake = active[:, None].expand(-1, model.num_experts)
            if expert_counts is not None:
                awake = awake & (~model.is_mixture | (expert_counts > 0))
            self.clock += awake
            mask = awake.repeat_interleave(model.group_size, dim=1)[..., None]
            clock = self.clock.repeat_interleave(model.group_size, dim=1)[..., None]
            self.first, self.second, direction = adam_moments(
                self.first, self.second, clock, grad, mask, **self.parameters
            )
            dqk = model.eta_qk[..., None] * direction[..., :4]
            dv = model.eta_v * direction[..., 4]
            # Express the proposal in the same pre-projection units as the
            # E02 SGD cap. The scale acts on the complete QK parameter block.
            lam_root = model.tail_share[..., 0]
            q_ratio = dqk[..., :2].norm(dim=-1) / (lam_root*before[..., 2:4].norm(dim=-1)).clamp_min(1e-30)
            k_ratio = dqk[..., 2:4].norm(dim=-1) / (lam_root*before[..., :2].norm(dim=-1)).clamp_min(1e-30)
            nominal = torch.maximum(q_ratio, k_ratio)
            maxima = nominal.view(-1, model.num_experts, model.group_size).amax(dim=2)
            maxima = torch.where(model.is_mixture, maxima, maxima.amax(dim=1, keepdim=True))
            clip = model.gamma / maxima.clamp_min(model.gamma)
            dqk *= clip.repeat_interleave(model.group_size, dim=1)[..., None]
            model.theta_r = theta - torch.cat((dqk, dv[..., None]), dim=-1)
            after = model.effective()
            risk = model.sign_losses(model.scores(after), after).mean(dim=-1)
            if counts is None:
                sample_loss = losses.mean(dim=-1) @ model.p
            else:
                sample_loss = (losses*counts).sum(dim=(-2,-1)) / counts.sum(dim=(-2,-1))
            return risk, objectives.detach(), sample_loss, clip, after - before


def write_events(path, rows, trace):
    writer = SummaryWriter(str(path))
    for j, row in enumerate(rows):
        name = f"{row['model']}/{row['optimizer']}/x{row['multiplier']:02d}"
        t = row["observed_steps"]
        for step in sorted({0, 1, t, *range(128, t+1, 128)}) if t >= 1 else (0,):
            vals = trace[step, j]
            if np.isfinite(vals[0]):
                writer.add_scalar(f"{name}/updates/risk_max", vals[0], step)
                if row["batch"] is not None:
                    writer.add_scalar(f"{name}/samples/risk_max", vals[0], step*row["batch"])
                    writer.add_scalar(f"{name}/progress/samples_seen", step*row["batch"], step)
            if step and np.isfinite(vals[1:6]).all():
                for col, tag in [(1, "train_global_half_mse"), (2, "optimizer_objective"),
                                 (3, "delta_Q"), (4, "delta_K"), (5, "delta_V")]:
                    writer.add_scalar(f"{name}/updates/{tag}", vals[col], step)
    writer.close()


def run_shard(root, batch, seed, optimizer, smoke=False):
    torch.set_num_threads(1)
    config, base, variants = read_settings()
    multipliers = config["multipliers"] if not smoke else [1, 32]
    label = "population" if batch is None else f"B{batch:04d}_s{seed}"
    path = root / label / optimizer.lower()
    path.mkdir(parents=True, exist_ok=True)
    resultfile = path / "result.json"
    hashes = scan_hash()
    if resultfile.exists():
        existing = json.loads(resultfile.read_text())
        if existing["hashes"] == hashes and existing["smoke"] == smoke:
            return label, optimizer, existing["n_finished"], existing["n_trials"]

    budget = 12 if smoke else config["max_steps"]
    model, trials = build_trials(base, variants, multipliers)
    n = len(trials)
    if batch is not None:
        stream = BatchStream(base, [(batch, seed)], budget)
    else:
        population_weights = model.pi[..., None].expand(-1, -1, 4) / 4.0

    adam = AdamStep(model, config["adam"]) if optimizer == "Adam" else None
    init_theta = model.theta_r.clone()
    trace = np.full((budget+1, n, len(FIELDS)), np.nan, dtype=np.float64)
    b0 = model.effective()
    trace[0, :, 0] = model.sign_losses(model.scores(b0), b0).mean(dim=-1).amax(dim=1).numpy()
    active = torch.ones(n, dtype=torch.bool)
    first = np.full(n, -1, dtype=int)
    certified = np.full(n, -1, dtype=int)
    diverged = np.full(n, -1, dtype=int)
    streak = np.zeros(n, dtype=int)
    checkpoints = {"init": b0[0].numpy()} if batch is None and optimizer == "SGD" else None
    snapshot_receipts = {}
    for step in range(1, budget+1):
        if batch is not None:
            counts = torch.from_numpy(stream.batch(step-1)[0].astype(np.float64))
            counts = counts[None].expand(n, -1, -1)
            weights, expert_counts = model.counts_to_weights(counts)
        else:
            counts, expert_counts = None, None
            weights = population_weights

        if adam is None:
            risks, objectives, avg_loss, clip, _, displacement, _ = model.step(weights, active, counts)
        else:
            risks, objectives, avg_loss, clip, displacement = adam(weights, active, counts, expert_counts)

        risk_max = risks.amax(dim=1)
        working = active.numpy().copy()
        values = torch.stack((
            risk_max, avg_loss, objectives, *block_update_norms(displacement),
            (clip < 1).any(dim=1).to(DTYPE), clip.amin(dim=1)
        ), dim=1).numpy()
        trace[step, working] = values[working]
        risk_step = values[:, 0]
        if checkpoints is not None:
            for level in config["snr_risk_levels"]:
                name = f"risk_{level:g}"
                if name not in checkpoints and risk_step[0] <= level:
                    checkpoints[name] = model.effective()[0].numpy()
                    snapshot_receipts[name] = {"step": step, "max_risk": float(risk_step[0])}

        # Continue through 128 consecutive threshold checks to reject a
        # favorable one-batch crossing at an otherwise unstable rate.
        bad = working & ((risk_step > config["divergence_risk"]) | ~np.isfinite(risk_step))
        good = working & (risk_step <= base["risk_target"])
        first[good & (first < 0)] = step
        streak = np.where(good, streak + 1, 0)
        done = working & (streak == config["stability_window"])
        certified[done] = step
        diverged[bad] = step
        active &= ~torch.from_numpy(bad | done)
        if bad.any():
            idx = torch.from_numpy(bad)
            model.theta_r[idx] = init_theta[idx]
        if not active.any():
            break

    run_rows = []
    assert torch.equal(model.common_gains(), torch.ones_like(model.common_gains()))
    for j, (cond, mult) in enumerate(trials):
        end = int(max(certified[j], diverged[j])) if not active[j] else step
        stable_hit = int(certified[j] - config["stability_window"] + 1) if certified[j] >= 0 else None
        stopping = "stable" if certified[j] >= 0 else "diverged" if diverged[j] >= 0 else "budget"
        observed = trace[1:end+1, j]
        first_part = observed[:128]
        norms = first_part[:, 3:6]
        norms = norms[np.isfinite(norms).all(axis=1)]
        rms = np.sqrt((norms**2).mean(axis=0)).tolist() if len(norms) else None
        rate_qk = model.eta_qk[j].reshape(-1, model.group_size)[:, 0].tolist()
        rate_v = model.eta_v[j].reshape(-1, model.group_size)[:, 0].tolist()
        reported_risk = float(trace[end, j, 0])
        run_rows.append({
            "model": cond.name, "A": cond.A, "kappa": cond.kappa, "batch": batch, "seed": seed,
            "optimizer": optimizer, "multiplier": mult, "status": stopping, "observed_steps": end,
            "first_hit": int(first[j]) if first[j] >= 0 else None, "stable_start": stable_hit,
            "stable_end": int(certified[j]) if certified[j] >= 0 else None,
            "stable_start_samples": stable_hit*batch if stable_hit is not None and batch is not None else None,
            "observed_samples": end*batch if batch is not None else None,
            "risk_at_end": reported_risk if np.isfinite(reported_risk) else None,
            "capped_update_fraction": float(observed[:, 6].mean()),
            "delta_QKV_step1": [float(x) if np.isfinite(x) else None for x in trace[1, j, 3:6]],
            "delta_QKV_rms_first128": rms, "delta_RMS_steps": len(norms),
            "nominal_QK_lr": rate_qk if cond.model == "M1" else rate_qk[:1],
            "nominal_V_lr": rate_v if cond.model == "M1" else rate_v[:1],
            "common_max_error": 0.0,
        })

    np.savez_compressed(path/"trace.npz", trace=trace[:step+1], fields=FIELDS)
    if batch is not None and optimizer == "SGD":
        np.savez_compressed(path/"sample_counts.npz", counts=stream.hist[:step, 0])
    if checkpoints is not None:
        np.savez(path/"snr_states.npz", **checkpoints)
        (path/"snr_state_receipts.json").write_text(json.dumps(snapshot_receipts, indent=2)+"\n")

    write_events(path/"tensorboard", run_rows, trace)
    result = {
        "hashes": hashes, "smoke": smoke, "batch": batch, "seed": seed, "optimizer": optimizer,
        "n_trials": n, "n_finished": sum(r["status"] == "stable" for r in run_rows), "rows": run_rows,
    }
    temp = path/"result.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    temp.replace(resultfile)
    return label, optimizer, result["n_finished"], n


def check_implementation(root, previous):
    config, base, variants = read_settings()
    for batch in (64, 4096):
        seed = base["seeds"][0]
        archive = previous/"finite"/f"hist_B{batch}_seed{seed}.npz"
        with np.load(archive) as saved:
            stream = BatchStream(base, [(batch, seed)], 512)
            assert np.array_equal(stream.batch(0)[0], saved["counts"][0])
            assert np.array_equal(stream.batch(1)[0], saved["counts"][1])
    params = config["adam"]
    a = torch.nn.Parameter(torch.tensor([0.3, -0.4], dtype=DTYPE))
    opt = torch.optim.Adam([a], lr=0.01, betas=(params["beta1"], params["beta2"]), eps=params["eps"])
    ours, first, second = a.detach().clone(), torch.zeros_like(a), torch.zeros_like(a)
    for t, grad in enumerate([[0.2,-0.7],[-0.13,0.03],[0.09,1.3]], 1):
        g = torch.tensor(grad, dtype=DTYPE)
        a.grad = g
        opt.step()
        first, second, d = adam_moments(first, second, torch.tensor(t), g, torch.tensor(True), **params)
        ours = ours - 0.01*d
        torch.testing.assert_close(ours, a.detach(), atol=1e-14, rtol=0)
    for cond in variants:
        model = Attention(base, [cond])
        a_step = AdamStep(model, params)
        counts = torch.zeros((1, model.num_clusters, 4), dtype=DTYPE)
        counts[0, 0, 1] = 64
        weights, expert = model.counts_to_weights(counts)
        _, _, _, scale, d = a_step(weights, torch.tensor([True]), counts, expert)
        cap = (1-cond.kappa) * model.gamma
        assert float(d[..., :2].norm(dim=-1).max()) <= cap + 1e-12
        assert float(d[..., 2:4].norm(dim=-1).max()) <= cap + 1e-12
        if cond.model == "M1":
            assert torch.count_nonzero(d[:,10:]) == 0
            assert a_step.clock[0].tolist() == [1,0,0,0,0,0,0,0,0]
    for opt_name in config["optimizers"]:
        run_shard(root/"smoke", 64, base["seeds"][0], opt_name, smoke=True)
    result = {"E02_batch_prefix": "PASS", "torch_adam_equivalence": "PASS", "adam_caps": "PASS",
              "empty_expert": "PASS", "trace_and_events": "PASS"}
    (root/"preflight.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Preflight", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg, base, _ = read_settings()
    manifest = {"code": scan_hash(), "python": sys.version.split()[0], "torch": torch.__version__,
                "numpy": np.__version__, "device": "CPU", "settings": cfg}
    (args.out/"launch_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    check_implementation(args.out, args.previous)
    if args.smoke_only:
        return
    tasks = [(batch, seed, opt) for batch in cfg["batch_sizes"]
             for seed in (base["seeds"] if batch is not None else [None]) for opt in cfg["optimizers"]]
    # Population runs also provide fixed-state SNR checkpoints.
    tasks.sort(key=lambda t: t[0] is not None)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_shard, args.out, *task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(tasks)}", *future.result(), f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
