"""Warm-up, learning-rate selection, and paired continuations for E04."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path("/data/250010109/MoE_Router/experiments/1211_natural_retrieval")
CONDITIONS = ("S", "M-G", "M-L", "M-Rand")
OPTIMIZERS = ("SGD", "AdamW")
SEEDS = (20261209, 20261210, 20261211)
BLOCK_W = 64
CODE_W = 32
TAIL_FRACTION = 0.05
BATCH = 256
PUBLIC_RISK_GATE = 0.01
PUBLIC_TOP1_GATE = .99
TAIL_RISK_GATE = .01
PUBLIC_RISK_TOL = .005
PUBLIC_TOP1_TOL = .01
ADAM_DECAY = .01
WARM_RATES = (.00025, .0005, .001, .002, .004, .008)
CONT_BASE = {"SGD": .03, "AdamW": .001}
LR_MULTIPLIERS = (.25, .5, 1., 2., 4., 8., 16.)


class Retrieval(nn.Module):
    def __init__(self, width, dk=BLOCK_W, dv=CODE_W):
        super().__init__()
        self.width, self.dk, self.dv = width, dk, dv
        self.q = nn.Linear(width, dk, bias=False)
        self.k = nn.Linear(width, dk, bias=False)
        self.v = nn.Linear(dv, dv, bias=False)
        with torch.no_grad():
            self.v.weight.copy_(torch.eye(dv))

    def project(self, xq, x):
        return self.q(xq), self.k(x)

    def read(self, q, k, code, details=False):
        score = k.bmm(q[..., None]).squeeze(-1) / math.sqrt(self.dk)
        attention = score.softmax(-1)
        weighted_code = attention[:, None].bmm(code).squeeze(1)
        out = self.v(weighted_code)
        return (out, score, attention) if details else out

    def forward(self, xq, x, code, details=False):
        q, k = self.project(xq, x)
        return self.read(q, k, code, details)

    def checkpoint(self):
        return {"width": self.width, "dk": self.dk, "dv": self.dv,
                "state_dict": self.state_dict()}


def conditional_risk(attention, W_V, target_idx):
    """Exact risk over independent Rademacher codes given attention and target."""
    correct = attention.gather(-1, target_idx[..., None]).squeeze(-1)
    weight_square = W_V.square().sum()
    proper_error = (correct.square()*weight_square - 2*correct*W_V.trace() + W_V.shape[-1]).clamp_min(0)
    rival_attention = attention.scatter(-1, target_idx[..., None], 0.0)
    rival_error = rival_attention.square().sum(dim=-1) * weight_square
    return (proper_error + rival_error) / (2 * W_V.shape[-1])


def load_shared(path, device):
    record = torch.load(path, map_location=device)
    model = Retrieval(record["width"], record["dk"], record["dv"]).to(device)
    model.load_state_dict(record["state_dict"])
    return model


def codes(batch):
    return batch["z"].float()


def select(batch, index):
    return {k: v[index] for k, v in batch.items()}


def concat(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def calibration_data(gen, n, include_tail=True):
    sub = [gen.group_batch(n, 0, surname=i, materialize=False) for i in range(4)]
    if include_tail:
        sub.extend(gen.group_batch(n, kind, job=job, materialize=False)
                   for job in range(12) for kind in (1, 2))
    return concat(sub)


def compact_projection(table):
    # Reuse exactly identical semantic rows and omit exact zero columns.
    # Weight shape and optimizer state retain the full frozen representation width.
    host = table.cpu().numpy()
    columns = np.flatnonzero((host != 0).any(axis=0))
    if len(columns) == table.shape[1]:
        return None
    unique, inverse = np.unique(host[:,columns], axis=0, return_inverse=True)
    return tuple(torch.as_tensor(x, device=table.device) for x in (unique, inverse, columns))


def model_eval(model, cache, batch, details):
    if "qid" in batch:
        def gather(proj, table, ids, compact):
            if compact is None:
                return proj(table)[ids]
            values, inverse, columns = compact
            return F.linear(values, proj.weight[:,columns])[inverse[ids]]
        q = gather(model.q, cache.queries, batch["qid"], getattr(cache,"compact_q",None))
        k = gather(model.k, cache.records, batch["rid"], getattr(cache,"compact_k",None))
        return model.read(q, k, codes(batch), details)
    return model(batch["q"], batch["x"], codes(batch), details)


def routing(batch, condition, tail_fraction, seed=None, step=None):
    if condition == "S":
        return None
    if condition != "M-Rand":
        return batch["kind"] > 0
    # Independently randomized recipient, with the ideal router's marginal load.
    # Step-local RNG makes routing independent of data and restart order.
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, 8131]))
    return torch.from_numpy(rng.uniform(size=len(batch["y"])) < tail_fraction).to(batch["y"].device)


def routed_forward(branches, condition, cache, batch, tail_fraction, seed, step):
    return [(idx, branches[b], part, div) for idx, b, part, div in
            routing_batch(condition, batch, tail_fraction, seed, step)]


def routing_batch(condition, batch, tail_fraction, seed, step):
    route = routing(batch, condition, tail_fraction, seed, step)
    if route is None:
        return [(None, 0, batch, len(batch["y"]))]
    out = []
    for branch in (0, 1):
        indices = torch.where(route == branch)[0]
        if len(indices):
            sub = select(batch, indices)
            denom = len(indices) if condition == "M-L" else len(route)
            out.append((indices, branch, sub, denom))
    return out


def make_optim(param, optimizer, lr):
    if optimizer == "SGD":
        return torch.optim.SGD(param, lr=lr)
    return torch.optim.AdamW(param, lr=lr, weight_decay=ADAM_DECAY,
                             fused=all(p.is_cuda for p in param))


def grad_norm(pars):
    return torch.stack([p.grad.square().sum() for p in pars if p.grad is not None]).sum().sqrt()


def ref_gradient(model, cache, batch):
    output = model_eval(model, cache, batch, False)
    answer = codes(batch)[torch.arange(len(output), device=output.device), batch["y"]]
    loss = (output - answer).square().mean() / 2
    return tuple(g.detach() for g in torch.autograd.grad(loss, model.parameters()))


def measure_update(params, previous, g_ref, decay):
    delta = [(p-ref) for p, ref in zip(params, previous)]
    d2 = sum(d.square().sum() for d in delta)
    g2 = sum(g.square().sum() for g in g_ref)
    dot = sum((g*d).sum() for g, d in zip(g_ref, delta))
    decay_dot = sum((g*(-decay*p)).sum() for g, p in zip(g_ref, previous))
    return {"delta_norm": float(d2.sqrt()), "reference_grad_norm": float(g2.sqrt()),
            "decay_norm": float(decay * sum(p.square().sum() for p in previous).sqrt()),
            "decay_eta_eff": float(-decay_dot/g2.clamp_min(1e-30)),
            "eta_eff": float(-dot/g2.clamp_min(1e-30)),
            "direction_cosine": float(-dot/(d2*g2).sqrt().clamp_min(1e-30))}


@dataclass(frozen=True)
class Spec:
    optimizer: str
    condition: str
    lr: float
    seed: int
    tail_fraction: float
    label: str


class Run:
    def __init__(self, shared, spec: Spec):
        self.spec = spec
        self.branches = [deepcopy(shared) for _ in range(1 if spec.condition == "S" else 2)]
        self.opt = make_optim([x for m in self.branches for x in m.parameters()],
                              spec.optimizer, spec.lr)
        self.steps = 0
        self.samples = 0
        self.tail_samples = 0
        self.branch_updates = [0 for _ in self.branches]
        self.branch_samples = [0 for _ in self.branches]
        self.history = []
        self.hit = None
        self.bad = False
        self.probes = []
        self.pending = []

    def update(self, cache, batch, reference=None, telemetry=False, prepared=None):
        spec = self.spec
        self.opt.zero_grad(set_to_none=True)
        branches = prepared if prepared is not None else routing_batch(
            spec.condition, batch, spec.tail_fraction, spec.seed, self.steps)
        probed = []
        losses = []
        for _, branch, sub, denom in branches:
            model = self.branches[branch]
            self.branch_updates[branch] += 1
            self.branch_samples[branch] += len(sub["y"])
            if reference is not None:
                g_ref = ref_gradient(model, cache, reference)
                before = tuple(p.detach().clone() for p in model.parameters())
                probed.append((branch, model, g_ref, before, len(sub["y"]), denom))
            out = model_eval(model, cache, sub, False)
            answer = codes(sub)[torch.arange(len(out), device=out.device), sub["y"]]
            losses.append((out-answer).square().sum() / (2 * model.dv * denom))
        loss = sum(losses)
        loss.backward()
        grad = [float(grad_norm(m.parameters())) if any(p.grad is not None for p in m.parameters())
                else 0.0 for m in self.branches] if telemetry else None
        self.opt.step()
        self.steps += 1
        self.samples += len(batch["y"])
        self.pending.append((batch["kind"] > 0).count_nonzero())
        if telemetry:
            with torch.no_grad():
                for branch, model, g_ref, before, count, denom in probed:
                    measure = measure_update(model.parameters(), before, g_ref,
                                             spec.lr * (ADAM_DECAY if spec.optimizer == "AdamW" else 0))
                    measure.update(branch=branch, local_samples=count,
                                   gradient_divisor=denom, global_B=len(batch["y"]))
                    self.probes.append(measure | {"step": self.steps})
                self.history.append({"step": self.steps, "train_objective": float(loss.detach()),
                                     "gradient_norm": grad, "lr": spec.lr})

    def flush(self):
        if self.pending:
            self.tail_samples += int(torch.stack(self.pending).sum())
            self.pending.clear()

    def record(self):
        self.flush()
        return dict(spec=asdict(self.spec), steps=self.steps, global_samples=self.samples,
                    tail_samples=self.tail_samples, branch_updates=self.branch_updates,
                    branch_samples=self.branch_samples,
                    branch_empty_rate=[1-a/max(self.steps, 1) for a in self.branch_updates],
                    history=self.history, hit=self.hit, bad=self.bad, probes=self.probes,
                    nominal_forward_mac_per_example=self.nominal_mac())

    def nominal_mac(self):
        width, dk, dv = self.branches[0].width, self.branches[0].dk, self.branches[0].dv
        return 33*width*dk + 32*dk + 32*dv + dv*dv

    def save(self, path, summary):
        if len(self.branches) == 1:
            record = self.branches[0].checkpoint()
        else:
            record = {"branches": [m.checkpoint() for m in self.branches]}
        torch.save(record | summary, path)


@torch.no_grad()
def evaluate(branches, condition, cache, batch, tail_fraction, route_seed, chunk=2048):
    stat = []
    for i in range(0, len(batch["y"]), chunk):
        sub = select(batch, slice(i, i+chunk))
        stats = torch.empty((len(sub["y"]), 5), device=sub["y"].device)
        for indices, model, part, _ in routed_forward(
                branches, condition, cache, sub, tail_fraction, route_seed, i):
            out, score, a = model_eval(model, cache, part, True)
            ans = codes(part)[torch.arange(len(out), device=out.device), part["y"]]
            good_bit = (out >= 0) == (ans > 0)
            values = torch.stack((
                conditional_risk(a, model.v.weight, part["y"]),
                (out-ans).square().mean(dim=-1)/2,
                score.argmax(-1).eq(part["y"]).float(),
                good_bit.float().mean(dim=-1),
                good_bit.all(dim=-1).float(),
            ), dim=-1)
            if indices is None:
                stats[:] = values
            else:
                stats[indices] = values
        stat.append(stats.cpu().numpy())
    values = np.concatenate(stat)
    group = batch["group"].cpu().numpy()
    kind = batch["kind"].cpu().numpy()
    names = ["risk", "empirical_loss", "top1", "bit_accuracy", "code_exact"]
    result = {}
    for k in np.unique(group):
        idx = group == k
        result[int(k)] = dict(zip(names, values[idx].mean(axis=0).astype(float))) | {"n": int(idx.sum())}
    ans = {"groups": result}
    public = values[kind == 0]
    ans["public"] = dict(zip(names, public.mean(axis=0).astype(float))) | {"n": len(public)}
    if (kind > 0).any():
        long = values[kind > 0]
        weights = np.repeat((1/np.arange(1, 13))/sum(1/np.arange(1, 13))/2, 2)
        mat = np.stack([np.asarray([result[k][x] for x in names]) for k in range(4, 28)])
        ans["tail_balanced"] = dict(zip(names, mat.mean(axis=0).astype(float))) | {"n": len(long)}
        ans["tail_natural"] = dict(zip(names, (weights @ mat).astype(float)))
        ans["tail_max_risk"] = float(mat[:,0].max())
        ans["tail_worst_group"] = 4+int(mat[:,0].argmax())
        ans["min_group_top1"] = float(mat[:,2].min())
        ans["tail_by_kind"] = {
            "interference": dict(zip(names, values[kind==1].mean(axis=0).astype(float))),
            "assist": dict(zip(names, values[kind==2].mean(axis=0).astype(float))),
        }
    return ans


def warm_rank(metrics):
    v = metrics["public"]
    qualified = v["risk"] <= PUBLIC_RISK_GATE and v["top1"] >= PUBLIC_TOP1_GATE
    return (not qualified, max(v["risk"]/PUBLIC_RISK_GATE, (1-v["top1"])/.01), v["risk"])


def qualified(metrics, baseline):
    return (metrics["public"]["risk"] - baseline["public"]["risk"] <= PUBLIC_RISK_TOL
            and baseline["public"]["top1"] - metrics["public"]["top1"] <= PUBLIC_TOP1_TOL
            and metrics["tail_max_risk"] <= TAIL_RISK_GATE)


def ranking(run, metrics, baseline):
    if run.hit:
        return (0, run.hit["step"], metrics["tail_max_risk"])
    if run.bad:
        return (3, float("inf"), float("inf"))
    drift = max(0, metrics["public"]["risk"]-baseline["public"]["risk"]-PUBLIC_RISK_TOL,
                baseline["public"]["top1"]-metrics["public"]["top1"]-PUBLIC_TOP1_TOL)
    return (1 if drift == 0 else 2, drift, metrics["tail_max_risk"])


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def timed(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def begin_eval(run, cache, dev, eval_seed):
    return evaluate(run.branches, run.spec.condition, cache, dev, run.spec.tail_fraction, eval_seed)


def sweep_loop(runs, cache, gen, dev, budget, every, out, baseline=None, reference=None):
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(out/"tensorboard")
    start = timed(cache.device)
    results = {}
    for j in range(1, budget+1):
        available = [run for run in runs if not run.bad and not run.hit]
        if not available:
            break
        batch = gen.batch(BATCH, tail_fraction=runs[0].spec.tail_fraction, materialize=False)
        prepared = {}
        evaluate_now = j == 1 or j % every == 0 or j == budget
        diagnostics = reference if j in (1, 128, 512) or (j > 1 and j % 1024 == 0) else None
        for run in available:
            key = (run.spec.condition, run.spec.seed, run.steps)
            if key not in prepared:
                prepared[key] = routing_batch(run.spec.condition, batch, run.spec.tail_fraction,
                                              run.spec.seed, run.steps)
            previous_eval_step = next((h["step"] for h in reversed(run.history) if "dev" in h), 0)
            run.update(cache, batch, diagnostics, diagnostics is not None or evaluate_now, prepared[key])
            if not evaluate_now:
                continue
            run.flush()
            metrics = begin_eval(run, cache, dev, 15631)
            if not np.isfinite(metrics["public"]["risk"]) or (
                    "tail_max_risk" in metrics and not np.isfinite(metrics["tail_max_risk"])):
                run.bad = True
                run.history[-1].update(dev_status="nonfinite")
                continue
            record = run.history[-1]
            record.update(dev=metrics, tail_samples=run.tail_samples, global_samples=run.samples)
            tag = run.spec.label
            writer.add_scalar(f"{tag}/updates/train_total_loss", record["train_objective"], run.steps)
            writer.add_scalar(f"{tag}/samples/train_total_loss", record["train_objective"], run.samples)
            writer.add_scalar(f"{tag}/updates/learning_rate", run.spec.lr, run.steps)
            writer.add_scalar(f"{tag}/progress/samples_seen", run.samples, run.steps)
            writer.add_scalar(f"{tag}/progress/effective_samples_per_update", len(batch["y"]), run.steps)
            writer.add_scalar(f"{tag}/progress/optimizer_step", run.steps, run.samples)
            writer.add_scalar(f"{tag}/samples/dev_public_risk", metrics["public"]["risk"], run.samples)
            if "tail_max_risk" in metrics:
                writer.add_scalar(f"{tag}/samples/dev_tail_max_risk", metrics["tail_max_risk"],
                                  run.samples)
            if baseline is None:
                ok = not warm_rank(metrics)[0]
            else:
                ok = qualified(metrics, baseline)
            if ok:
                run.hit = {"step": run.steps, "previous_eval_step": previous_eval_step,
                           "global_samples": run.samples, "tail_samples": run.tail_samples}
            results[run.spec.label] = metrics
        if evaluate_now:
            elapsed = timed(cache.device)-start
            for run in available:
                dump(out / f"{run.spec.label}.json", run.record() | {
                    "elapsed_group_seconds": elapsed,
                    "nominal_training_flop": 6*run.nominal_mac()*run.samples})
            if j == budget or j % (every*4) == 0:
                print(json.dumps({"step": j, "active": len(available),
                                  "seconds": elapsed}), flush=True)
    writer.close()
    return results


def warmup(args, cache):
    from data import Generator
    path = args.out/"warmup"/args.representation
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2803)
    shared = Retrieval(cache.width).to(cache.device)
    dev = calibration_data(Generator(cache, split="dev", seed=4463), args.dev_public, False)
    diag_dev = calibration_data(Generator(cache, split="dev", seed=2292), args.dev_group, True)
    if not args.resume:
        candidates = [Run(shared, Spec("AdamW", "S", lr, 2804, 0., f"lr_{lr:g}")) for lr in WARM_RATES]
        gen = Generator(cache, split="train", seed=2804)
        metrics = sweep_loop(candidates, cache, gen, dev, args.warm_rung, 8, path)
        accepted = [r for r in candidates if r.hit]
        if accepted:
            selected = min(accepted, key=lambda r: (r.hit["step"], r.spec.lr))
        else:
            selected = min((r for r in candidates if r.spec.label in metrics),
                           key=lambda r: warm_rank(metrics[r.spec.label]))
            # Preserve the selected arm and continue its same data stream and optimizer.
            remaining = args.warm_steps-args.warm_rung
            if remaining > 0:
                metrics.update(sweep_loop([selected], cache, gen, dev, remaining, 32, path))
        final_dev = metrics[selected.spec.label]
    else:
        raise ValueError("Warmup starts from fixed initialization.")
    metrics = begin_eval(selected, cache, diag_dev, 15631)
    info = {"representation": args.representation, "condition": "S",
            "public_gate": bool(selected.hit), "accepted_for_tail": bool(selected.hit)
            and all(metrics["tail_by_kind"][k]["risk"] > TAIL_RISK_GATE for k in ("assist","interference"))
            and metrics["tail_max_risk"] > TAIL_RISK_GATE,
            "dev_public": final_dev, "dev_tail_space": metrics,
            "run": selected.record(), "train_stream_statistics": gen.statistics()}
    selected.save(path/"final.pt", info)
    if info["accepted_for_tail"]:
        selected.save(path/"accepted.pt", info)
    dump(path/"warmup_summary.json", info)
    print(json.dumps({k:v for k,v in info.items() if k not in {"run","dev_tail_space"}},
                     ensure_ascii=False), flush=True)


def continuation(args, cache):
    from data import Generator
    warm_path = args.out/"warmup"/args.representation/"accepted.pt"
    shared = load_shared(warm_path, cache.device)
    path = args.out/"continue"/args.representation/f"tail{args.tail_fraction:g}"/args.optimizer
    path.mkdir(parents=True, exist_ok=True)
    dev = calibration_data(Generator(cache, split="dev", seed=8191), args.dev_group)
    ref = Generator(cache, split="train", seed=105732).batch(
        BATCH, tail_fraction=1., materialize=False)
    baseline = evaluate([shared], "S", cache, dev, args.tail_fraction, 15631)
    fixed_lr = CONT_BASE[args.optimizer]
    pilot_path = path/"lr_scan"
    pilot_path.mkdir(exist_ok=True)
    conditions = tuple(args.conditions)
    if not args.resume or not (path/"selected_lr.json").exists():
        all_pilots = [Run(shared, Spec(args.optimizer, mode, fixed_lr*m, 38545, args.tail_fraction,
                                      f"{mode}_x{m:g}"))
                      for mode in conditions for m in LR_MULTIPLIERS]
        gen = Generator(cache, split="train", seed=38545)
        observations = sweep_loop(all_pilots, cache, gen, dev, args.first_rung,
                                  args.first_rung, pilot_path, baseline)
        winners = []
        for mode in conditions:
            choices = [r for r in all_pilots if r.spec.condition == mode]
            choices.sort(key=lambda r: ranking(r, observations.get(r.spec.label, baseline), baseline))
            winners.extend(choices[:2])
        deeper = sweep_loop(winners, cache, gen, dev, args.lr_steps-args.first_rung,
                            64, pilot_path, baseline) if args.lr_steps > args.first_rung else {}
        observations.update(deeper)
        picks = {}
        for mode in conditions:
            best = min([r for r in winners if r.spec.condition == mode],
                       key=lambda r: ranking(r, observations.get(r.spec.label, baseline), baseline))
            picks[mode] = best.spec.lr
        dump(path/"selected_lr.json", {"fixed_lr": fixed_lr, "tuned": picks,
                                      "dev_baseline": baseline})
    else:
        picks = json.loads((path/"selected_lr.json").read_text())["tuned"]
    results = []
    for seed in args.seeds:
        gen = Generator(cache, split="train", seed=seed)
        out = path/f"seed{seed}"
        out.mkdir(exist_ok=True)
        results_for_seed = out/"results.json"
        if args.resume and results_for_seed.exists():
            results.extend(json.loads(results_for_seed.read_text()))
            continue
        runs = [Run(shared, Spec(args.optimizer, mode, fixed_lr, seed, args.tail_fraction,
                                 f"{mode}_fixed")) for mode in conditions]
        runs.extend(Run(shared, Spec(args.optimizer, mode, picks[mode], seed, args.tail_fraction,
                                     f"{mode}_tuned"))
                    for mode in conditions if picks[mode] != fixed_lr)
        measured = sweep_loop(runs, cache, gen, dev, args.steps, args.eval_every,
                              out, baseline, ref)
        # Test and independent rewrite streams are evaluated only at the single
        # checkpoint chosen by the development schedule or the fixed budget.
        test = calibration_data(Generator(cache, split="test", seed=217980), args.test_group)
        rewrite = calibration_data(Generator(cache, split="paraphrase", seed=12894), args.test_group)
        bases = [evaluate([shared], "S", cache, data, args.tail_fraction, 15631)
                 for data in (test, rewrite)]
        selected = []
        for run in runs:
            if run.bad:
                result = run.record() | {"status": "nonfinite"}
            else:
                te, pa = (begin_eval(run, cache, data, 15631) for data in (test, rewrite))
                result = run.record() | {"status": "passed" if run.hit and qualified(te,bases[0]) else "not_met",
                                         "dev": measured.get(run.spec.label), "test": te, "paraphrase": pa,
                                         "test_baseline": bases[0], "paraphrase_baseline": bases[1]}
            selected.append(result)
            run.save(out/f"{run.spec.label}.pt", result)
            if run.spec.label.endswith("_fixed") and picks[run.spec.condition] == fixed_lr:
                selected.append({**result, "spec": {**result["spec"], "label":f"{run.spec.condition}_tuned"},
                                 "same_run_as": run.spec.label})
        dump(out/"train_stream_statistics.json", gen.statistics())
        dump(results_for_seed, selected)
        results.extend(selected)
    dump(path/"continuation_summary.json", results)


def calibrate():
    torch.manual_seed(13)
    model = Retrieval(16).double()
    n, width = 300, 16
    q = torch.randn(n, width, dtype=torch.float64)
    x = torch.randn(n, 32, width, dtype=torch.float64)
    z = torch.randint(0, 2, (n, 32, 32)).double()*2-1
    y = torch.randint(0, 32, (n,))
    out, score, a = model(q, x, z, True)
    explicit = torch.einsum("bj,bjd->bd", a, model.v(z))
    assert torch.allclose(out, explicit, atol=1e-14)
    w = torch.randn(32, 32, dtype=torch.float64) / 6
    exact = conditional_risk(a, w, y)
    a2 = a.clone()
    a2.scatter_(-1, y[:,None], 0)
    v = a.gather(-1, y[:,None]).squeeze(-1)
    e = ((v[:,None,None]*w-torch.eye(32)).square().sum(dim=(1,2)) +
         a2.square().sum(dim=1)*w.square().sum())/64
    assert torch.allclose(exact, e)
    error_samples = []
    for _ in range(32):
        samples = (torch.randint(0, 2, (16, n, 32, 32), dtype=torch.int8)*2-1).float()
        pred = torch.einsum("bj,rbjd->rbd", a.detach().float(), samples) @ w.float().T
        ans = samples[:,torch.arange(n),y]
        error_samples.append((pred-ans).square().mean(-1).numpy()/2)
    empirical = np.concatenate(error_samples)
    error_checks = []
    for kind in range(3):
        block = empirical[:,100*kind:100*(kind+1)]
        exact_block = float(exact[100*kind:100*(kind+1)].mean())
        difference = abs(float(block.mean())-exact_block)
        se = float(block.std(axis=0, ddof=1).dot(block.std(axis=0, ddof=1))**.5
                   / (block.shape[0]**.5 * block.shape[1]))
        assert difference < 6*se
        error_checks.append({"group": kind, "n":100, "draws":len(block),
                             "exact":exact_block, "empirical":float(block.mean()),
                             "absolute_difference":difference,"se":se})
    batch = {"q":q.float(), "x":x.float(), "z":z.float(), "y":y,
             "kind":torch.tensor(np.repeat([0,1,2],[100,100,100])),
             "group":torch.tensor(np.repeat([0,4,5],[100,100,100]))}
    shared = model.float()
    shared_eval = model_eval(shared,None,batch,False)
    print({"shape":list(out.shape), "risk_check":error_checks})
    global_grad = ref_gradient(shared, None, batch)
    for name in CONDITIONS:
        clone = Run(shared, Spec("SGD", name, .03, 6, .05, name))
        grads = []
        for idx, m, sub, denom in routed_forward(clone.branches,name,None,batch,.05,6,0):
            got = model_eval(m,None,sub,False)
            if idx is None:
                assert torch.equal(got,shared_eval)
            else:
                assert torch.allclose(got,shared_eval[idx], atol=5e-7)
            assert denom == (len(sub["y"]) if name=="M-L" else n)
            sample_grad = ref_gradient(m, None, sub)
            ans = sub["z"][torch.arange(len(got)), sub["y"]]
            loss = (got-ans).square().sum()/ (2*32*denom)
            applied = torch.autograd.grad(loss, m.parameters())
            for value, local in zip(applied, sample_grad):
                torch.testing.assert_close(value, local*len(got)/denom, atol=5e-7, rtol=1e-5)
            grads.append([g*denom/n for g in applied])
        for actual, expected in zip(zip(*grads),global_grad):
            torch.testing.assert_close(sum(actual),expected,atol=5e-7,rtol=1e-5)
    pure = {**batch, "kind":torch.zeros_like(batch["kind"])}
    empty = Run(shared,Spec("AdamW","M-L",.002,6,.05,"empty"))
    before = [p.detach().clone() for p in empty.branches[1].parameters()]
    empty.update(None,pure)
    assert empty.branch_updates == [1,0]
    assert not any(p in empty.opt.state for p in empty.branches[1].parameters())
    assert all(torch.equal(p,t) for p,t in zip(empty.branches[1].parameters(),before))
    print("PASS explicit QKV, risk formula, cloned functions, gradient divisors, AdamW empty-branch skip.")


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "warmup", "continue"))
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--out", type=Path, default=ROOT/"train")
    parser.add_argument("--representation", choices=("natural","orthogonal"), default="natural")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="AdamW")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--tail-fraction", type=float, default=TAIL_FRACTION)
    parser.add_argument("--warm-steps", type=int, default=2500)
    parser.add_argument("--warm-rung", type=int, default=128)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--first-rung", type=int, default=128)
    parser.add_argument("--lr-steps", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=64)
    parser.add_argument("--dev-public", type=int, default=256)
    parser.add_argument("--dev-group", type=int, default=96)
    parser.add_argument("--test-group", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.stage == "calibrate":
        torch.set_num_threads(4)
        calibrate()
        return
    from data import FeatureCache
    cache = FeatureCache(args.data, representation=args.representation, device=args.device)
    cache.compact_q = compact_projection(cache.queries)
    cache.compact_k = compact_projection(cache.records)
    if args.stage == "warmup":
        warmup(args, cache)
    else:
        continuation(args, cache)


if __name__ == "__main__":
    cli()
