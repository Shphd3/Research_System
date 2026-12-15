"""Paired synthetic mechanism tests. Each seed reuses samples across arms."""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter


SEEDS = (121101, 121102, 121103, 121104, 121105, 121106)


def rng(seed):
    return torch.Generator().manual_seed(seed)


def one(x, n):
    return F.one_hot(x, n).float()


def ce(pred, y):
    loss = F.cross_entropy(pred, y)
    return loss, {"ce": loss, "accuracy": pred.argmax(-1).eq(y).float().mean()}


def align_data(n, g, turn):
    order = torch.rand((n, 16), generator=g).argsort(-1)
    i = torch.randint(16, (n,), generator=g)
    q = torch.cat((one(i // 4, 4), one(i % 4, 4)), -1)
    k = torch.cat((one(order // 4, 4), one(order % 4, 4)), -1)
    early = torch.cat((torch.zeros_like(k[..., :4]), k[..., 4:]), -1)
    k = k + .20 * torch.randn(k.shape, generator=g)
    return q, k, k @ turn, early, order.eq(i[:, None]).long().argmax(-1)


def align_model():
    return nn.Linear(8, 8, bias=False)


def align_step(model, batch, arm):
    q, aligned, rotated, early, y = batch
    if arm == "linear_adapter":
        score = torch.einsum("bd,bkd->bk", model(q), rotated)
    else:
        bank = {"aligned": aligned, "cross_round": rotated, "fine_only": early}[arm]
        score = 8 * torch.einsum("bd,bkd->bk", q, bank)
    return ce(score, y)


def slots_data(n, g):
    q = torch.randint(4, (n,), generator=g)
    order = torch.rand((n, 4), generator=g).argsort(-1)
    place = torch.randint(4, (n,), generator=g)
    address = torch.rand((n, 4, 4), generator=g).argsort(-1)
    vals = torch.randint(2, (n, 4, 4), generator=g)
    target = ((order[:, :, None] == q[:, None, None]) &
              (address == place[:, None, None])).flatten(1).int().argmax(-1)
    return q, order, place, address, vals, target


class Scores(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(2))


def slots_step(model, batch, arm):
    q, slots, place, address, vals, y = batch
    region = slots == q[:, None]
    fine = address == place[:, None, None]
    score = model.scale[0] * region[..., None] + model.scale[1] * fine
    inner = score.log_softmax(-1)
    if arm == "joint":
        log_p = score.flatten(1).log_softmax(-1)
    elif arm == "logZ":
        log_p = (inner + score.logsumexp(-1).log_softmax(-1)[..., None]).flatten(1)
    elif arm == "given_slot_cue":
        weight = (8 * region.float()).log_softmax(-1)
        log_p = (inner + weight[..., None]).flatten(1)
    else:
        log_p = inner.flatten(1) - math.log(4)
    loss = F.nll_loss(log_p, y)
    p_binary = (log_p.exp() * vals.flatten(1)).sum(-1)
    true_value = vals.flatten(1).gather(1, y[:, None]).squeeze(1)
    accuracy = (p_binary >= .5).long().eq(true_value).float().mean()
    return loss, {"ce": loss, "correct_position_mass": log_p.exp().gather(1, y[:, None]).mean(),
                  "answer_accuracy": accuracy}


def routing_data(n, g):
    e = torch.randint(4, (n,), generator=g)
    c = one(e, 4)
    x = torch.randn((n, 4), generator=g)
    noise = torch.randn((n, 4), generator=g) * .25
    preds = torch.sigmoid(6 * x)
    answer = x.gather(1, e[:, None]).flatten() > 0
    return e, x, c, noise, preds, answer.float()


def router_step(model, batch, arm):
    e, x, c, noise, experts, y = batch
    regime, mode = arm.split("/")
    h = {"copied": c, "complete": noise + c, "incomplete": noise}[regime]
    if mode == "zero":
        c = torch.zeros_like(c)
    elif mode == "mismatch":
        c = c.roll(n_donor := len(c) // 2, 0)
        assert n_donor > 0
    p = model(torch.cat((h, x, c), -1)).softmax(-1)
    pred = (p * experts).sum(-1).clamp(1e-6, 1 - 1e-6)
    loss = F.binary_cross_entropy(pred, y)
    route = p.argmax(-1)
    use = route.bincount(minlength=4).float() / len(p)
    confidence = experts.gather(1, route[:, None]).flatten().gt(.5).float()
    return loss, {"ce": loss, "accuracy": confidence.eq(y).float().mean(),
                  "route_accuracy": route.eq(e).float().mean(), "max_expert_fraction": use.max()}


def mtp_data(n, g):
    y = torch.randint(2, (n, 2), generator=g)
    a = 2 * y.float() - 1
    x = torch.stack((.48 * a[:, 0], 1.5 * a[:, 1]), 1)
    x += torch.randn(x.shape, generator=g) * .65
    return x, y


class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix = nn.Sequential(nn.Linear(2, 24), nn.Tanh())
        self.cell = nn.Sequential(nn.Linear(48, 24), nn.Tanh())
        self.embed = nn.Embedding(2, 24)
        self.head1, self.head2 = nn.Linear(24, 2), nn.Linear(24, 2)

    def forward(self, x, previous, arm, oracle):
        regime, mode = arm.split("/")
        if regime == "word_sufficient":
            x = x.clone()
            x[:, 1] = 0
        h = self.prefix(x)
        start = self.cell(torch.cat((h, torch.zeros_like(h)), 1))
        p1 = self.head1(start)
        token = self.embed(previous if oracle else p1.argmax(-1))
        zero = torch.zeros_like(start)
        inputs = {"latent": (start, zero), "token": (zero, token),
                  "hybrid": (start, token), "token_plus_prefix": (h, token),
                  "parallel": (h, zero), "extra_compute": (start, zero)}
        next_state = self.cell(torch.cat(inputs[mode], 1))
        p2 = self.head2(start if mode == "parallel" else next_state)
        if mode == "extra_compute":
            p1 = self.head1(next_state)
        return p1, p2


def mtp_step(model, batch, arm, *, eval_only=False):
    x, y = batch
    target = y[:, 0] if arm.startswith("word_sufficient") else y[:, 1]
    p1, p2 = model(x, y[:, 0], arm, oracle=True)
    primary = F.cross_entropy(p1, y[:, 0])
    secondary = F.cross_entropy(p2, target)
    loss = primary if arm.endswith("extra_compute") else primary + secondary
    if not eval_only:
        return loss, {"objective": loss, "first_ce": primary, "second_tf_ce": secondary}
    _, free = model(x, y[:, 0], arm, oracle=False)
    return loss, {"objective": loss, "first_ce": primary, "second_tf_ce": secondary,
                  "second_tf_acc": p2.argmax(-1).eq(target).float().mean(),
                  "second_free_ce": F.cross_entropy(free, target),
                  "second_free_acc": free.argmax(-1).eq(target).float().mean()}


def stage_data(n, g):
    y = torch.randint(2, (n, 2), generator=g)
    x = torch.cat((2 * y.float() - 1, torch.randn((n, 6), generator=g)), -1)
    x += .25 * torch.randn(x.shape, generator=g)
    return x, y


class Stages(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 24), nn.Tanh(), nn.Linear(24, 2))
        self.late = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))


def stage_step(model, batch, arm):
    x, y = batch
    supervision, flow = arm.split("/")
    h = model.encoder(x)
    late = model.late(h if flow == "joint" else h.detach())
    goal = y[:, 0] ^ y[:, 1]
    first = F.binary_cross_entropy_with_logits(h[:, 0], y[:, 0].float())
    auxiliary_target = y[:, 1] if supervision == "complete" else torch.zeros_like(y[:, 1])
    auxiliary = F.binary_cross_entropy_with_logits(h[:, 1], auxiliary_target.float())
    end = F.cross_entropy(late, goal)
    loss = first + auxiliary + end + .04 * h.square().mean()
    implied_second = late.argmax(-1) ^ h[:, 0].gt(0).long()
    return loss, {"late_ce": end, "accuracy": late.argmax(-1).eq(goal).float().mean(),
                  "joint_readout_second_bit": implied_second.eq(y[:, 1]).float().mean(),
                  "early_accuracy": h[:, 0].gt(0).eq(y[:, 0].bool()).float().mean(),
                  "extra_bit_accuracy": h[:, 1].gt(0).eq(y[:, 1].bool()).float().mean()}


def pooling_data(n, g, *, research_regime):
    y = torch.randint(2, (n,), generator=g)
    context = torch.randint(2, (n,), generator=g)
    a = 2 * y.float() - 1
    if research_regime == "amplitude":
        direction = F.normalize(torch.randn((n, 8), generator=g), dim=1) * 8 ** .5
        vals = direction[:, None, :].expand(-1, 4, -1).clone()
        vals[:, 1:] *= -1
        w0 = .6 + .25 * y.float()
        weights = torch.stack((w0, (1 - w0) / 3, (1 - w0) / 3, (1 - w0) / 3), 1)
        return vals, weights, context, y
    vals = torch.randn((n, 4, 8), generator=g) * 1.8
    vals[torch.arange(n), :, context] = a[:, None] + .44 * torch.randn((n, 4), generator=g)
    vals[torch.arange(n), :, 1 - context] = -a[:, None] + .44 * torch.randn((n, 4), generator=g)
    # A neutral context feature keeps all arms the same shape.
    w0 = torch.where(torch.rand(n, generator=g) < .5, .94, .25)
    weights = torch.stack((w0, (1 - w0) / 3, (1 - w0) / 3, (1 - w0) / 3), 1)
    return vals, weights, context, y


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(2, 8)
        self.head = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 2))


def pooling_step(model, batch, arm):
    _, norm, gate = arm.split("/")
    v, w, c, y = batch
    if norm == "pre":
        v = F.normalize(v, dim=-1) * v.shape[-1] ** .5
    out = (w[..., None] * v).sum(1)
    if norm == "post":
        out = F.normalize(out, dim=-1) * out.shape[-1] ** .5
    gate_in = one(c, 2) if gate == "conditioned" else torch.zeros((len(c), 2))
    gain = torch.sigmoid(model.gate(gate_in))
    pred = model.head(out * gain)
    loss, result = ce(pred, y)
    rms = out.square().mean(-1).sqrt()
    return loss, {**result, "rms": rms.mean(), "rms_sd": rms.std()}


def train_family(tag, arms, factory, data, step_fn, args):
    rows = []
    for seed in SEEDS:
        for arm in arms:
            time0 = time.monotonic()
            torch.manual_seed(seed)
            model = factory()
            opt = torch.optim.AdamW(model.parameters(), lr=.012 if tag != "H04" else .04,
                                    weight_decay=.0001)
            write = SummaryWriter(str(args.output / "tensorboard" / tag / arm / str(seed)))
            if tag == "H11":
                get = lambda n, g: data(n, g, research_regime=arm.split("/")[0])
            elif tag == "H03":
                rotation, _ = torch.linalg.qr(torch.randn((8, 8), generator=rng(seed + 811)))
                get = lambda n, g: data(n, g, rotation)
            else:
                get = data
            gradient_audit = {}
            if tag == "H10":
                x, yy = get(64, rng(seed + 803))
                h = model.encoder(x)
                out = model.late(h.detach() if arm.endswith("/stop") else h)
                late_loss = F.cross_entropy(out, yy[:, 0] ^ yy[:, 1])
                early_grad = torch.autograd.grad(late_loss, list(model.encoder.parameters()), allow_unused=True)
                magnitude = math.sqrt(sum(float(t.square().sum()) for t in early_grad if t is not None))
                gradient_audit = {"late_loss_grad_to_early_initial": magnitude}
                assert (magnitude == 0) == arm.endswith("/stop")
            train = rng(seed + 9100)
            val = get(args.evaluation, rng(seed + 93100))
            for n in range(1, args.steps + 1):
                minibatch = get(args.batch, train)
                opt.zero_grad(set_to_none=True)
                loss, metrics = step_fn(model, minibatch, arm)
                if not torch.isfinite(loss):
                    raise FloatingPointError((tag, arm, seed, n))
                if loss.requires_grad:
                    loss.backward()
                    opt.step()
                if n in (1, args.steps) or n % 50 == 0:
                    for key, value in metrics.items():
                        write.add_scalar(f"train/{key}", float(value.detach()), n * args.batch)
                    write.add_scalar("optimizer/steps", n if loss.requires_grad else 0, n * args.batch)
            with torch.no_grad():
                kwargs = {"eval_only": True} if tag == "H08" else {}
                _, scores = step_fn(model, val, arm, **kwargs)
            for key, value in scores.items():
                write.add_scalar(f"holdout/{key}", float(value), args.steps * args.batch)
            write.close()
            rows.append({"arm": arm, "seed": seed, "optimizer_updates": args.steps if loss.requires_grad else 0,
                         "train_rows": args.steps * args.batch, "holdout_rows": args.evaluation,
                         "seconds": time.monotonic() - time0, **gradient_audit, **{key: float(v) for key, v in scores.items()}})
        print(f"{tag} seed {seed} done", flush=True)
        (args.output / (tag + ".json")).write_text(json.dumps(rows, indent=2, allow_nan=False))
    return rows


def overlap(args):
    fields = []
    trace = []
    # Start after common has been fitted. Some runs equalize the initial tail
    # prediction to separate transfer at initialization from later dynamics.
    for kappa, common, rate, common_steps, equal_start, arm in itertools.product(
            (.35, .65, .95), (-1., 1.), (.1, 1.), (0, 4, 20), (0, 1), ("shared", "split")):
        rho = math.sqrt(kappa) if arm == "shared" else 0.
        residual = math.sqrt(1 - rho * rho)
        c = common
        r = -rho * c / residual if equal_start else 0.
        start = rho * c + residual * r
        first = 0 if abs(1 - start) < .05 else None
        both = first  # c starts at the common optimum
        for n in range(1, 1501):
            e = 1 - rho * c - residual * r
            c += .08 * rate * rho * e
            r += .08 * residual * e
            c = common + (c - common) * (1 - .08 * rate) ** common_steps
            tail = abs(1 - rho * c - residual * r)
            common_error = abs(c - common)
            if tail < .05 and first is None:
                first = n
            if tail < .05 and common_error < .05 and both is None:
                both = n
            if kappa == .65 and equal_start and rate == 1 and n in (1, 2, 5, 10, 25, 50, 100, 200, 500, 1500):
                trace.append(dict(kappa=kappa, common_target=common, arm=arm, common_steps=common_steps,
                                  n=n, tail_error=tail, common_error=common_error))
        fields.append(dict(arm=arm, kappa=kappa, common_target=common, axis_rate=rate,
                           common_steps=common_steps, equal_initial_tail=equal_start, initial_tail=start,
                           tail_threshold_steps=first, joint_threshold_steps=both,
                           tail_error=tail, common_error=common_error, horizon=1500))
    summaries = (x for x in fields if x["kappa"] == .65 and x["equal_initial_tail"] and x["axis_rate"] == 1 and x["common_target"] == 1)
    for arm in summaries:
        name = f"{arm['arm']}_common_{arm['common_steps']}"
        writer = SummaryWriter(str(args.output / "tensorboard/H07" / name))
        for row in trace:
            if row["arm"] == arm["arm"] and row["common_steps"] == arm["common_steps"] and row["common_target"] == 1.:
                writer.add_scalar("risk/tail_absolute_error", row["tail_error"], row["n"])
                writer.add_scalar("risk/common_absolute_error", row["common_error"], row["n"])
        writer.add_scalar("updates/common_per_tail", arm["common_steps"], 1500)
        writer.close()
    (args.output / "H07.json").write_text(json.dumps(fields, indent=2))
    (args.output / "H07_curves.json").write_text(json.dumps(trace, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=280)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--evaluation", type=int, default=4096)
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({
        "steps": args.steps, "batch": args.batch, "evaluation": args.evaluation,
        "seeds": SEEDS, "device": "CPU", "torch": torch.__version__, "only": args.only,
        "adamw": {"lr": .012, "slot_lr": .04, "weight_decay": .0001},
    }, indent=2))
    families = {
        "H03": (("aligned", "cross_round", "fine_only", "linear_adapter"), align_model,
                align_data, align_step),
        "H04": (("joint", "logZ", "uniform", "given_slot_cue"), Scores, slots_data, slots_step),
        "H05": (tuple("/".join(pair) for pair in itertools.product(("copied", "complete", "incomplete"),
                                                                  ("true", "mismatch", "zero"))),
                lambda: nn.Linear(12, 4), routing_data, router_step),
        "H08": (tuple("/".join(pair) for pair in itertools.product(("word_lossy", "word_sufficient"),
                     ("latent", "token", "hybrid", "token_plus_prefix", "parallel", "extra_compute"))),
                Feedback, mtp_data, mtp_step),
        "H10": (("complete/joint", "complete/stop", "incomplete/joint", "incomplete/stop"),
                Stages, stage_data, stage_step),
        "H11": (tuple("/".join(pair) for pair in itertools.product(("nuisance", "amplitude"),
                     ("none", "pre", "post"), ("constant", "conditioned"))),
                Readout, pooling_data, pooling_step),
    }
    for tag, config in families.items():
        if not args.only or tag in args.only:
            train_family(tag, *config, args)
    if not args.only or "H07" in args.only:
        overlap(args)
    (args.output / "completed.json").write_text(json.dumps({"complete": True, "families": args.only or sorted([*families, "H07"])}))


if __name__ == "__main__":
    main()
