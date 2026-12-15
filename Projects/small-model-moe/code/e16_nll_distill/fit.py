"""Fit rank factors using only cached L27 inputs and the true frozen-head CE."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from core import (CHUNK, CONFIGS, E, RNG, TEMPS, Experts, Global, balanced_price, chunk_ce,
                  frozen_panels, gpu, history, load_teacher_head, routes, selected_nll, singleton_nll, take)

EPOCHS = 6
PILOT_EPOCHS = 2
UPDATE_BATCH = 768
LR = 8.e-4


def store(path, payload):
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def update_epoch(head, net, panel, optimizer, gen, alpha=None):
    order = torch.randperm(len(panel["hidden"]), device="cuda", generator=gen)
    total = 0.
    for batch in order.split(UPDATE_BATCH):
        optimizer.zero_grad(set_to_none=True)
        for at in batch.split(CHUNK):
            h, residual, target = (panel[key][at] for key in ("hidden", "residual", "targets"))
            yy = net(h) if alpha is None else net(h, alpha[at])
            value = chunk_ce(head, residual, yy, target).sum() / len(batch)
            if not torch.isfinite(value):
                raise ValueError("Nonfinite objective")
            value.backward()
            total += float(value.detach()) * len(batch)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return total / len(order)


@torch.no_grad()
def oracle_validation(head, net, validation, k, tau, prices):
    values = singleton_nll(head, net, validation)
    ids, alpha = routes(-(values + prices) / tau, k)
    nll = values.gather(1, ids).squeeze(1) if k == 1 else selected_nll(head, net, validation, alpha)
    return float(nll.mean())


def choose_calibration(n, seed):
    return gpu(np.sort(np.random.default_rng(seed).choice(n, min(8192, n), replace=False)))


def fit_experts(head, start, train, valid, k, tau, epochs, seed, checkpoint=None):
    net = Experts(start)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    calibration = take(train, choose_calibration(len(train["hidden"]), seed))
    prices, _ = balanced_price(singleton_nll(head, net, calibration), tau)
    best = dict(validation=oracle_validation(head, net, valid, k, tau, prices),
                state=copy.deepcopy(net.state_dict()), price=prices, epoch=0)
    trace = [{"epoch": 0, "validation_NLL": best["validation"]}]
    print(f"initial k={k} tau={tau:g} validation NLL {best['validation']:.6f}", flush=True)
    for epoch in range(1, epochs + 1):
        for group in optimizer.param_groups:
            group["lr"] = LR * (1.0 if epoch <= 3 else .5)
        values = singleton_nll(head, net, train)
        prices, expected = balanced_price(values, tau)
        score = -(values + prices) / tau
        noise = -torch.rand(score.shape, generator=gen, device="cuda").clamp_min(1.e-7).log().neg().log()
        ids = (score + noise).topk(k, dim=1).indices
        coef = score.gather(1, ids).softmax(1)
        alpha = torch.zeros_like(score).scatter_(1, ids, coef)
        sampled = ids.flatten().bincount(minlength=E).float() / (len(ids) * k / E)
        if (sampled < .8).any() or (sampled > 1.2).any():
            # Expected singleton quotas need not induce equal top-k inclusion.
            # Adjust selection-only prices with the same fixed Gumbel draw.
            selection_bias = torch.zeros_like(prices)
            for _ in range(400):
                selection_bias += .15 * (1 - sampled)
                ids = (score + noise + selection_bias).topk(k, dim=1).indices
                sampled = ids.flatten().bincount(minlength=E).float() / (len(ids) * k / E)
                if (sampled >= .8).all() and (sampled <= 1.2).all():
                    break
            if (sampled < .8).any() or (sampled > 1.2).any():
                raise ValueError("Sampled training route failed balance")
            coef = score.gather(1, ids).softmax(1)
            alpha = torch.zeros_like(score).scatter_(1, ids, coef)
        loss = update_epoch(head, net, train, optimizer, gen, alpha)
        updated_price, _ = balanced_price(singleton_nll(head, net, calibration), tau)
        dev = oracle_validation(head, net, valid, k, tau, updated_price)
        row = dict(epoch=epoch, training_NLL=loss, validation_NLL=dev,
                   expected_load_ratio=expected.cpu().tolist(), sampled_load_ratio=sampled.cpu().tolist())
        trace.append(row)
        if checkpoint is not None:
            checkpoint(dict(state=net.state_dict(), price=updated_price, epoch=epoch, tau=tau,
                            validation=dev, trace=list(trace)))
        if dev < best["validation"]:
            best = dict(validation=dev, state=copy.deepcopy(net.state_dict()), price=updated_price, epoch=epoch)
        print(f"k={k} tau={tau:g} epoch={epoch} train {loss:.6f} valid {dev:.6f}", flush=True)
    return dict(best, tau=tau, trace=trace)


def fit_global(head, d, validation):
    net = Global(d)
    start = copy.deepcopy(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    gen = torch.Generator(device="cuda").manual_seed(RNG)
    best = dict(nll=float(selected_nll(head, net, validation).mean()), state=start, epoch=0)
    trace = [dict(epoch=0, validation_NLL=best["nll"])]
    print(f"global MSE init: DEV NLL {best['nll']:.6f}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        for group in optimizer.param_groups:
            group["lr"] = LR if epoch <= 3 else .5 * LR
        loss = update_epoch(head, net, d, optimizer, gen)
        dev = float(selected_nll(head, net, validation).mean())
        trace.append(dict(epoch=epoch, training_NLL=loss, validation_NLL=dev))
        if dev < best["nll"]:
            best = dict(nll=dev, state=copy.deepcopy(net.state_dict()), epoch=epoch)
        print(f"global epoch={epoch}: train {loss:.6f} valid {dev:.6f}", flush=True)
    return dict(best, mse_state=start, trace=trace)


def run(out, stage):
    d, _, folds, valid, _ = frozen_panels()
    validation = take(d, valid)
    a, b = folds == 0, folds == 1
    train = take(d, a | b)
    head = load_teacher_head()
    if stage == "main":
        if not (out / "global.pt").exists():
            store(out / "global.pt", fit_global(head, train, validation))
    for k, rank in CONFIGS:
        label = f"k{k}_r{rank}"
        print(f"{stage} {label}", flush=True)
        starts = history(k, rank)
        if stage == "main":
            if (out / f"{label}_main.pt").exists():
                continue
            pilot_rows = choose_calibration(len(train["hidden"]), RNG + k + rank)
            pilot = take(train, pilot_rows)
            records = []
            for tau in TEMPS:
                fit = fit_experts(head, starts["main"], pilot, validation, k, tau, PILOT_EPOCHS, RNG + k)
                records.append(dict(tau=tau, validation=fit["validation"], selected_epoch=fit["epoch"],
                                    trace=fit["trace"]))
            tau = min(records, key=lambda row: row["validation"])["tau"]
            (out / f"{label}_temperature.json").write_text(json.dumps(records, indent=2) + "\n")
            print(f"{label}: selected temperature {tau:g}", flush=True)
            result = fit_experts(head, starts["main"], train, validation, k, tau, EPOCHS, RNG + k)
            store(out / f"{label}_main.pt", result)
        elif stage == "route_checkpoints":
            previous = torch.load(out / f"{label}_main.pt", map_location="cpu", weights_only=True)
            if all((out / f"{label}_epoch{epoch}.pt").is_file() for epoch in range(1, EPOCHS + 1)):
                continue

            def checkpoint(result):
                store(out / f'{label}_epoch{result["epoch"]}.pt', result)

            fit_experts(head, starts["main"], train, validation, k, previous["tau"],
                        EPOCHS, RNG + k, checkpoint=checkpoint)
        else:
            previous = torch.load(out / f"{label}_main.pt", map_location="cpu", weights_only=True)
            tau = previous["tau"]
            for number, (fold, which) in enumerate(((a, "a"), (b, "b")), 1):
                fit_path = out / f"{label}_fit_{which}.pt"
                if fit_path.exists():
                    continue
                result = fit_experts(head, starts[f"fit_{which}"], take(d, fold), validation, k, tau,
                                     EPOCHS, RNG + k + 100 * number)
                store(fit_path, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=("main", "refit", "route_checkpoints"), required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.out, args.stage)
