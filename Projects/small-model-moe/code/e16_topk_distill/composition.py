"""Exhaustive subset routing for E=8 and alternating weighted low-rank regression."""
from itertools import combinations

import numpy as np
import torch

from replay import SEED
from function import gpu, predict, reduced_rank

E, SHARED = 8, 64
STEPS = 5
CONFIGS = ((1, 128), (2, 64), (4, 32), (1, 64), (3, 64), (4, 64))
COEF_PENALTY = .015


def option_table(k):
    subsets = np.array(list(combinations(range(E), k)))
    membership = np.eye(E, dtype=np.float32)[subsets].sum(1)
    return gpu(subsets), gpu(membership), subsets


def coefficient_system(gram, corr):
    """Vectorized Cholesky on small k-by-k positive definite systems."""
    k = corr.shape[-1]
    lower = torch.zeros_like(gram)
    linear = torch.zeros_like(corr)
    for i in range(k):
        for j in range(i):
            dot = (lower[..., i, :j] * lower[..., j, :j]).sum(-1)
            lower[..., i, j] = (gram[..., i, j] - dot) / lower[..., j, j]
        mag = lower[..., i, :i].square().sum(-1)
        lower[..., i, i] = (gram[..., i, i] - mag).clamp_min(1.e-9).sqrt()
        linear[..., i] = (corr[..., i] - (lower[..., i, :i] * linear[..., :i]).sum(-1)) / lower[..., i, i]
    alpha = torch.zeros_like(corr)
    for i in range(k - 1, -1, -1):
        dot = (lower[..., i + 1:, i] * alpha[..., i + 1:]).sum(-1)
        alpha[..., i] = (linear[..., i] - dot) / lower[..., i, i]
    return alpha


def choices(x, residual, experts, subsets, weight):
    """Return minimized costs up to a tokenwise constant, and all candidate coefficients."""
    costs, coefficients = [], []
    for start in range(0, len(x), 4096):
        xx, yy = x[start:start + 4096], residual[start:start + 4096]
        branch = torch.stack([predict(xx, factor) for factor in experts], dim=1)
        gram = branch @ branch.transpose(1, 2)
        corr = (branch @ yy.unsqueeze(-1)).squeeze(-1)
        scale = gram.diagonal(dim1=1, dim2=2).mean(1).clamp_min(.0001)
        subgram = gram[:, subsets[:, :, None], subsets[:, None, :]]
        subgram.diagonal(dim1=2, dim2=3).add_(COEF_PENALTY * scale[:, None, None])
        subcorr = corr[:, subsets]
        alpha = coefficient_system(subgram, subcorr)
        cost = -(alpha * subcorr).sum(-1) * weight[start:start + len(xx), None]
        if not torch.isfinite(cost).all():
            raise ValueError("Nonfinite subset costs")
        costs.append(cost)
        coefficients.append(alpha)
    return torch.cat(costs), torch.cat(coefficients)


def repair_balance(routes, costs, subsets, np_subsets, k):
    """Repair hard capacities by minimum-cost one-expert replacements."""
    routes = routes.clone()
    load = torch.bincount(subsets[routes].flatten(), minlength=E).cpu().numpy()
    mean = len(routes) * k / E
    lower, upper = int(np.ceil(.70 * mean)), int(np.floor(1.30 * mean))
    lookup = {tuple(s): j for j, s in enumerate(np_subsets)}
    table = np.full((E, E, len(subsets)), -1)
    for j, s in enumerate(np_subsets):
        for a in s:
            for b in set(range(E)) - set(s):
                table[a, b, j] = lookup[tuple(sorted(set(s) - {a} | {b}))]
    table = gpu(table)
    for _ in range(E * E * 4):
        a, b = int(np.argmax(load)), int(np.argmin(load))
        if load[a] <= upper and load[b] >= lower:
            break
        desired = int(max(load[a] - upper, lower - load[b], 1))
        replacements = table[a, b, routes]
        at = torch.nonzero(replacements >= 0).flatten()
        n = min(desired, len(at), int(load[a] - lower), int(upper - load[b]))
        if n <= 0:
            break
        extra = costs[at, replacements[at]] - costs[at, routes[at]]
        use = at[extra.topk(n, largest=False).indices]
        routes[use] = replacements[use]
        load[a] -= n
        load[b] += n
    if load.min() < lower or load.max() > upper:
        raise ValueError(f"Cannot satisfy expert capacities: {load} in [{lower},{upper}]")
    return routes


def select(costs, table, k, balanced, prices=None):
    subsets, membership, np_subsets = table
    if prices is not None:
        return (costs + membership @ prices).argmin(1), prices
    if not balanced:
        return costs.argmin(1), torch.zeros(E, device=costs.device)
    scale = (costs.amax(1) - costs.amin(1)).median().clamp_min(1.e-5)
    c = (costs - costs.amin(1, keepdim=True)) / scale
    prices = torch.zeros(E, device=c.device)
    target = k / E
    # Entropy-smoothed dual followed by a hard repair if any capacity is missed.
    for temperature in (.18, .06, .02):
        for _ in range(30):
            logits = -(c + membership @ prices) / temperature
            load = (logits.softmax(1).mean(0) @ membership)
            prices = prices + (load - target) * (temperature * 2)
    routes = (c + membership @ prices).argmin(1)
    loads = torch.bincount(subsets[routes].flatten(), minlength=E).float() / (len(routes) * target)
    if loads.min() < .70 or loads.max() > 1.30:
        routes = repair_balance(routes, costs, subsets, np_subsets, k)
    return routes, prices * scale


def route_coefficients(routes, choices_alpha, subsets):
    alpha = choices_alpha[torch.arange(len(routes), device=routes.device), routes]
    experts = subsets[routes]
    return torch.zeros((len(routes), E), device=alpha.device).scatter_(1, experts, alpha)


def mix(x, coefficients, experts):
    result = torch.zeros_like(x)
    for i, factor in enumerate(experts):
        result += coefficients[:, i, None] * predict(x, factor)
    return result


def choose_weight(y, center, mode, floor):
    if mode == "raw":
        return torch.ones(len(y), device=y.device)
    # Normalize by uncentered native MLP energy. A DEV-derived floor protects near-zero outputs.
    return (y.square().sum(1) + floor).reciprocal() * center


def fit_once(x, y, k, rank, mode, balanced=True):
    xm, ym = x.mean(0), y.mean(0)
    x, yy = x - xm, y - ym
    energy = y.square().sum(1)
    median = energy.median()
    floor = .01 * median + 1.e-6
    w = choose_weight(y, median, mode, floor)
    sw = w.sqrt()[:, None]
    shared = reduced_rank(x * sw, yy * sw, SHARED)
    resid = yy - predict(x, shared)
    # Initial quotas come from stable random balanced covers. Random local fits on disjoint
    # subsets then break symmetry before the first exact per-position subset selection.
    gen = torch.Generator(device=x.device).manual_seed(SEED + 11 * rank + k)
    perm = torch.randperm(len(x), device=x.device, generator=gen)
    experts = []
    for i in range(E):
        at = perm[i::E]
        experts.append(reduced_rank(x[at] * sw[at], resid[at] * sw[at], rank))
    options = option_table(k)
    trace = []
    for step in range(STEPS + 1):
        resid = yy - predict(x, shared)
        cost, all_alpha = choices(x, resid, experts, options[0], w)
        routes, price = select(cost, options, k, balanced)
        alpha = route_coefficients(routes, all_alpha, options[0])
        joint = mix(x, alpha, experts)
        errors = (resid - joint).square().mean(1)
        load = torch.bincount(options[0][routes].flatten(), minlength=E)
        trace.append(dict(step=step, mse=float(errors.mean()), weighted_mse=float((errors * w).mean()),
                          load=load.cpu().tolist()))
        if step == STEPS:
            break
        shared = reduced_rank(x * sw, (yy - joint) * sw, SHARED)
        resid = yy - predict(x, shared)
        for i in range(E):
            a = alpha[:, i, None]
            old = a * predict(x, experts[i])
            remaining = resid - joint + old
            active = a[:, 0] != 0
            if int(active.sum()) <= rank:
                continue
            experts[i] = reduced_rank((x * a * sw)[active], (remaining * sw)[active], rank)
            joint += a * predict(x, experts[i]) - old
    return dict(mu_x=xm, mu_y=ym, shared=shared, experts=experts, price=price,
                normalization_center=median, normalization_floor=floor, trace=trace)


def route_panel(x, y, fit, k, mode):
    xx = x - fit["mu_x"]
    baseline = predict(xx, fit["shared"]) + fit["mu_y"]
    weight = choose_weight(y, fit["normalization_center"], mode, fit["normalization_floor"])
    table = option_table(k)
    costs, coefficients = choices(xx, y - baseline, fit["experts"], table[0], weight)
    return xx, baseline, table, costs, coefficients
