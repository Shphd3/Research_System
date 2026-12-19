"""Teach a residual-key gate from factual gradients and the last bank update."""
from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from e1_model import ROUTES, ResidualKey


@dataclass
class Capture:
    layer: int
    adapter: ResidualKey
    records: list


@contextmanager
def capture(model, step):
    layer = (step - 1) % model.base.depth
    adapter = model.adapters[layer]
    assert isinstance(adapter, ResidualKey) and adapter.mode == 'split'
    captured = Capture(layer, adapter, [])

    def record(module, args, output):
        normalized, = args
        residual, probabilities, _, chosen = output
        residual.retain_grad()
        captured.records.append((normalized.detach(), residual, probabilities.detach(), chosen.detach()))

    handle = adapter.register_forward_hook(record)
    try:
        yield captured
    finally:
        handle.remove()


def adam_displacement(state, group):
    """Recover the last write to this parameter under the trainer's fixed-rate AdamW."""
    beta1, beta2 = group['betas']
    assert (beta1, beta2) == (.9, .95) and group['weight_decay'] == 0.
    assert not group['amsgrad']
    clock = int(state['step'].item())
    assert clock > 0
    first = state['exp_avg'].float()
    second = state['exp_avg_sq'].float()
    # Match the bias correction and epsilon placement of non-fused AdamW.
    denominator = second.sqrt() / math.sqrt(1. - beta2 ** clock) + group['eps']
    return first / denominator * (-float(group['lr']) / (1. - beta1 ** clock)), clock


def position_scores(h, g, private, displacement):
    """Return per-position current scores and the change due to the previous write."""
    def projections(features, matrices):
        return F.linear(features, matrices.flatten(0, 1)).unflatten(-1, (ROUTES - 1, -1))

    a, b = private.unbind(dim=1)
    da, db = displacement.unbind(dim=1)
    ah, bg = projections(h, a), projections(g, b)
    dah, dbg = projections(h, da), projections(g, db)
    current = -(ah * bg).sum(-1)
    # Expand now minus (now - displacement) in factor space.
    last = -(dah * bg + ah * dbg - dah * dbg).sum(-1)
    return current, last


def with_public(scores):
    return F.pad(scores, (1, 0))


def soft_targets(scores):
    rms = scores.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-16)
    return with_public(scores / rms).softmax(-1)


def selected_gain(scores, chosen, rolled):
    scores = with_public(scores)
    own = scores.gather(-1, chosen.unsqueeze(-1))
    other = scores.gather(-1, rolled.unsqueeze(-1))
    return float((own - other).sum())


def teach(captured, adapters, method, coefficient, cut):
    """Accumulate a detached teacher loss on one gate and report factual-route diagnostics."""
    assert method in ('last', 'current', 'shuffle')
    assert isinstance(adapters, torch.optim.AdamW)
    (h, residual, probabilities, chosen), = captured.records
    g = residual.grad
    private = captured.adapter.private
    gate = captured.adapter.gate
    assert h.ndim == 3 and g is not None and h.shape == residual.shape == g.shape
    assert probabilities.shape == (*h.shape[:-1], ROUTES) and chosen.shape == h.shape[:-1]
    assert private.ndim == 4 and private.shape[:2] == (ROUTES - 1, 2) and private.shape[-1] == h.shape[-1]
    group = adapters.param_groups[captured.layer]
    assert group['layer'] == captured.layer and any(param is private for param in group['params'])
    assert group['betas'] == (.9, .95) and group['weight_decay'] == 0. and not group['amsgrad']
    eligible = probabilities[..., 0] < cut
    count = int(eligible.sum())
    metrics = dict(transfer_raw=0., transfer_coefficient=float(coefficient), transfer_weighted=0.,
                   transfer_layer=captured.layer, transfer_eligible=count, transfer_supervised=0,
                   transfer_clock=0, transfer_acc=0., transfer_null_acc=0., transfer_gain=0.,
                   transfer_cur_gain=0., transfer_oracle=0., transfer_agree=0.)
    if private not in adapters.state:
        return metrics
    state = adapters.state[private]
    metrics['transfer_clock'] = int(state['step'].item())
    if not count:
        return metrics

    with torch.autocast(h.device.type, enabled=False):
        with torch.no_grad():
            displacement, clock = adam_displacement(state, group)
            assert displacement.shape == private.shape
            current, last = position_scores(h.float(), g.float(), private.float(), displacement)
            current_targets, last_targets = soft_targets(current), soft_targets(last)
            shuffled = last_targets.roll(1, dims=0)
            target = {'last': last_targets, 'current': current_targets, 'shuffle': shuffled}[method]
            last_top = last_targets.argmax(-1)
            current_top = current_targets.argmax(-1)
            rolled_choices = chosen.roll(1, dims=0)
            metrics.update(transfer_supervised=count, transfer_clock=clock,
                           transfer_acc=float((chosen == last_top).float().mean()),
                           transfer_null_acc=float((chosen == shuffled.argmax(-1)).float().mean()),
                           transfer_gain=selected_gain(last, chosen, rolled_choices),
                           transfer_cur_gain=selected_gain(current, chosen, rolled_choices),
                           transfer_oracle=float(with_public(last).amax(-1).sum()),
                           transfer_agree=float((last_top == current_top).float().mean()))
        with torch.enable_grad():
            logits = F.linear(h[eligible].float(), gate.weight.float(), gate.bias.float())
            raw = -(target[eligible] * logits.log_softmax(-1)).sum(-1).mean()
            weighted = raw * coefficient
            if coefficient:
                weighted.backward()
        metrics.update(transfer_raw=float(raw.detach()), transfer_weighted=float(weighted.detach()))
    return metrics
