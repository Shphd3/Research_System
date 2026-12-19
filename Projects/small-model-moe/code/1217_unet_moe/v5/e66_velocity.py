"""Teach native FFN routers from the previous factual W2 write.

Wrap the factual mix forward in capture(), call record() once per layer,
then call apply() after total.backward() and before clipping and AdamW.
The caller owns the real optimizer step and calls this only during mix.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math

import torch
from torch.nn import functional as F
from torch.optim import _functional as optim_functional


METHODS = ('fresh', 'current', 'last', 'momentum', 'shuffle', 'reverse')
EXPERTS, BATCH, SPAN, STRIDE = 4, 16, 256, 8
TURN = .5
_ACTIVE = ContextVar('e66_velocity_capture', default=None)


@dataclass
class Capture:
    model: torch.nn.Module
    optimizer: torch.optim.AdamW
    tokens: torch.Tensor
    common: torch.Tensor
    step: int
    method: str
    enabled: bool
    records: dict = field(default_factory=dict)


def previous_write(model, step):
    history = getattr(model, '_e66_previous_write', None)
    if step == 1:
        assert history is None, 'E66 mix history already exists'
        return None
    assert history is not None and history[0] == step - 1, 'E66 requires the immediately preceding mix step'
    return history[1]


@contextmanager
def capture(model, optimizer, tokens, common, step, method):
    assert method in METHODS and step >= 1
    enabled = model.training and torch.is_grad_enabled()
    cap = Capture(model, optimizer, tokens, common, step, method, enabled)
    if enabled:
        assert tokens.shape == (BATCH, SPAN)
        assert isinstance(optimizer, torch.optim.AdamW)
        previous_write(model, step)
    context = _ACTIVE.set(cap if enabled else None)
    try:
        yield cap
    finally:
        _ACTIVE.reset(context)


def record(layer, x, output, routes):
    cap = _ACTIVE.get()
    if cap is None or not cap.model.training or not layer.training or not torch.is_grad_enabled():
        return
    if layer not in cap.model.base.layers:
        return
    assert layer not in cap.records, 'E66 expects one factual FFN call per layer'
    assert x.shape == output.shape and x.shape[:2] == cap.tokens.shape
    assert routes.shape == (*cap.tokens.shape, 2)
    output.retain_grad()
    start = (cap.step - 2) % STRIDE
    cap.records[layer] = (x.detach()[:, start::STRIDE].contiguous(), output,
                          routes.detach()[:, start::STRIDE].contiguous())


@torch.no_grad()
def adamw_zero(weight, state, group):
    """Run the same AdamW backend on private copies with an explicit zero gradient."""
    shadow = weight.detach().clone()
    first, second = (state[key].clone() for key in ('exp_avg', 'exp_avg_sq'))
    step = state['step'].clone()
    beta1, beta2 = group['betas']
    amsgrad = group['amsgrad']
    maximum = [state['max_exp_avg_sq'].clone()] if amsgrad else []
    optim_functional.adamw(
        [shadow], [torch.zeros_like(shadow)], [first], [second], maximum, [step],
        foreach=group['foreach'], capturable=group['capturable'], fused=group['fused'],
        amsgrad=amsgrad, beta1=beta1, beta2=beta2, lr=group['lr'], weight_decay=group['weight_decay'],
        eps=group['eps'], maximize=group['maximize'],
    )
    return shadow


def write_matrix(now, old, zero, method):
    if method == 'current':
        return now
    if method == 'last':
        return now - old
    if method == 'momentum':
        return zero - old
    if method == 'reverse':
        return zero - now
    assert method in ('fresh', 'shuffle')
    return now - zero


def pair_rows(rows):
    return rows.reshape(-1, 2, *rows.shape[1:]).flip(1).reshape_as(rows)


def paired_mask(primary, common):
    return (primary == pair_rows(primary)) & (common == pair_rows(common))


@torch.no_grad()
def teacher_scores(x, g, w1, matrix):
    """Evaluate two local matrix products for all candidates at every sampled slot."""
    batch, sites, width = x.shape
    with torch.autocast(x.device.type, enabled=False):
        tokens = x.reshape(-1, width).float().unsqueeze(0).expand(EXPERTS, -1, -1)
        h = F.gelu(torch.bmm(tokens, w1.float()))
        dy = torch.bmm(h, matrix.float())
        return -(dy * g.reshape(-1, width).float()).sum(-1).T.reshape(batch, sites, EXPERTS)


def normalized_teacher(scores, primary):
    alternatives = torch.arange(EXPERTS, device=primary.device) != primary.unsqueeze(-1)
    alternate_scores = scores.masked_fill(~alternatives, 0.)
    mean = alternate_scores.sum(-1, keepdim=True) / (EXPERTS - 1)
    centered = (scores - mean).masked_fill(~alternatives, 0.)
    rms = torch.linalg.vector_norm(centered, dim=-1, keepdim=True) / math.sqrt(EXPERTS - 1)
    unit = centered / torch.where(rms > 0, rms, 1.)
    return unit, rms.squeeze(-1)


def rotate_gradient(gradient, teacher, has_pairs):
    """Return the gradient, diagnostics, and mutually exclusive skip flags."""
    # Use FP64 for the projection and norm check. The teacher matmuls are FP32.
    g, s = gradient.double(), teacher.double()
    gn, sn = g.norm(), s.norm()
    g_unit = g / torch.where(gn > 0, gn, 1.)
    s_unit = s / torch.where(sn > 0, sn, 1.)
    cos = (g_unit * s_unit).sum()
    orthogonal = s_unit - cos * g_unit
    orthogonal_norm = orthogonal.norm()
    no_pairs = ~has_pairs
    zero_grad = has_pairs & gn.eq(0)
    zero_teacher = has_pairs & gn.ne(0) & sn.eq(0)
    comparable = has_pairs & gn.ne(0) & sn.ne(0)
    collinear = comparable & (orthogonal_norm <= 8 * torch.finfo(torch.float32).eps)
    active = comparable & ~collinear
    direction = orthogonal / torch.where(active, orthogonal_norm, 1.)
    turned = ((g + TURN * gn * direction) / math.sqrt(1. + TURN ** 2)).to(gradient.dtype)
    result = torch.where(active, turned, gradient)
    return result, (active, comparable, cos, (result.double().norm() - gn).abs(),
                    no_pairs, zero_grad, zero_teacher, collinear)


COUNT_FIELDS = ('active', 'sampled', 'matched', 'agree_n', 'warmup', 'no_pairs',
                'zero_grad', 'zero_teacher', 'collinear')
VALUE_FIELDS = ('norm_error', 'cos', 'agree', 'teacher_rms')


@torch.no_grad()
def apply(cap):
    """Replace only each router's accumulated gradient and prepare the next W2 shadow."""
    result = {f'e66_{key}': 0 for key in COUNT_FIELDS}
    result.update({f'e66_{key}': 0. for key in VALUE_FIELDS})
    if not cap.enabled:
        return result
    assert cap.model.training
    previous = previous_write(cap.model, cap.step)
    layers = cap.model.base.layers
    assert set(cap.records) == set(layers), 'E66 is missing factual layer records'
    groups = {p: group for group in cap.optimizer.param_groups for p in group['params']}
    states = [cap.optimizer.state[layer.expert_w2] for layer in layers]
    assert all(cap.records[layer][1].grad is not None and layer.router.weight.grad is not None
               and layer.expert_w2.grad is not None for layer in layers), 'Call E66 after backward'
    if previous is not None:
        advanced = [state['step'] == previous[layer][2] + 1 for layer, state in zip(layers, states, strict=True)]
        assert bool(torch.stack(advanced).all()), 'E66 requires exactly one intervening AdamW step per layer'
    start = (cap.step - 2) % STRIDE
    common = cap.common[cap.tokens[:, start::STRIDE]]
    pending, stats = {}, []
    with torch.autocast(cap.tokens.device.type, enabled=False):
        for layer, state in zip(layers, states, strict=True):
            now = layer.expert_w2.detach()
            pending[layer] = (now.clone(), adamw_zero(now, state, groups[layer.expert_w2]), state['step'].clone())
            if previous is None:
                continue
            old, zero, _ = previous[layer]
            x, output, routes = cap.records[layer]
            g = output.grad[:, start::STRIDE]
            matrix = write_matrix(now.float(), old.float(), zero.float(), cap.method)
            scores = teacher_scores(x, g, layer.expert_w1, matrix)
            primary, second = routes.unbind(-1)
            matched = paired_mask(primary, common)
            if cap.method == 'shuffle':
                scores = pair_rows(scores)
            teacher, rms = normalized_teacher(scores, primary)
            local = teacher.masked_fill(~matched.unsqueeze(-1), 0.).reshape(-1, EXPERTS)
            target = -(local.T @ x.flatten(0, 1).float())
            native = layer.router.weight.grad
            replacement, (active, comparable, cos, error, no_pairs, zero_grad, zero_teacher, collinear) = (
                rotate_gradient(native, target, matched.any()))
            native.copy_(replacement)
            peak, best = teacher.max(-1)
            eligible = matched & peak.gt(0)
            agreement = eligible & second.eq(best)
            stats.append(torch.stack((active, matched.sum(), eligible.sum(), agreement.sum(), comparable, cos,
                                      error, rms.double().square().masked_fill(~matched, 0.).sum(),
                                      no_pairs, zero_grad, zero_teacher, collinear)))
    cap.model._e66_previous_write = (cap.step, pending)
    cap.records.clear()
    if previous is None:
        result['e66_warmup'] = len(layers)
        return result
    totals = torch.stack(stats)
    active, matched, agree_n, agree, cos_n, cos, _, rms_sq, no_pairs, zero_grad, zero_teacher, collinear = (
        totals.sum(0).tolist())
    # First positive maximum wins ties by expert ID. Zero teachers do not enter agreement.
    result.update(e66_active=int(active), e66_sampled=len(layers) * common.numel(), e66_matched=int(matched),
                  e66_agree_n=int(agree_n), e66_norm_error=float(totals[:, 6].max()),
                  e66_cos=cos / cos_n if cos_n else 0., e66_agree=agree / agree_n if agree_n else 0.,
                  e66_teacher_rms=math.sqrt(rms_sq / matched) if matched else 0., e66_no_pairs=int(no_pairs),
                  e66_zero_grad=int(zero_grad), e66_zero_teacher=int(zero_teacher), e66_collinear=int(collinear))
    return result
