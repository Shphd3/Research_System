"""Allocate expert writes using the local response to earlier weight updates."""
import math
from types import MethodType

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

import engine
from e125_route import _check_base_arch
from per_layer import _MoELayer, _apply_rotary
from pyramid import _disable_autocast


MODES = ('identity', 'actual', 'reverse', 'coin', 'mismatch', 'current', 'random')
SITES = ('w1', 'w2')
TOTALS = ('positions', 'both_positive', 'both_negative', 'conflict', 'transferred',
          'transfer_half_l1', 'first_changed', 'selected_score_sum', 'dose_score_difference')
_native_build = engine.build


def options(mode, site, layer, strength, write, teach, start, decay):
    assert mode in MODES and site in SITES
    assert 0 <= layer < 6 and 0 <= start <= 2048
    assert 0. <= strength <= 1. and write in (0, 1)
    assert math.isfinite(teach) and teach >= 0. and 0. <= decay < 1.
    return dict(mode=mode, site=site, layer=layer, strength=strength, write=write,
                teach=teach, start=start, decay=decay)


def _coin_sign(n, step):
    # Hash each position pair and give its two members opposite signs.
    positions = torch.arange(n, dtype=torch.int64, device=step.device)
    half = (n + 1) // 2
    key = ((positions % half) ^ (step * 0x9E3779B9)) & 0xFFFFFFFF
    for _ in range(2):
        key = ((key ^ (key >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    bit = (key ^ (key >> 16)) & 1
    return 1 - 2 * (bit ^ (positions >= half).long())


def transfer(scores, weights, selected, step, active, *, mode, strength):
    """Return signed mass transfers [expert, position] and pre-transfer diagnostics."""
    positive = (selected & (scores > 0)).sum(dim=0)
    negative = (selected & (scores < 0)).sum(dim=0)
    conflict = (positive == 1) & (negative == 1)
    first = weights.argmax(dim=0)
    dose = strength * weights.masked_fill(~selected, torch.inf).amin(dim=0)
    if mode == 'random':
        experts = torch.arange(weights.shape[0], device=weights.device)[:, None]
        direction = (2 * (experts == first).long() - 1) * _coin_sign(weights.shape[1], step)
        enabled = active
    else:
        direction = scores.sign()
        if mode == 'reverse':
            direction = -direction
        elif mode == 'coin':
            direction = direction * _coin_sign(weights.shape[1], step)
        enabled = active & conflict
    dq = torch.where(selected & enabled, dose * direction, 0.)
    return dq, positive, negative, conflict, first


def _local_score(x, delta, dy):
    response = torch.bmm(x, delta)
    scores = torch.zeros(dy.shape[:2], dtype=torch.float32, device=dy.device)
    # Bound FP32 scratch space while accumulating the output-channel inner product.
    for start in range(0, dy.shape[-1], 64):
        channels = slice(start, start + 64)
        products = dy[..., channels].float() * response[..., channels].float()
        scores.sub_(products.sum(dim=-1))
    return scores


def _record(totals, finite, scores, weights, selected, dq, positive, negative, conflict, first, active):
    moved = dq.abs().sum(dim=0) * .5
    values = torch.stack((weights.new_full((), weights.shape[1]), (positive == 2).sum(),
                          (negative == 2).sum(), conflict.sum(), (moved > 0).sum(), moved.sum(),
                          ((weights + dq).argmax(dim=0) != first).sum(),
                          torch.where(selected, scores, 0.).sum(), (dq * scores).sum()))
    totals.add_(torch.where(active, values, 0.))
    finite.logical_and_(~active | (scores.isfinite().all() & totals.isfinite().all()))


class _ResponseBMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, delta, weights, selected, local_scores, step, active, totals, finite, spec):
        ctx.save_for_backward(x, weight, delta, weights, selected, step, active)
        ctx.totals, ctx.finite, ctx.spec = totals, finite, spec
        with _disable_autocast(x.device):
            return torch.bmm(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight, delta, weights, selected, step, active = ctx.saved_tensors
        spec = ctx.spec
        with _disable_autocast(dy.device):
            scores = _local_score(x, delta, dy)
            dq, positive, negative, conflict, first = transfer(
                scores, weights, selected, step, active, mode=spec['mode'], strength=spec['strength'])
            _record(ctx.totals, ctx.finite, scores, weights, selected, dq, positive, negative, conflict, first, active)
            dx = torch.bmm(dy, weight.transpose(1, 2)) if ctx.needs_input_grad[0] else None
            dw = None
            if ctx.needs_input_grad[1]:
                write_dy = dy
                if spec['write']:
                    # Zero read mass cannot donate or receive a transfer.
                    divisor = torch.where(weights > 0, weights, 1.)
                    coeff = (1. + dq / divisor).unsqueeze(-1).to(dy.dtype)
                    write_dy = dy * coeff
                dw = torch.bmm(x.transpose(1, 2), write_dy)
            d_scores = None
            if ctx.needs_input_grad[5]:
                d_scores = dq.T * (-spec['teach'] / weights.shape[1])
        return dx, dw, None, None, None, d_scores, None, None, None, None, None


def _bmm_dtype(x):
    if x.dtype == torch.float64:
        return x.dtype
    # The device-argument autocast queries are unavailable in PyTorch 2.3.
    if x.device.type == 'cpu' and torch.is_autocast_cpu_enabled():
        return torch.get_autocast_cpu_dtype()
    if x.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    return x.dtype


def _response_bmm(layer, x, weight, weights, selected, local_scores):
    spec = layer.e138_spec
    dtype = _bmm_dtype(x)
    with torch.no_grad():
        current = weight.detach().float()
        delta = (current - layer.e138_prev).to(dtype)
        layer.e138_prev.lerp_(current, 1. - spec['decay'])
        step = layer.e138_steps.clone()
        active = (step >= spec['start']) & (step > 0)
        layer.e138_steps.add_(1)
        layer.e138_active_steps.add_(active)
        if spec['mode'] == 'mismatch':
            delta = delta.roll(1, dims=0)
        elif spec['mode'] == 'current':
            delta = current.to(dtype)
    return _ResponseBMM.apply(x.to(dtype), weight.to(dtype), delta, weights, selected,
                              local_scores, step, active, layer.e138_totals, layer.e138_finite, spec)


def _response_forward(self, h, topk, balance_bias, v_source=None, local_mask=None, q_source=None,
                      k_source=None, q_condition=None, rotary=None, route_need=None, scales=None):
    if not self.training or not torch.is_grad_enabled():
        return _MoELayer.forward(self, h, topk, balance_bias, v_source=v_source, local_mask=local_mask,
                                 q_source=q_source, k_source=k_source, q_condition=q_condition, rotary=rotary,
                                 route_need=route_need, scales=scales)
    assert topk == 2 and balance_bias is None and rotary is not None
    assert v_source is local_mask is q_source is k_source is q_condition is route_need is scales is None
    batch, span, dim = h.shape
    experts, heads, head_dim = self.experts, self.heads, self.head_dim
    h_norm = self.norm1(h)
    q = self.attn.q_proj(h_norm)
    k = self.attn.k_proj(h_norm)
    v = self.attn.v_proj(h_norm)
    qh, kh, vh = (value.reshape(batch, span, heads, head_dim).transpose(1, 2) for value in (q, k, v))
    qh, kh = _apply_rotary(qh, *rotary), _apply_rotary(kh, *rotary)
    read = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)
    h = h + self.attn.o_proj(read.transpose(1, 2).reshape(batch, span, dim))
    x = self.norm2(h)
    n = batch * span
    router_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    with _disable_autocast(x.device):
        scores = F.linear(x.to(router_dtype), self.router.weight.to(router_dtype))
        p_mean = scores.softmax(dim=-1).mean(dim=(0, 1))
        top_idx = scores.topk(topk, dim=-1, largest=True, sorted=False).indices
        top_weights = scores.gather(-1, top_idx).softmax(dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, top_idx, top_weights)
        with torch.no_grad():
            selected = torch.zeros_like(scores).scatter_(-1, top_idx, 1.)
            loads = selected.sum(dim=(0, 1)) / float(n * topk)
        aux = float(experts) * (loads.detach() * p_mean).sum()
        local_scores = None
        if self.e138_spec['teach']:
            local_scores = F.linear(x.detach().float(), self.router.weight.float()).reshape(n, experts)
    read_weights = weights.detach().reshape(n, experts).T.float()
    selected = selected.reshape(n, experts).T.bool()
    x_exp = x.reshape(n, dim).unsqueeze(0).expand(experts, n, dim)
    if self.e138_spec['site'] == 'w1':
        first = _response_bmm(self, x_exp, self.expert_w1, read_weights, selected, local_scores)
        y_exp = torch.bmm(F.gelu(first), self.expert_w2)
    else:
        hidden = F.gelu(torch.bmm(x_exp, self.expert_w1))
        y_exp = _response_bmm(self, hidden, self.expert_w2, read_weights, selected, local_scores)
    y_exp = y_exp.transpose(0, 1).reshape(batch, span, experts, dim)
    return h + (y_exp * weights.to(y_exp.dtype).unsqueeze(-1)).sum(dim=-2), aux, loads, weights, scores, v


def build(arch):
    if 'e138' not in arch:
        return _native_build(arch)
    spec = options(**arch['e138'])
    native = {key: value for key, value in arch.items() if key != 'e138'}
    _check_base_arch(native)
    model = _native_build(native)
    if spec['mode'] == 'identity':
        return model
    layer = model.layers[spec['layer']]
    layer.e138_spec = spec
    weight = getattr(layer, f'expert_{spec["site"]}')
    layer.register_buffer('e138_prev', weight.detach().float().clone())
    layer.register_buffer('e138_steps', torch.zeros((), dtype=torch.int64))
    layer.register_buffer('e138_active_steps', torch.zeros((), dtype=torch.int64))
    layer.register_buffer('e138_totals', torch.zeros(len(TOTALS), dtype=torch.float32))
    layer.register_buffer('e138_finite', torch.ones((), dtype=torch.bool))
    layer.forward = MethodType(_response_forward, layer)
    return model
