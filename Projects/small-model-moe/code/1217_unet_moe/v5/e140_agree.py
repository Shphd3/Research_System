"""Adjust the mixture of the two experts selected by the native router."""
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

import engine
from e125_route import _check_base_arch
from e137_path import LAYER_SETS, layer_indices
from e138_response import _bmm_dtype
from per_layer import PerLayer, _apply_rotary
from pyramid import _disable_autocast


MODES = ('identity', 'response', 'prefix', 'context', 'disagree', 'roll', 'raw')
_native_build = engine.build


def options(mode='response', strength=1., layers='all', old_write=0):
    if mode not in MODES or layers not in LAYER_SETS:
        raise ValueError('Invalid E140 mode or layer selection')
    if not math.isfinite(strength) or strength < 0:
        raise ValueError('E140 strength must be finite and nonnegative')
    if old_write not in (0, 1):
        raise ValueError('E140 old_write must be 0 or 1')
    return dict(mode=mode, strength=strength, layers=layers, old_write=old_write)


def _normalize(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.e-6)


def pair_correction(x, pair, logits, gate, *, mode, strength):
    """Score the first member of an ordered pair relative to its second member."""
    if mode == 'identity':
        return torch.zeros_like(logits[..., 0])
    with _disable_autocast(x.device):
        dtype = logits.dtype
        u, v = gate.to(dtype).unbind(0)
        r = _normalize(x.detach().to(dtype))
        if mode == 'prefix':
            first, second = logits.detach().unbind(-1)
            value = (first - second).sign() * (r * u + (r.square() - 1.) * v).sum(dim=-1)
        else:
            a, b = pair.detach().to(dtype).unbind(-2)
            d = (a - b) * .5
            if mode != 'raw':
                d = _normalize(d)
            if mode == 'roll':
                d = d.roll(x.shape[-1] // 2, dims=-1)
            if mode == 'context':
                feature = r * u
            else:
                c = _normalize((a + b) * .5)
                feature = c * v if mode == 'disagree' else r * u + c * v
            value = (d * feature).sum(dim=-1)
        return value * (strength / math.sqrt(x.shape[-1]))


def pair_weights(x, pair, logits, gate, *, mode, strength):
    with _disable_autocast(logits.device):
        s = pair_correction(x, pair, logits, gate, mode=mode, strength=strength)
        shift = s * .5
        return (logits + torch.stack((shift, -shift), dim=-1)).softmax(dim=-1)


class _OldWriteBMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, write):
        ctx.save_for_backward(x, weight)
        ctx.write = write
        with _disable_autocast(x.device):
            return torch.bmm(x, weight)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        with _disable_autocast(dy.device):
            dx = torch.bmm(dy, weight.transpose(1, 2)) if ctx.needs_input_grad[0] else None
            dw = None
            if ctx.needs_input_grad[1]:
                scaled = (dy * ctx.write['ratio']).to(dy.dtype)
                dw = torch.bmm(x.transpose(1, 2), scaled)
        return dx, dw, None


def _project(x, weight, write):
    if write is None:
        return torch.bmm(x, weight)
    dtype = _bmm_dtype(x)
    return _OldWriteBMM.apply(x.to(dtype), weight.to(dtype), write)


@torch.no_grad()
def _write_ratio(p, q, indices, scores, activation_dtype):
    # Measure the ratio after the same cast used to mix activations. This
    # accounts for BF16 rounding, including a probability rounded to zero.
    p = p.to(activation_dtype).float()
    q = q.to(activation_dtype).float()
    valid = (p != 0) & (q != 0)
    ratio = torch.where(valid, p / torch.where(valid, q, 1.), 1.)
    return torch.ones_like(scores, dtype=torch.float32).scatter(-1, indices, ratio).flatten(0, 1).T.unsqueeze(-1)


def _make_forward(mode, strength, old_write):
    def forward(self, h, topk, balance_bias, v_source=None, local_mask=None, q_source=None,
                k_source=None, q_condition=None, rotary=None, route_need=None, scales=None):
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
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with _disable_autocast(x.device):
            scores = F.linear(x.to(dtype), self.router.weight.to(dtype))
            p_mean = scores.softmax(dim=-1).mean(dim=(0, 1))
            indices = scores.topk(topk, dim=-1, largest=True, sorted=False).indices
            logits = scores.gather(-1, indices)
            with torch.no_grad():
                mask = torch.zeros_like(scores).scatter_(-1, indices, 1.)
                loads = mask.sum(dim=(0, 1)) / float(n * topk)
            aux = float(experts) * (loads.detach() * p_mean).sum()

        write = {} if old_write and torch.is_grad_enabled() else None
        x_exp = x.reshape(n, dim).unsqueeze(0).expand(experts, n, dim)
        hidden = F.gelu(_project(x_exp, self.expert_w1, write))
        outputs = _project(hidden, self.expert_w2, write).transpose(0, 1).reshape(batch, span, experts, dim)
        pair = None if mode == 'prefix' else outputs.detach().gather(
            -2, indices.unsqueeze(-1).expand(batch, span, topk, dim))
        adjusted = pair_weights(x, pair, logits, self.e140_gate, mode=mode, strength=strength)
        weights = torch.zeros_like(scores).scatter(-1, indices, adjusted)
        if write is not None:
            with _disable_autocast(x.device), torch.no_grad():
                write['ratio'] = _write_ratio(logits.softmax(dim=-1), adjusted, indices, scores, outputs.dtype)
        mixed = (outputs * weights.to(outputs.dtype).unsqueeze(-1)).sum(dim=-2)
        return h + mixed, aux, loads, weights, scores, v

    return forward


def _groups(self):
    groups = PerLayer.groups(self)
    groups['router'].extend(self.layers[idx].e140_gate for idx in self.e140_layers)
    return groups


def build(arch):
    if 'e140' not in arch:
        return _native_build(arch)
    spec = options(**arch['e140'])
    native = {key: value for key, value in arch.items() if key != 'e140'}
    _check_base_arch(native)
    model = _native_build(native)
    if spec['mode'] == 'identity':
        return model
    model.e140_layers = layer_indices(spec['layers'], depth=model.depth)
    forward = _make_forward(spec['mode'], spec['strength'], spec['old_write'])
    for idx in model.e140_layers:
        layer = model.layers[idx]
        layer.e140_gate = nn.Parameter(layer.router.weight.new_zeros(2, model.dim))
        layer.forward = MethodType(forward, layer)
    model.groups = MethodType(_groups, model)
    return model
