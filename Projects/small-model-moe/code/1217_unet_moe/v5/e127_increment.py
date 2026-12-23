"""E127 controls for writing or routing the current attention increment."""
import math
from types import MethodType

import torch
from torch.nn import functional as F

import engine
from e125_route import _check_base_arch
from per_layer import _MoELayer, _apply_rotary
from pyramid import _disable_autocast


MODES = ('identity', 'write', 'route', 'rotate', 'scalar', 'route_rotate', 'route_temp', 'lag')
WRITE_MODES = frozenset(('write', 'rotate', 'scalar', 'lag'))
LAYER_SETS = {'all': (1, 2, 3, 4, 5, 6), 'early': (1, 2, 3), 'late': (4, 5, 6)}
_original_build = engine.build


def validate_spec(*, mode, value, layers):
    if mode not in MODES or layers not in LAYER_SETS:
        raise ValueError(f'Invalid E127 mode or layer set: {mode!r}, {layers!r}')
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError('E127 value must be finite')
    if mode == 'identity':
        valid = value == 0
    elif mode in ('scalar', 'route_temp'):
        valid = value > 0
    else:
        valid = -1 <= value <= 3
    if not valid:
        raise ValueError(f'Invalid E127 value for {mode}: {value!r}')
    return dict(mode=mode, value=float(value), layers=layers)


def _work_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def increment_input(x, p, value, mode):
    """Norm-match each position in FP32, or FP64 for double inputs."""
    if value == 0:
        return x
    dtype = _work_dtype(x)
    x = x.to(dtype=dtype)
    delta = x - p.to(dtype=dtype)
    if mode in ('rotate', 'route_rotate'):
        delta = delta.roll(97, dims=-1)
    elif mode == 'lag':
        delta = torch.cat((torch.zeros_like(delta[:, :1]), delta[:, :-1]), dim=1)
    candidate = x + value * delta
    norm = torch.linalg.vector_norm(candidate, dim=-1, keepdim=True)
    usable = norm > torch.finfo(dtype).eps
    divisor = torch.where(usable, norm, 1.)
    target = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return torch.where(usable, candidate * (target / divisor), x)


class _WriteW1(torch.autograd.Function):
    """Use native BMM for the forward and input VJP. Replace only the weight VJP."""

    @staticmethod
    def forward(ctx, x_exp, weight, z):
        ctx.save_for_backward(weight, z)
        with _disable_autocast(x_exp.device):
            return torch.bmm(x_exp, weight)

    @staticmethod
    def backward(ctx, dy):
        weight, z = ctx.saved_tensors
        experts = weight.shape[0]
        with _disable_autocast(dy.device):
            dx = torch.bmm(dy, weight.transpose(1, 2)) if ctx.needs_input_grad[0] else None
            dw = None
            if ctx.needs_input_grad[1]:
                z_exp = z.reshape(-1, z.shape[-1]).unsqueeze(0).expand(experts, -1, -1)
                dw = torch.bmm(z_exp.transpose(1, 2), dy)
        return dx, dw, None


def _first_projection(x_exp, weight, z):
    device = x_exp.device.type
    dtype = x_exp.dtype
    if dtype != torch.float64:
        if hasattr(torch, 'get_autocast_dtype'):
            if torch.is_autocast_enabled(device):
                dtype = torch.get_autocast_dtype(device)
        elif device == 'cpu':
            if torch.is_autocast_cpu_enabled():
                dtype = torch.get_autocast_cpu_dtype()
        elif device == 'cuda' and torch.is_autocast_enabled():
            dtype = torch.get_autocast_gpu_dtype()
    return _WriteW1.apply(x_exp.to(dtype=dtype), weight.to(dtype=dtype), z.to(dtype=dtype))


def _increment_forward(self, h, topk, balance_bias=None, v_source=None, local_mask=None,
                       q_source=None, k_source=None, q_condition=None, rotary=None,
                       route_need=None, scales=None, *, mode, value):
    assert topk == 2 and balance_bias is None
    assert v_source is None and local_mask is None and q_source is None and k_source is None
    assert q_condition is None and route_need is None and scales is None
    assert rotary is not None and self.content_path == 'native'

    B, T, D = h.shape
    H, d_h, E = self.heads, self.head_dim, self.experts
    h_norm = self.norm1(h)
    q = self.attn.q_proj(h_norm)
    k = self.attn.k_proj(h_norm)
    v = self.attn.v_proj(h_norm)
    cos, sin = rotary
    qh = _apply_rotary(q.reshape(B, T, H, d_h).transpose(1, 2), cos, sin)
    kh = _apply_rotary(k.reshape(B, T, H, d_h).transpose(1, 2), cos, sin)
    vh = v.reshape(B, T, H, d_h).transpose(1, 2)
    y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)
    r = self.attn.o_proj(y.transpose(1, 2).reshape(B, T, D))
    residual = h + r
    X = self.norm2(residual)

    n_tokens = B * T
    router_dtype = _work_dtype(X)
    with _disable_autocast(X.device):
        router_x = X.to(dtype=router_dtype)
        if mode in ('route', 'route_rotate'):
            router_x = increment_input(X, self.norm2(h), value, mode)
        elif mode == 'route_temp':
            router_x = router_x / value
        scores = F.linear(router_x, self.router.weight.to(dtype=router_dtype))
        probs = F.softmax(scores, dim=-1)
        p_mean = probs.mean(dim=(0, 1))
        top_idx = torch.topk(scores, k=topk, dim=-1, largest=True, sorted=False).indices
        selected_scores = scores.gather(-1, top_idx)
        with torch.no_grad():
            selected = torch.zeros_like(scores).scatter_(-1, top_idx, 1.)
            loads = selected.sum(dim=(0, 1)) / float(n_tokens * topk)
        aux = float(E) * (loads.detach() * p_mean).sum()
        weights = torch.zeros_like(scores).scatter(-1, top_idx, F.softmax(selected_scores, dim=-1))

    x_exp = X.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
    if mode in WRITE_MODES:
        with torch.no_grad():
            if mode == 'scalar':
                Z = X.to(dtype=router_dtype) * value
            else:
                Z = increment_input(X, self.norm2(h), value, mode)
        first = _first_projection(x_exp, self.expert_w1, Z)
    else:
        first = torch.bmm(x_exp, self.expert_w1)
    y_exp = torch.bmm(F.gelu(first), self.expert_w2)
    y_exp = y_exp.transpose(0, 1).reshape(B, T, E, D)
    moe_out = (y_exp * weights.to(dtype=y_exp.dtype).unsqueeze(-1)).sum(dim=-2)
    return residual + moe_out, aux, loads, weights, scores, v


def _layer_forward(mode, value):
    neutral_value = 1. if mode in ('scalar', 'route_temp') else 0.
    bypass = mode != 'identity' and value == neutral_value
    write = mode in WRITE_MODES

    def forward(self, h, *args, **kwargs):
        if bypass or (write and not torch.is_grad_enabled()):
            return _MoELayer.forward(self, h, *args, **kwargs)
        return _increment_forward(self, h, *args, **kwargs, mode=mode, value=value)

    return forward


def build(arch):
    """Build the recorded E127 architecture with the original parameter layout."""
    if 'e127' not in arch:
        return _original_build(arch)
    spec = validate_spec(**arch['e127'])
    native = {key: value for key, value in arch.items() if key != 'e127'}
    _check_base_arch(native)
    model = _original_build(native)
    selected = LAYER_SETS[spec['layers']]
    forward = _layer_forward(spec['mode'], spec['value'])
    for number in selected:
        layer = model.layers[number - 1]
        layer.forward = MethodType(forward, layer)
    model.e127_spec = dict(spec, layer_indices=list(selected))
    return model
