"""E137 prefix-conditioned value-to-O rotation and optional old-write O gradient."""
from __future__ import annotations

import math
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

import engine
from e125_route import _check_base_arch
from per_layer import PerLayer, _apply_rotary
from pyramid import _disable_autocast


MODES = ('identity', 'cross', 'within', 'gain', 'shuffle')
LAYER_SETS = ('all', 'early', 'late', 'first', 'last')
_LAYER_MAP = {
    'all': (0, 1, 2, 3, 4, 5),
    'early': (0, 1, 2),
    'late': (3, 4, 5),
    'first': (0,),
    'last': (5,),
}
_native_build = engine.build


def options(mode: str, strength: float = 1.0, layers: str = 'all', old_write: int = 0) -> dict:
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    if layers not in LAYER_SETS:
        raise ValueError(f'layers must be one of {LAYER_SETS}, got {layers!r}')
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength <= 0.0:
        raise ValueError(f'strength must be finite and > 0, got {strength!r}')
    if not isinstance(old_write, (bool, int)) or old_write not in (0, 1):
        raise ValueError(f'old_write must be 0 or 1, got {old_write!r}')
    return dict(mode=mode, strength=float(strength), layers=layers, old_write=int(old_write))


def layer_indices(layers: str, depth: int = 6) -> tuple[int, ...]:
    if layers not in _LAYER_MAP:
        raise ValueError(f'layers must be one of {LAYER_SETS}, got {layers!r}')
    if depth != 6:
        raise ValueError(f'E137 supports depth == 6 only, got {depth}')
    return _LAYER_MAP[layers]


def rotate(z: torch.Tensor, t: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply 8 per-position 2x2 rotations (or gain) to 4-head value tensor z [B, T, 4, head_dim]."""
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    if z.ndim != 4:
        raise ValueError(f'z must be 4D [B, T, 4, head_dim], got shape {tuple(z.shape)}')
    B, T, H, head_dim = z.shape
    if H != 4 or head_dim < 4 or head_dim % 4 != 0:
        raise ValueError(f'z must have shape [B, T, 4, head_dim] with head_dim >= 4 and divisible by 4, got {tuple(z.shape)}')
    if t.shape != (B, T, 8):
        raise ValueError(f't must have shape {(B, T, 8)}, got {tuple(t.shape)}')
    if mode == 'identity':
        return z

    block = head_dim // 4
    t_use = torch.cat((t.new_zeros((B, 1, 8)), t[:, :-1, :]), dim=1) if mode == 'shuffle' else t
    work_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    with _disable_autocast(z.device):
        t_w = t_use.to(dtype=work_dtype)
        inv = torch.rsqrt(1.0 + t_w * t_w)
        if mode == 'gain':
            m_a = ((1.0 - t_w) * inv).to(dtype=z.dtype).reshape(B, T, 2, 4, 1)
            m_b = ((1.0 + t_w) * inv).to(dtype=z.dtype).reshape(B, T, 2, 4, 1)
        else:
            shape_t = (B, T, 4, 2, 1) if mode == 'within' else (B, T, 2, 4, 1)
            c = inv.to(dtype=z.dtype).reshape(shape_t)
            s = (t_w * inv).to(dtype=z.dtype).reshape(shape_t)

    if mode == 'within':
        z_pair = z.reshape(B, T, 4, 2, 2, block)
        a = z_pair[:, :, :, 0, :, :]
        b = z_pair[:, :, :, 1, :, :]
        a_out = a * c - b * s
        b_out = b * c + a * s
        return torch.stack((a_out, b_out), dim=3).reshape(B, T, 4, head_dim)

    z_pair = z.reshape(B, T, 2, 2, 4, block)
    a = z_pair[:, :, :, 0, :, :]
    b = z_pair[:, :, :, 1, :, :]
    if mode == 'gain':
        a_out = a * m_a
        b_out = b * m_b
    else:
        a_out = a * c - b * s
        b_out = b * c + a * s
    return torch.stack((a_out, b_out), dim=3).reshape(B, T, 4, head_dim)


class _OldWriteLinear(torch.autograd.Function):
    """Forward computes F.linear(z_new, weight); backward uses z_old for dW and native dz_new."""

    @staticmethod
    def forward(ctx, z_new: torch.Tensor, weight: torch.Tensor, z_old: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight, z_old)
        with _disable_autocast(z_new.device):
            return F.linear(z_new, weight)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        weight, z_old = ctx.saved_tensors
        dy_c = dy.to(dtype=weight.dtype)
        with _disable_autocast(dy.device):
            dz_new = torch.matmul(dy_c, weight) if ctx.needs_input_grad[0] else None
            if ctx.needs_input_grad[1]:
                dy_2d = dy_c.reshape(-1, dy_c.shape[-1])
                z_old_2d = z_old.to(dtype=weight.dtype).reshape(-1, z_old.shape[-1])
                dw = torch.matmul(dy_2d.transpose(0, 1), z_old_2d)
            else:
                dw = None
        return dz_new, dw, None


def old_write_linear(z_new: torch.Tensor, weight: torch.Tensor, z_old: torch.Tensor) -> torch.Tensor:
    """Apply linear projection on z_new while routing weight gradient through detached z_old."""
    w_cast = weight.to(dtype=z_new.dtype)
    return _OldWriteLinear.apply(z_new, w_cast, z_old.detach())


def _make_layer_forward(mode: str, strength: float, old_write: bool):
    def forward(
        self,
        h,
        topk,
        balance_bias=None,
        v_source=None,
        local_mask=None,
        q_source=None,
        k_source=None,
        q_condition=None,
        rotary=None,
        route_need=None,
        scales=None,
    ):
        assert topk == 2 and balance_bias is None and rotary is not None
        assert v_source is local_mask is q_source is k_source is q_condition is route_need is scales is None
        assert self.content_path == 'native'

        B, T, D = h.shape
        H, head_dim, E = self.heads, self.head_dim, self.experts

        h_norm = self.norm1(h)
        q = self.attn.q_proj(h_norm)
        k = self.attn.k_proj(h_norm)
        v = self.attn.v_proj(h_norm)

        qh = q.reshape(B, T, H, head_dim).transpose(1, 2)
        kh = k.reshape(B, T, H, head_dim).transpose(1, 2)
        vh = v.reshape(B, T, H, head_dim).transpose(1, 2)

        qh = _apply_rotary(qh, *rotary)
        kh = _apply_rotary(kh, *rotary)
        read = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)

        z = read.transpose(1, 2)
        work_dtype = torch.float64 if h_norm.dtype == torch.float64 else torch.float32
        with _disable_autocast(h_norm.device):
            t = torch.tanh(
                strength * F.linear(h_norm.to(dtype=work_dtype), self.e137_gate.to(dtype=work_dtype))
            )
        z_rot = rotate(z, t, mode)
        z_rot_flat = z_rot.reshape(B, T, D)
        if old_write and torch.is_grad_enabled():
            readback = old_write_linear(z_rot_flat, self.attn.o_proj.weight, z.reshape(B, T, D))
        else:
            readback = self.attn.o_proj(z_rot_flat)
        h = h + readback

        X = self.norm2(h)
        N = B * T
        router_dtype = torch.float64 if X.dtype == torch.float64 else torch.float32
        with _disable_autocast(X.device):
            scores = F.linear(X.to(dtype=router_dtype), self.router.weight.to(dtype=router_dtype))
            p_mean = scores.softmax(dim=-1).mean(dim=(0, 1))
            selected = scores.topk(topk, dim=-1, largest=True, sorted=False).indices
            top_weights = scores.gather(-1, selected).softmax(dim=-1)
            weights = torch.zeros_like(scores).scatter(-1, selected, top_weights)
            with torch.no_grad():
                mask = torch.zeros_like(scores).scatter_(-1, selected, 1.0)
                loads = mask.sum(dim=(0, 1)) / float(N * topk)
            aux = float(E) * (loads.detach() * p_mean).sum()

        x_exp = X.reshape(N, D).unsqueeze(0).expand(E, N, D)
        hidden = F.gelu(torch.bmm(x_exp, self.expert_w1))
        out = torch.bmm(hidden, self.expert_w2).transpose(0, 1).reshape(B, T, E, D)
        h = h + (out * weights.to(dtype=out.dtype).unsqueeze(-1)).sum(dim=-2)

        return h, aux, loads, weights, scores, v

    return forward


def _groups_with_e137(self):
    gp = PerLayer.groups(self)
    gates = [self.layers[idx].e137_gate for idx in self.e137_spec['layer_indices']]
    gp['router'] = [*gp['router'], *gates]
    return gp


def build(arch: dict):
    """Build native model when arch has no 'e137'; otherwise attach zero-init gates and forward."""
    if 'e137' not in arch:
        return _native_build(arch)
    spec_raw = arch['e137']
    if not isinstance(spec_raw, dict) or set(spec_raw) != {'mode', 'strength', 'layers', 'old_write'}:
        raise ValueError(
            f"arch['e137'] must be a dict with keys mode, strength, layers, old_write; got {spec_raw!r}"
        )
    spec = options(**spec_raw)
    native = {k: v for k, v in arch.items() if k != 'e137'}
    _check_base_arch(native)
    if native['heads'] != 4 or native['dim'] < 16 or native['dim'] % 16 != 0:
        raise ValueError(
            f"E137 requires heads=4 and dim >= 16 divisible by 16, got heads={native['heads']!r}, dim={native['dim']!r}"
        )
    model = _native_build(native)
    if spec['mode'] == 'identity':
        return model

    selected = layer_indices(spec['layers'], depth=model.depth)
    fn = _make_layer_forward(spec['mode'], spec['strength'], bool(spec['old_write']))
    for idx in selected:
        layer = model.layers[idx]
        layer.e137_gate = nn.Parameter(torch.zeros(8, model.dim))
        layer.forward = MethodType(fn, layer)
    model.e137_spec = dict(spec, layer_indices=list(selected))
    model.groups = MethodType(_groups_with_e137, model)
    return model
