"""E125 native Top-2 MoE forward gating and W2-only backward write controls."""
from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F

import engine
from per_layer import _apply_rotary
from pyramid import _disable_autocast


MODES = ('identity', 'temperature', 'attenuate', 'margin', 'write', 'inverse', 'flatwrite')
WRITE_MODES = frozenset({'write', 'inverse', 'flatwrite'})
LAYER_SETS = ('all', 'late')
_original_build = engine.build


def validate_spec(*, mode: str, value: float, layers: str) -> dict:
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    if layers not in LAYER_SETS:
        raise ValueError(f'layers must be one of {LAYER_SETS}, got {layers!r}')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'value must be finite real, got {value!r}')
    val = float(value)
    if mode == 'identity' and val != 1.0:
        raise ValueError(f'identity mode requires value == 1.0, got {value!r}')
    if mode in ('temperature', 'margin', 'write', 'inverse') and val <= 0.0:
        raise ValueError(f'{mode} mode requires value > 0, got {value!r}')
    if mode == 'attenuate' and not (0.0 < val <= 1.0):
        raise ValueError(f'attenuate mode requires 0 < value <= 1, got {value!r}')
    if mode == 'flatwrite' and not (0.0 <= val <= 1.0):
        raise ValueError(f'flatwrite mode requires 0 <= value <= 1, got {value!r}')
    return dict(mode=mode, value=val, layers=layers)


def layer_indices(layers: str, depth: int = 6) -> tuple[int, ...]:
    if layers not in LAYER_SETS:
        raise ValueError(f'layers must be one of {LAYER_SETS}, got {layers!r}')
    if depth != 6:
        raise ValueError(f'E125 supports depth == 6 only, got {depth}')
    return (0, 1, 2, 3, 4, 5) if layers == 'all' else (4, 5)


def _check_base_arch(arch: dict) -> None:
    if arch['engine'] != 'per_layer':
        raise ValueError(f"E125 requires engine='per_layer', got {arch['engine']!r}")
    if arch['depth'] != 6:
        raise ValueError(f"E125 requires depth=6, got {arch['depth']!r}")
    if arch['experts'] != 4:
        raise ValueError(f"E125 requires experts=4, got {arch['experts']!r}")
    if arch.get('topk', 2) != 2:
        raise ValueError(f"E125 requires topk=2, got {arch.get('topk')!r}")
    if arch['balance'] != 'aux':
        raise ValueError(f"E125 requires balance='aux', got {arch['balance']!r}")
    if arch['rotary'] is not True:
        raise ValueError(f"E125 requires rotary=True, got {arch['rotary']!r}")
    if arch.get('rotary_layers') not in (None, 'rrrrrr'):
        raise ValueError(f"E125 requires native rotary_layers, got {arch.get('rotary_layers')!r}")
    if arch.get('route', 'flat') != 'flat':
        raise ValueError(f"E125 requires route='flat', got {arch.get('route')!r}")
    if arch.get('match', 'gg') != 'gg':
        raise ValueError(f"E125 requires match='gg', got {arch.get('match')!r}")
    if arch.get('content_path', 'native') != 'native':
        raise ValueError(f"E125 requires content_path='native', got {arch.get('content_path')!r}")
    if arch.get('lexical', False):
        raise ValueError('E125 requires lexical=False')
    for forbidden in ('first_window', 'condition', 'coupling', 'relation', 'last_phase', 'scales', 'resolution'):
        if arch.get(forbidden) is not None:
            raise ValueError(f'E125 does not allow {forbidden}={arch[forbidden]!r}')


def _third_score(scores: torch.Tensor, selected_mask: torch.Tensor) -> torch.Tensor:
    """Return per-position maximum unselected logit [B, T, 1] with true autograd."""
    return scores.masked_fill(selected_mask, -torch.inf).amax(dim=-1, keepdim=True)


def _margin_factor(z: torch.Tensor, s3: torch.Tensor, value: float) -> torch.Tensor:
    """Return q_i = 1 - exp(-clamp_min(s_i - s3, 0) / value)."""
    margin = (z - s3).clamp_min(0.0)
    return -torch.expm1(-margin / value)


class _WeightedW2BMM(torch.autograd.Function):
    """Exact native bmm(h_exp, w2_cast) forward; scale only dW2 per (expert, token)."""

    @staticmethod
    def forward(ctx, h_exp: torch.Tensor, w2_cast: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
        coeff_cast = coeff.to(dtype=h_exp.dtype)
        ctx.save_for_backward(h_exp, w2_cast, coeff_cast)
        return torch.bmm(h_exp, w2_cast)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        h_exp, w2_cast, coeff_cast = ctx.saved_tensors
        dy = grad_y.to(dtype=h_exp.dtype)
        grad_h = torch.bmm(dy, w2_cast.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_w2 = torch.bmm(h_exp.transpose(1, 2), dy * coeff_cast) if ctx.needs_input_grad[1] else None
        return grad_h, grad_w2, None


def _make_layer_forward(mode: str, value: float):
    def forward(
        self,
        h: torch.Tensor,
        topk: int,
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
        assert topk == 2 and balance_bias is None
        assert v_source is None and local_mask is None and q_source is None and k_source is None
        assert q_condition is None and route_need is None and scales is None
        assert rotary is not None and self.content_path == 'native'

        B, T, D = h.shape
        H = self.heads
        d_h = self.head_dim
        E = self.experts

        h_norm = self.norm1(h)
        q = self.attn.q_proj(h_norm)
        k = self.attn.k_proj(h_norm)
        v = self.attn.v_proj(h_norm)

        qh = q.reshape(B, T, H, d_h).transpose(1, 2)
        kh = k.reshape(B, T, H, d_h).transpose(1, 2)
        vh = v.reshape(B, T, H, d_h).transpose(1, 2)

        cos, sin = rotary
        qh = _apply_rotary(qh, cos, sin)
        kh = _apply_rotary(kh, cos, sin)
        y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)
        readback = self.attn.o_proj(y.transpose(1, 2).reshape(B, T, D))
        h = h + readback

        X = self.norm2(h)
        router_dtype = torch.float64 if X.dtype == torch.float64 else torch.float32
        write_coeff = None
        n_tokens = B * T
        with _disable_autocast(X.device):
            scores = F.linear(
                X.to(dtype=router_dtype),
                self.router.weight.to(dtype=router_dtype),
            )
            probs = F.softmax(scores, dim=-1)
            p_mean = probs.mean(dim=(0, 1))

            top_idx = torch.topk(
                scores, k=topk, dim=-1, largest=True, sorted=False
            ).indices
            z = torch.gather(scores, dim=-1, index=top_idx)

            with torch.no_grad():
                selected = torch.zeros_like(scores)
                selected.scatter_(-1, top_idx, 1.0)
                loads = selected.sum(dim=(0, 1)) / float(n_tokens * topk)

            aux = float(E) * (loads.detach() * p_mean).sum()

            if mode == 'temperature':
                top_weights = F.softmax(z / value, dim=-1)
            elif mode == 'attenuate':
                top_weights = F.softmax(z, dim=-1) * value
            elif mode == 'margin':
                s3 = _third_score(scores, selected.bool())
                q_top = _margin_factor(z, s3, value)
                top_weights = F.softmax(z, dim=-1) * q_top
            else:
                top_weights = F.softmax(z, dim=-1)

            weights = torch.zeros_like(scores).scatter(
                dim=-1, index=top_idx, src=top_weights
            )

            if mode in WRITE_MODES and torch.is_grad_enabled():
                with torch.no_grad():
                    if mode == 'flatwrite':
                        write_coeff = scores.new_full((E, n_tokens, 1), value)
                    else:
                        s3 = _third_score(scores, selected.bool())
                        q_top = _margin_factor(z, s3, value)
                        c_top = q_top if mode == 'write' else (1.0 - q_top)
                        coeff_bte = torch.zeros_like(scores).scatter(
                            dim=-1, index=top_idx, src=c_top
                        )
                        write_coeff = coeff_bte.reshape(n_tokens, E).transpose(0, 1).unsqueeze(-1)

        x_exp = X.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
        h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
        if write_coeff is None:
            y_exp = torch.bmm(h_exp, self.expert_w2)
        else:
            w2_cast = self.expert_w2.to(dtype=h_exp.dtype)
            y_exp = _WeightedW2BMM.apply(h_exp, w2_cast, write_coeff)
        y_exp = y_exp.transpose(0, 1).reshape(B, T, E, D)
        moe_out = (y_exp * weights.to(dtype=y_exp.dtype).unsqueeze(-1)).sum(dim=-2)
        h = h + moe_out

        return h, aux, loads, weights, scores, v

    return forward


def bind_gates(model, *, mode: str, value: float, layers: str):
    """Bind E125 simplified forward onto selected layers without changing parameters."""
    spec = validate_spec(mode=mode, value=value, layers=layers)
    selected = layer_indices(spec['layers'], depth=model.depth)
    fn = _make_layer_forward(spec['mode'], spec['value'])
    for idx in selected:
        layer = model.layers[idx]
        layer.forward = types.MethodType(fn, layer)
    model.e125_spec = dict(spec, layer_indices=list(selected))
    return model


def build(arch: dict):
    """Build native model if arch has no 'e125' key; otherwise build native then bind E125 gates."""
    if 'e125' not in arch:
        return _original_build(arch)
    spec_raw = arch['e125']
    if not isinstance(spec_raw, dict) or set(spec_raw) != {'mode', 'value', 'layers'}:
        raise ValueError(f"arch['e125'] must be a dict with keys mode, value, layers; got {spec_raw!r}")
    spec = validate_spec(**spec_raw)
    base_arch = {k: v for k, v in arch.items() if k != 'e125'}
    _check_base_arch(base_arch)
    model = _original_build(base_arch)
    return bind_gates(model, **spec)
