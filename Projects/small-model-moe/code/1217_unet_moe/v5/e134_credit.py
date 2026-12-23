"""Use completed batches to assign training credit on a native Top-2 forward."""
import math
from types import MethodType

import torch
from torch.nn import functional as F

import engine
from e125_route import _check_base_arch
from per_layer import _MoELayer, _apply_rotary
from pyramid import _disable_autocast


MODES = ('identity', 'residual', 'rotate', 'raw', 'reverse', 'shuffle')
DECAY = .984375
TOTALS = ('write_half_l1', 'native_score', 'teacher_score', 'first_changed')
_native_build = engine.build
_native_objective = engine.objective


def options(mode, strength, start, layer, write, teach):
    assert mode in MODES and 0 <= start <= 2048 and 0 <= layer < 6
    assert math.isfinite(strength) and strength > 0.
    assert 0. <= write <= 1. and math.isfinite(teach) and teach >= 0.
    return dict(mode=mode, strength=strength, start=start, layer=layer, write=write, teach=teach)


@torch.no_grad()
def score(probabilities, labels, weights, observed, predicted, *, mode, strength, active):
    residual = (observed + 4.).log()
    if mode != 'raw':
        residual = residual - (predicted + 4.).log()
    bias = (residual - residual.mean(dim=0, keepdim=True)).clamp(-1.5, 1.5)
    if mode == 'rotate':
        bias = bias.roll(1, dims=0)
    gain = bias[:, labels].T - (probabilities @ bias.exp().T).log()
    if mode == 'reverse':
        gain = -gain
    elif mode == 'shuffle':
        gain = gain.roll(len(labels) // 2, dims=0)
    q = (strength * gain).clamp(-3., 3.).exp()
    ratio = q / (weights * q).sum(dim=1, keepdim=True)
    return gain, torch.where(active, ratio, 1.)


@torch.no_grad()
def credit_batch(model, logits, labels, weights):
    spec = model.e134_spec
    with _disable_autocast(logits.device):
        p = logits.detach().float().softmax(dim=-1)
        observed, predicted = model.e134_observed, model.e134_predicted
        steps = model.e134_steps
        active = (steps >= spec['start']) & (steps > 0)
        gain, ratio = score(p, labels, weights, observed, predicted, mode=spec['mode'],
                            strength=spec['strength'], active=active)
        teacher = weights * ratio
        coeff = torch.where(weights > 0, 1. + spec['write'] * (ratio - 1.), 1.)
        written = weights * coeff
        totals = torch.stack((.5 * (written - weights).abs().sum(), (weights * gain).sum(),
                              (teacher * gain).sum(), (written.argmax(1) != weights.argmax(1)).sum().float()))
        model.e134_totals.add_(torch.where(active, totals, 0.))
        model.e134_active_steps.add_(active)
        model.e134_active_tokens.add_(active * len(labels))

        # The scoring table used above contains only completed earlier batches.
        observed.mul_(DECAY).index_add_(1, labels, weights.T)
        predicted.mul_(DECAY).addmm_(weights.T, p)
        model.e134_finite.logical_and_(observed.isfinite().all() & predicted.isfinite().all())
        steps.add_(1)
    return coeff.T.unsqueeze(-1), teacher


class _CreditW2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, batch):
        ctx.save_for_backward(hidden, weight)
        ctx.batch = batch
        with _disable_autocast(hidden.device):
            return torch.bmm(hidden, weight)

    @staticmethod
    def backward(ctx, dy):
        hidden, weight = ctx.saved_tensors
        coeff = ctx.batch['coeff'].to(dtype=dy.dtype)
        with _disable_autocast(dy.device):
            dx = torch.bmm(dy, weight.transpose(1, 2)) if ctx.needs_input_grad[0] else None
            dw = torch.bmm(hidden.transpose(1, 2), dy * coeff) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def _credit_forward(self, h, topk, balance_bias, v_source=None, local_mask=None, q_source=None,
                    k_source=None, q_condition=None, rotary=None, route_need=None, scales=None):
    batch = self._e134_batch
    if batch is None or not self.training or not torch.is_grad_enabled():
        return _MoELayer.forward(self, h, topk, balance_bias, v_source=v_source, local_mask=local_mask,
                                 q_source=q_source, k_source=k_source, q_condition=q_condition, rotary=rotary,
                                 route_need=route_need, scales=scales)
    assert topk == 2 and balance_bias is None and rotary is not None
    assert v_source is local_mask is q_source is k_source is q_condition is route_need is scales is None
    B, T, D = h.shape
    H, head_dim, E = self.heads, self.head_dim, self.experts
    h_norm = self.norm1(h)
    q, k, v = self.attn.q_proj(h_norm), self.attn.k_proj(h_norm), self.attn.v_proj(h_norm)
    qh, kh, vh = (value.reshape(B, T, H, head_dim).transpose(1, 2) for value in (q, k, v))
    qh, kh = _apply_rotary(qh, *rotary), _apply_rotary(kh, *rotary)
    read = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)
    h = h + self.attn.o_proj(read.transpose(1, 2).reshape(B, T, D))
    X = self.norm2(h)
    N = B * T
    with _disable_autocast(X.device):
        scores = F.linear(X.float(), self.router.weight.float())
        p_mean = scores.softmax(dim=-1).mean(dim=(0, 1))
        selected = scores.topk(topk, dim=-1, largest=True, sorted=False).indices
        top_weights = scores.gather(-1, selected).softmax(dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, selected, top_weights)
        with torch.no_grad():
            mask = torch.zeros_like(scores).scatter_(-1, selected, 1.)
            loads = mask.sum(dim=(0, 1)) / float(N * topk)
        aux = float(E) * (loads.detach() * p_mean).sum()
    x = X.reshape(N, D)
    batch['weights'], batch['X'] = weights.detach().reshape(N, E), x.detach()
    hidden = F.gelu(torch.bmm(x.unsqueeze(0).expand(E, N, D), self.expert_w1))
    if batch['write']:
        out = _CreditW2.apply(hidden, self.expert_w2.to(dtype=hidden.dtype), batch)
    else:
        out = torch.bmm(hidden, self.expert_w2)
    out = out.transpose(0, 1).reshape(B, T, E, D)
    return h + (out * weights.to(out.dtype).unsqueeze(-1)).sum(dim=-2), aux, loads, weights, scores, v


def router_term(router, x, weights, teacher, strength):
    with _disable_autocast(x.device):
        scores = F.linear(x.detach().float(), router.weight.float())
        difference = (weights - teacher).detach()
        return (scores - scores.detach()).mul(difference).sum() * (strength / len(x))


def objective(cfg, model, x, y):
    spec = cfg['arch']['e134']
    if spec['mode'] == 'identity' or not model.training or not torch.is_grad_enabled():
        return _native_objective(cfg, model, x, y)
    layer = model.layers[spec['layer']]
    batch = {'write': spec['write']}
    layer._e134_batch = batch
    try:
        with torch.autocast('cuda', torch.bfloat16, enabled=cfg['bf16']):
            output = model(x)
            logits = output['logits'].flatten(0, 1)
            labels = y.reshape(-1)
            ce = F.cross_entropy(logits, labels, ignore_index=-100)
            aux = output['aux']
            total = ce + cfg['lb'] * aux
        batch['coeff'], teacher = credit_batch(model, logits, labels, batch['weights'])
        if spec['teach']:
            total = total + router_term(layer.router, batch['X'], batch['weights'], teacher, spec['teach'])
        return total, ce, aux, output['loads'], []
    finally:
        layer._e134_batch = None


def build(arch):
    if 'e134' not in arch:
        return _native_build(arch)
    spec = options(**arch['e134'])
    native = {key: value for key, value in arch.items() if key != 'e134'}
    _check_base_arch(native)
    model = _native_build(native)
    if spec['mode'] == 'identity':
        return model
    model.e134_spec = spec
    for name in ('observed', 'predicted'):
        model.register_buffer(f'e134_{name}', torch.zeros(model.experts, model.vocab, dtype=torch.float32))
    for name in ('steps', 'active_steps', 'active_tokens'):
        model.register_buffer(f'e134_{name}', torch.zeros((), dtype=torch.int64))
    model.register_buffer('e134_totals', torch.zeros(len(TOTALS), dtype=torch.float32))
    model.register_buffer('e134_finite', torch.ones((), dtype=torch.bool))
    layer = model.layers[spec['layer']]
    layer._e134_batch = None
    layer.forward = MethodType(_credit_forward, layer)
    return model
