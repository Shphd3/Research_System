"""Condition a layer on the preceding layer's realized prefix responses."""
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

import engine
from e125_route import _check_base_arch
from e137_path import old_write_linear
from e138_response import _bmm_dtype
from per_layer import PerLayer, _apply_rotary
from pyramid import _disable_autocast


MODES = ('identity', 'align', 'turn', 'prev', 'gap', 'word', 'average', 'input', 'current')
SITES = ('k', 'q', 'v', 'router')
LAYERS = {'all': (1, 2, 3, 4, 5), 'early': (1, 2), 'late': (3, 4, 5),
          'fifth': (4,), 'last': (5,)}
_PAIR_MODES = frozenset(('align', 'turn', 'prev', 'gap', 'average'))
_WORD_MODES = frozenset(('align', 'turn', 'prev', 'word'))
_native_build = engine.build


def options(mode='align', site='k', layers='all', strength=1., old_write=0):
    if mode not in MODES or site not in SITES or layers not in LAYERS:
        raise ValueError('Invalid E142 mode, site, or layer selection')
    if not 0. <= strength <= 4.:
        raise ValueError('E142 strength must be in [0, 4]')
    if old_write not in (0, 1) or (site == 'router' and old_write != 0):
        raise ValueError('E142 old_write must be 0 or 1 and must be 0 for router')
    return dict(mode=mode, site=site, layers=layers, strength=strength, old_write=old_write)


def _work_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _normalize(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.e-6)


def lag(x):
    """Shift along positions within each document, with a zero first position."""
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)


def _zero_first(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:]), dim=1)


@torch.no_grad()
def _visible_words(x, weight, mode):
    with _disable_autocast(x.device):
        words = F.embedding(x, weight.detach())
        words = _normalize(words.to(_work_dtype(words)))
        return lag(words) if mode == 'prev' else _zero_first(words)


@torch.no_grad()
def feedback(mode, h, pair=None, words=None):
    """Return a detached feature. Pair contains ordered source outputs at unshifted positions.

    Words is the prepared visible-word feature, already shifted for prev.
    """
    with _disable_autocast(h.device):
        dtype = _work_dtype(h)
        if mode == 'word':
            return words.detach()
        if mode in ('input', 'current'):
            residual = _normalize(h.detach().to(dtype))
            return lag(residual) if mode == 'input' else _zero_first(residual)
        a, b = pair.detach().to(dtype).unbind(dim=-2)
        if mode == 'average':
            return lag(_normalize((a + b) * .5))
        d = lag(_normalize((a - b) * .5))
        if mode == 'gap':
            return d
        u = words.detach()
        if mode == 'turn':
            u = u.roll(h.shape[-1] // 2, dims=-1)
        support = (u * d).sum(dim=-1, keepdim=True) / math.sqrt(h.shape[-1])
        return d * support.tanh()


def _condition(z, scale, feature, strength):
    with _disable_autocast(z.device):
        dtype = _work_dtype(z)
        return z.to(dtype) + (strength * scale.to(dtype).tanh()) * feature


def _attention_projection(layer, name, z, feature, spec):
    projection = getattr(layer.attn, f'{name}_proj')
    if feature is None or spec['site'] != name:
        return projection(z)
    z_new = _condition(z, layer.e142_scale, feature, spec['strength']).to(z.dtype)
    if spec['old_write'] and torch.is_grad_enabled():
        dtype = _bmm_dtype(z)
        return old_write_linear(z_new.to(dtype), projection.weight, z.detach().to(dtype))
    return projection(z_new)


@torch.no_grad()
def _ordered_pair(outputs, scores, indices):
    chosen = scores.gather(-1, indices)
    order = chosen.argsort(dim=-1, descending=True, stable=True)
    ordered = indices.gather(-1, order)
    return outputs.detach().gather(-2, ordered.unsqueeze(-1).expand(*ordered.shape, outputs.shape[-1]))


def _layer_forward(layer, h, rotary, feature, spec, export_pair):
    batch, span, dim = h.shape
    experts, heads, head_dim = layer.experts, layer.heads, layer.head_dim
    z = layer.norm1(h)
    q = _attention_projection(layer, 'q', z, feature, spec)
    k = _attention_projection(layer, 'k', z, feature, spec)
    v = _attention_projection(layer, 'v', z, feature, spec)
    qh, kh, vh = (p.reshape(batch, span, heads, head_dim).transpose(1, 2) for p in (q, k, v))
    qh, kh = _apply_rotary(qh, *rotary), _apply_rotary(kh, *rotary)
    read = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=None, is_causal=True)
    h = h + layer.attn.o_proj(read.transpose(1, 2).reshape(batch, span, dim))

    x = layer.norm2(h)
    n = batch * span
    dtype = _work_dtype(x)
    with _disable_autocast(x.device):
        router_input = x.to(dtype)
        if feature is not None and spec['site'] == 'router':
            router_input = _condition(x, layer.e142_scale, feature, spec['strength'])
        scores = F.linear(router_input, layer.router.weight.to(dtype))
        p_mean = scores.softmax(dim=-1).mean(dim=(0, 1))
        indices = scores.topk(2, dim=-1, largest=True, sorted=False).indices
        top_weights = scores.gather(-1, indices).softmax(dim=-1)
        weights = torch.zeros_like(scores).scatter(-1, indices, top_weights)
        with torch.no_grad():
            mask = torch.zeros_like(scores).scatter_(-1, indices, 1.)
            loads = mask.sum(dim=(0, 1)) / float(n * 2)
        aux = float(experts) * (loads.detach() * p_mean).sum()

    x_exp = x.reshape(n, dim).unsqueeze(0).expand(experts, n, dim)
    hidden = F.gelu(torch.bmm(x_exp, layer.expert_w1))
    outputs = torch.bmm(hidden, layer.expert_w2).transpose(0, 1).reshape(batch, span, experts, dim)
    h = h + (outputs * weights.to(outputs.dtype).unsqueeze(-1)).sum(dim=-2)
    pair = _ordered_pair(outputs, scores, indices) if export_pair else None
    return (h, aux, loads, weights, scores, v), pair


def _forward(self, x, last=False, trace=False):
    spec = self.e142_spec
    mode = spec['mode']
    targets = self.e142_layers
    sources = self.e142_sources
    words = _visible_words(x, self.lm_head.weight, mode) if mode in _WORD_MODES else None
    span = x.shape[1]
    rotary = self._rope_cos[:span], self._rope_sin[:span]
    h = self.tok_emb(x)
    aux_rows, load_rows = [], []
    weight_rows, score_rows, value_rows = [], [], []
    pair = None
    for idx, layer in enumerate(self.layers):
        if idx == self.depth - 1:
            context = h
        if idx in targets or idx in sources:
            extra = feedback(mode, h, pair, words) if idx in targets else None
            output, pair = _layer_forward(layer, h, rotary, extra, spec, idx in sources)
        else:
            output = layer(h, self.topk, None, rotary=rotary)
            pair = None
        h, aux, loads, weights, scores, values = output
        if idx == 0:
            fine = h
        aux_rows.append(aux)
        load_rows.append(loads)
        if trace:
            weight_rows.append(weights)
            score_rows.append(scores)
            value_rows.append(values)
    logits = self.lm_head(self.final_norm(h[:, -1, :] if last else h))
    out = dict(logits=logits, aux=torch.stack(aux_rows).mean(), loads=torch.stack(load_rows, dim=0))
    if trace:
        out.update(weights=torch.stack(weight_rows, dim=2), scores=torch.stack(score_rows, dim=2),
                   values=torch.stack(value_rows, dim=2), fine=fine, context=context,
                   q_input=context, k_input=context)
    return out


def _groups(self):
    groups = PerLayer.groups(self)
    groups['router'].extend(self.layers[idx].e142_scale for idx in self.e142_layers)
    return groups


def build(arch):
    if 'e142' not in arch:
        return _native_build(arch)
    spec = options(**arch['e142'])
    native = {key: value for key, value in arch.items() if key != 'e142'}
    _check_base_arch(native)
    model = _native_build(native)
    if spec['mode'] == 'identity':
        return model
    model.e142_spec = spec
    model.e142_layers = LAYERS[spec['layers']]
    model.e142_sources = tuple(idx - 1 for idx in model.e142_layers) if spec['mode'] in _PAIR_MODES else ()
    for idx in model.e142_layers:
        layer = model.layers[idx]
        layer.e142_scale = nn.Parameter(layer.router.weight.new_zeros(model.dim))
    model.forward = MethodType(_forward, model)
    model.groups = MethodType(_groups, model)
    return model
