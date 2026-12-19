"""Finite last-layer interventions for the frozen DCLM PerLayer models."""
from contextlib import contextmanager
from dataclasses import dataclass, fields
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from per_layer import PerLayer, _apply_rotary

GROUPS = {
    'qk': ('last.attn.q_proj', 'last.attn.k_proj'),
    'v': ('last.attn.v_proj',),
    'ffn': ('last.expert_w1', 'last.expert_w2'),
    'router': ('last.router.weight',),
}


@contextmanager
def _fp32(device):
    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cudnn.allow_tf32
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision(precision)


@dataclass(frozen=True)
class Cache:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    condition: torch.Tensor | None
    pos: torch.Tensor
    target: torch.Tensor
    F: torch.Tensor
    G: torch.Tensor
    skip: torch.Tensor

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, index):
        """Slice or gather examples while retaining the batch dimension."""
        return Cache(*(value[index] if value is not None else None
                       for value in (getattr(self, field.name) for field in fields(self))))


@dataclass(frozen=True)
class Direction:
    group: str
    values: tuple[torch.Tensor, ...]
    grad_norm: torch.Tensor


def _norm(values):
    return torch.linalg.vector_norm(torch.stack([value.norm() for value in values]))


def _rotate_query(q, cos, sin):
    """Use native RoPE with one selected phase per example and head."""
    batch, heads, width = q.shape
    # The native rotation broadcasts phases across the batch axis. Fold each
    # example's heads into that function's head axis to supply distinct phases.
    packed_q = q.reshape(1, batch * heads, 1, width)
    packed_cos = cos.reshape(batch * heads, 1, width // 2)
    packed_sin = sin.reshape(batch * heads, 1, width // 2)
    return _apply_rotary(packed_q, packed_cos, packed_sin).reshape_as(q)


class _LastRead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.last = model.layers[-1]
        self.final_norm = model.final_norm
        self.lm_head = model.lm_head
        self.register_buffer('cos', model._phase_cos, persistent=False)
        self.register_buffer('sin', model._phase_sin, persistent=False)

    def forward(self, cache):
        layer = self.last
        attn = layer.attn
        batch, length, dim = cache.k.shape
        heads, width = layer.heads, layer.head_dim
        q_in = cache.q.unsqueeze(1)
        if cache.condition is None:
            q = attn.q_proj(q_in)
        else:
            q = attn.q_proj(q_in, cache.condition.unsqueeze(1))
        q = q.reshape(batch, heads, width)
        cos, sin = self.cos[:, :length], self.sin[:, :length]
        q = _rotate_query(q, cos.transpose(0, 1)[cache.pos], sin.transpose(0, 1)[cache.pos]).unsqueeze(2)
        k = attn.k_proj(cache.k).reshape(batch, length, heads, width).transpose(1, 2)
        k = _apply_rotary(k, cos, sin)
        v = attn.v_proj(cache.v).reshape(batch, length, heads, width).transpose(1, 2)
        causal = torch.arange(length, device=q.device)[None] <= cache.pos[:, None]
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=causal[:, None, None, :])
        h = cache.skip + attn.o_proj(read.reshape(batch, dim))
        x = layer.norm2(h)
        scores = layer.router(x)
        top = scores.topk(2, dim=-1, largest=True, sorted=False).indices
        weights = torch.zeros_like(scores).scatter(-1, top, scores.gather(-1, top).softmax(-1))
        expanded = x.unsqueeze(0).expand(4, batch, dim)
        experts = torch.bmm(F.gelu(torch.bmm(expanded, layer.expert_w1)), layer.expert_w2)
        hidden = h + (experts.transpose(0, 1) * weights.unsqueeze(-1)).sum(dim=1)
        logits = self.lm_head(self.final_norm(hidden))
        lo, hi = top.min(-1).values, top.max(-1).values
        pair = lo * (7 - lo) // 2 + hi - lo - 1
        order = scores.sort(dim=-1, descending=True).values
        return dict(logits=logits, nll=F.cross_entropy(logits, cache.target, reduction='none'),
                    h=h, X=x, scores=scores, top2=top, pair=pair, margin=order[:, 1] - order[:, 2])


class Stepper:
    """Measure interventions on a fixed model with functional parameter substitution.

    Build separate caches for source, target, and any direction used by an
    external predictor. Only gradient() differentiates the supplied examples.
    """

    def __init__(self, model):
        assert isinstance(model, PerLayer) and model.depth == 3
        assert model.rotary and model.last_phase == 'heads' and model.rotary_layers[-1] == 'r'
        assert model.match in ('gg', 'fg', 'gf') and model.condition in (None, 'f', 'g')
        assert model.balance == 'aux' and model.topk == 2 and model.experts == 4
        assert model.relation is None and model.scales is None
        assert all(layer.content_path == 'native' for layer in model.layers)
        assert not model.training and all(not p.requires_grad and p.dtype == torch.float32 for p in model.parameters())
        self.model = model
        self._last = _LastRead(model)
        self.device = model.tok_emb.weight.device
        self.groups = {group: tuple(name for name, _ in self._last.named_parameters()
                                    if any(name == stem or name.startswith(stem + '.') for stem in stems))
                       for group, stems in GROUPS.items()}
        names = [name for group in self.groups.values() for name in group]
        assert len(names) == len(set(names)) and all(self.groups.values())

    @torch.no_grad()
    def cache(self, rows, pos):
        """Prepare one device-resident batch. F and G are norm1 values at pos."""
        m = self.model
        last = m.layers[-1]
        prefix = rows[:, :-1]
        length = prefix.shape[1]
        assert length <= m.span and ((0 <= pos) & (pos < length)).all()
        batch = torch.arange(len(rows), device=rows.device)
        with _fp32(self.device):
            h0 = m.tok_emb(prefix)
            phases = (m._rope_cos[:length], m._rope_sin[:length])
            fine, context = h0, h0
            for index, layer in enumerate(m.layers[:2]):
                local = m._local[:length, :length] if index == 0 and m.first_window else None
                phase = phases if m.rotary_layers[index] == 'r' else None
                context = layer(context, m.topk, None, local_mask=local, rotary=phase)[0]
                if index == 0:
                    fine = context
            sources = {'f': fine, 'g': context}
            at_pos = {key: last.norm1(value[batch, pos]) for key, value in sources.items()}
            k = last.norm1(sources[m.match[1]])
            if m.lexical:
                v = last.norm1(h0)
            else:
                v = k if m.match[1] == 'g' else last.norm1(context)
            condition = at_pos[m.condition] if m.condition is not None else None
            return Cache(at_pos[m.match[0]], k, v, condition, pos, rows[batch, pos + 1],
                         at_pos['f'], at_pos['g'], context[batch, pos])

    @torch.no_grad()
    def read(self, cache):
        """Native selected-position results, including h/X/scores for pair_response."""
        with _fp32(self.device):
            result = self._last(cache)
        assert torch.isfinite(result['logits']).all() and torch.isfinite(result['nll']).all()
        return result

    def _parameters(self, group):
        return {name: self._last.get_parameter(name) for name in self.groups[group]}

    @staticmethod
    def _direction(group, values):
        norm = _norm(values)
        assert torch.isfinite(norm)
        denominator = torch.where(norm == 0, torch.ones_like(norm), norm)
        return Direction(group, tuple(value / denominator for value in values), norm)

    @torch.enable_grad()
    def gradient(self, source, group, *, batch_size=32, per_sample=False):
        """Return a unit direction for mean source CE or one direction per example."""
        base = self._parameters(group)
        leaves = {name: weight.detach().requires_grad_() for name, weight in base.items()}
        directions = []
        totals = tuple(torch.zeros_like(weight) for weight in leaves.values())
        with _fp32(self.device):
            for begin in range(0, len(source), batch_size):
                block = source[begin:begin + batch_size]
                nll = functional_call(self._last, leaves, (block,))['nll']
                if per_sample:
                    for index in range(len(block)):
                        grad = torch.autograd.grad(nll[index], tuple(leaves.values()), retain_graph=index + 1 < len(block))
                        directions.append(self._direction(group, grad))
                else:
                    grad = torch.autograd.grad(nll.sum() / len(source), tuple(leaves.values()))
                    totals = tuple(total + update for total, update in zip(totals, grad, strict=True))
            return tuple(directions) if per_sample else self._direction(group, totals)

    def _measure(self, target, batch_size, replacement):
        rows = []
        for begin in range(0, len(target), batch_size):
            block = target[begin:begin + batch_size]
            out = functional_call(self._last, replacement, (block,))
            rows.append((out['nll'], out['pair'], out['margin']))
        return tuple(torch.cat(column) for column in zip(*rows, strict=True))

    @torch.no_grad()
    def sweep(self, target, directions, etas=(.03,), *, batch_size=32):
        """Evaluate every source direction at every step size on all target rows."""
        etas = tuple(etas)
        assert etas and all(math.isfinite(eta) and eta >= 0 for eta in etas)
        with _fp32(self.device):
            before, baseline_pair, baseline_margin = self._measure(target, batch_size, {})
            assert torch.isfinite(before).all()
            evaluations = []
            for direction in directions:
                base = self._parameters(direction.group)
                versions = tuple(weight._version for weight in base.values())
                base_norm = _norm(base.values())
                unit_norm = _norm(direction.values)
                expected_unit = (direction.grad_norm != 0).to(unit_norm.dtype)
                torch.testing.assert_close(unit_norm, expected_unit, atol=2e-6, rtol=2e-6)
                steps = []
                for eta in etas:
                    replacement = {name: weight - eta * delta
                                   for (name, weight), delta in zip(base.items(), direction.values, strict=True)}
                    applied = _norm(replacement[name] - weight for name, weight in base.items())
                    tolerance = 4 * torch.finfo(torch.float32).eps * (base_norm + eta)
                    assert torch.isfinite(applied) and (applied - eta * expected_unit).abs() <= tolerance
                    if eta == 0 or not direction.grad_norm:
                        after, pair, margin = before, baseline_pair, baseline_margin
                    else:
                        assert applied > 0
                        after, pair, margin = self._measure(target, batch_size, replacement)
                        assert torch.isfinite(after).all() and torch.isfinite(margin).all()
                    steps.append((before - after, pair, pair != baseline_pair, margin, applied))
                for (name, weight), version in zip(base.items(), versions, strict=True):
                    assert self._last.get_parameter(name) is weight and weight._version == version
                evaluations.append(tuple(torch.stack(column) for column in zip(*steps, strict=True)))
            result = dict(zip(('improvement', 'pair', 'switched', 'margin', 'applied_norm'),
                              (torch.stack(column) for column in zip(*evaluations, strict=True)), strict=True))
            return dict(before=before, baseline_pair=baseline_pair, baseline_margin=baseline_margin, **result)
