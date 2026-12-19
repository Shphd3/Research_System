"""Grouped hard inference for fixed, evaluation-mode SS3 models."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from compact import Compact
from ss_likelihood import expert, normalise
from ss_model import Head


@dataclass(frozen=True)
class _CompactCache:
    transitions: torch.Tensor
    correction_basis: torch.Tensor


@dataclass(frozen=True)
class _Prepared:
    model: Head
    compact: _CompactCache | None


@torch.no_grad()
def prepare(model: Head) -> _Prepared:
    """Prepare an eval model whose weights and device stay fixed across calls."""
    if isinstance(model, Compact):
        bank = model.bank
        basis = normalise(model.pred.weight)
        raw = model.pred(expert(basis, bank.w1[4:], bank.w2[4:]))
        scale = raw.std(-1, keepdim=True, unbiased=False).clamp_min(1.0)
        transitions = (raw / scale).softmax(-1)
        correction_basis = F.normalize(model.pred.weight[:, :model.h], dim=1).T
        return _Prepared(model, _CompactCache(transitions, correction_basis))
    return _Prepared(model, None)


def _grouped_delta(x, selected, bank, expert_count):
    batch, slots = selected.shape
    assignment = selected.flatten()
    delta = x.new_empty((batch * slots, x.shape[-1]))
    for expert_id in range(expert_count):
        positions = (assignment == expert_id).nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            continue
        rows = x.index_select(0, positions // slots)
        hidden = F.gelu(rows @ bank.w1[expert_id])
        delta.index_copy_(0, positions, hidden @ bank.w2[expert_id])
    return delta.reshape(batch, slots, x.shape[-1])


def _flat_logits(model, prefix, name):
    x = normalise(model.read(prefix) + model.words(name))
    bank = model.bank
    routed = bank.router(x)
    scores = torch.cat((routed[:, :4], routed[:, 4:] + bank.refine(x)), dim=1)
    top = scores.topk(2, dim=-1)
    weights = top.values.float().softmax(-1).to(scores.dtype)
    delta = _grouped_delta(x, top.indices, bank, 8)
    logits = model.pred(normalise(x + (weights.unsqueeze(-1) * delta).sum(1)))
    return logits, top.indices


def _compact_logits(model, cache, prefix, name):
    words = model.words(name)
    z = normalise(words)
    x = normalise(model.read(prefix))
    bank = model.bank
    routes = bank.router(z).reshape(-1, 2, 4).argmax(-1)
    first, second = routes.unbind(1)

    delta = _grouped_delta(x, first.unsqueeze(1), bank, 4).squeeze(1)
    base = model.pred(normalise(x + delta)).softmax(-1)
    transitions = cache.transitions.index_select(0, second)
    changed = torch.bmm(base.unsqueeze(1), transitions).squeeze(1)
    refine_rows = bank.refine.weight.index_select(0, second)
    gate_logits = torch.bmm(z.unsqueeze(1), refine_rows.unsqueeze(-1)).reshape(-1, 1)
    direct = torch.sigmoid(1.0 + 2 * gate_logits)
    mixture = direct * base + (1.0 - direct) * changed
    coarse = mixture.clamp_min(1e-10).log()

    content = F.normalize(prefix[:, :model.v], dim=1)
    context = F.normalize(words[:, :32], dim=1)
    correction = (model.combine(context, content) @ model.private) @ cache.correction_basis
    smoothed = ((1.0 - model.smooth) * coarse.exp() + model.smooth / base.shape[-1]).log()
    return smoothed + correction, torch.stack((first, second + 4), dim=1)


@torch.no_grad()
def predict(prepared: _Prepared, prefix: torch.Tensor, name: torch.Tensor):
    """Return logits, ordered expert IDs and the eight logical assignment counts."""
    model = prepared.model
    if prepared.compact is None:
        logits, selected = _flat_logits(model, prefix, name)
    else:
        logits, selected = _compact_logits(model, prepared.compact, prefix, name)
    expert_rows = torch.bincount(selected.flatten(), minlength=8)
    return dict(logits=logits, selected=selected, expert_rows=expert_rows)
