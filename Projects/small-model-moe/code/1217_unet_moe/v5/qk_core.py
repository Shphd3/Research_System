"""V5 four-record reader and ideal-routing Adam controls."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F


QK_GROUPS = {'shared': 1, 'tied': 4, 'oracle': 4, 'permuted': 4}
BETAS = (.9, .95)
EPS = 1e-8
PARAMETERS = ('Q', 'K', 'A', 'B', 'U', 'V')


def init_condition(cond_width, *, device=None, dtype=None):
    """Initialize the two anonymous-token embeddings and their zero readout."""
    options = dict(device=device, dtype=dtype)
    return (torch.randn(12, cond_width, **options), torch.randn(12, cond_width, **options),
            torch.zeros(cond_width, 32, **options))


def cue_features(x, dtype):
    """Parse only visible tokens into query features, record keys, colors and prompt IDs."""
    f = torch.cat((F.one_hot(x[:, 40] - 23, 16), F.one_hot(x[:, 37] - 39, 16)), dim=-1)
    keys = torch.cat((F.one_hot(x[:, 2:32:8] - 15, 8), F.one_hot(x[:, 4:32:8] - 39, 16)), dim=-1)
    return f.to(dtype), keys.to(dtype), x[:, 7:32:8] - 55, x[:, 42] - 71, x[:, 43] - 83


class Head(nn.Module):
    """One attention read over four records. Returns logits [B,16] and attention [B,4].

    Shared uses x alone. Tied uses group during training and x alone during
    evaluation. Oracle expects true e, and permuted expects the fixed shuffled
    group, for both training and evaluation. Group selects only Q and K.
    """

    def __init__(self, width=32, cond_width=32, *, mode='shared', device=None, dtype=None):
        super().__init__()
        self.mode, self.width, self.cond_width = mode, width, cond_width
        groups = QK_GROUPS[mode]
        options = dict(device=device, dtype=dtype)
        a, b, u = init_condition(cond_width, **options)
        self.A, self.B, self.U = nn.Parameter(a), nn.Parameter(b), nn.Parameter(u)
        self.Q = nn.Parameter((.25 * torch.randn(1, 32, width, **options)).repeat(groups, 1, 1))
        self.K = nn.Parameter((.25 * torch.randn(1, 24, width, **options)).repeat(groups, 1, 1))
        self.V = nn.Parameter(torch.eye(16, **options))

    def _predict(self, x, group):
        f, keys, colors, a, b = cue_features(x, self.Q.dtype)
        z = (self.A[a] * self.B[b]) @ self.U
        t = f * (1 + z)
        if group is None:
            q = self.Q[:1].expand(len(x), -1, -1)
            k = self.K[:1].expand(len(x), -1, -1)
        else:
            q = self.Q.index_select(0, group)
            k = self.K.index_select(0, group)
        query = torch.bmm(t.unsqueeze(1), q)
        row_keys = torch.bmm(keys, k)
        scores = torch.bmm(row_keys, query.transpose(1, 2)).squeeze(-1) / math.sqrt(self.width)
        attention = scores.softmax(dim=1)
        logits = torch.bmm(attention.unsqueeze(1), self.V[colors]).squeeze(1)
        return logits, attention

    def forward(self, x, group=None):
        routed = self.mode != 'shared' and (self.mode != 'tied' or self.training)
        assert (group is not None) == routed, 'group is required only for routed QK'
        return self._predict(x, group)

    def budget(self):
        """Count parameter storage, effective parameters, and forward MACs per example."""
        qk_one = (32 + 24) * self.width
        qk_stored = self.Q.numel() + self.K.numel()
        qk_effective = qk_one if self.mode == 'tied' else qk_stored
        condition = self.A.numel() + self.B.numel() + self.U.numel()
        shared = condition + self.V.numel()
        return dict(stored_parameters=qk_stored + shared, effective_parameters=qk_effective + shared,
                    qk_stored=qk_stored, qk_effective=qk_effective, condition_parameters=condition,
                    value_parameters=self.V.numel(), qk_adam_groups=self.Q.shape[0],
                    selected_qk_groups=1, forward_mac_per_example=32 * self.cond_width +
                    (32 + 4 * 24 + 4) * self.width + 4 * 16)


@torch.no_grad()
def evaluate(model, x, group=None):
    """Pure inference without changing the module's train/eval flag."""
    routed = model.mode in ('oracle', 'permuted')
    assert (group is not None) == routed, 'only independent QK banks require evaluation groups'
    return model._predict(x, group)


class AdamState(nn.Module):
    """Adam moments and clocks. Move with the head and serialize via state_dict."""

    def __init__(self, model):
        super().__init__()
        for name in PARAMETERS:
            weight = getattr(model, name)
            self.register_buffer(name + '_m', torch.zeros_like(weight))
            self.register_buffer(name + '_v', torch.zeros_like(weight))
        self.register_buffer('qk_steps', model.Q.new_zeros(model.Q.shape[0], dtype=torch.long))
        self.register_buffer('condition_steps', model.Q.new_zeros(1, dtype=torch.long))
        self.register_buffer('value_steps', model.Q.new_zeros(1, dtype=torch.long))

    def offsets(self, name, grad, active, clock, rates):
        """Advance moments for active slots and return their signed Adam displacements."""
        beta1, beta2 = BETAS
        m, v = getattr(self, name + '_m'), getattr(self, name + '_v')
        gradient = grad.index_select(0, active)
        first = m.index_select(0, active).lerp_(gradient, 1. - beta1)
        second = v.index_select(0, active).mul_(beta2).addcmul_(gradient, gradient, value=1. - beta2)
        m.index_copy_(0, active, first)
        v.index_copy_(0, active, second)
        shape = (-1,) + (1,) * (gradient.ndim - 1)
        steps = clock.index_select(0, active).double()
        gain = (rates.index_select(0, active).double() / (1. - beta1**steps)).to(gradient.dtype).reshape(shape)
        denom_scale = (1. - beta2**steps).sqrt().to(gradient.dtype).reshape(shape)
        return -gain * (first / (second.sqrt() / denom_scale + EPS))

    def shared_offsets(self, name, grad, clock, rate):
        """Ordinary Adam for a tensor in the shared condition or value block."""
        beta1, beta2 = BETAS
        m, v = getattr(self, name + '_m'), getattr(self, name + '_v')
        m.lerp_(grad, 1. - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1. - beta2)
        steps = clock.double()
        gain = (rate / (1. - beta1**steps)).to(grad.dtype)
        scale = (1. - beta2**steps).sqrt().to(grad.dtype)
        return -gain * (m / (v.sqrt() / scale + EPS))


@torch.no_grad()
def fork(warmed, mode):
    """Fork a shared warmup head without consuming RNG and reset all Adam state."""
    assert warmed.mode == 'shared'
    model = deepcopy(warmed)
    model.mode = mode
    groups = QK_GROUPS[mode]
    if groups != 1:
        model.Q = nn.Parameter(warmed.Q.repeat(groups, 1, 1))
        model.K = nn.Parameter(warmed.K.repeat(groups, 1, 1))
    return model, AdamState(model)


def _norm(name, value):
    if name in ('Q', 'K'):
        return value.flatten(1).norm(dim=1)
    return value.norm()


def step(model, state, x, y, group=None, *, lr_q, lr_c, lr_v):
    """Take one full-batch mean CE step and return detached training diagnostics.

    Zero LR freezes that block and its clock. Grouped lr_q can be scalar or
    length four. A QK clock advances only for a present group with nonzero LR.
    Tied applies the sum of group Adam offsets to its shared starting weight.
    Q/K gradient and actual displacement norms are reported by stored slot.
    """
    routed = model.mode != 'shared'
    assert (group is not None) == routed, 'group is required for grouped updates'
    weights = {name: getattr(model, name) for name in PARAMETERS}
    logits, _ = model._predict(x, group)
    loss = F.cross_entropy(logits, y)
    grads = dict(zip(PARAMETERS, torch.autograd.grad(loss, tuple(weights.values())), strict=True))
    with torch.no_grad():
        count = model.Q.shape[0]
        loads = torch.bincount(group, minlength=count) if routed else x.new_full((1,), len(x))
        rates = torch.as_tensor(lr_q, dtype=torch.float64, device=x.device).expand(count)
        advancing = (loads > 0) & (rates != 0)
        active = advancing.nonzero(as_tuple=True)[0]
        state.qk_steps.add_(advancing)
        delta_norm = {}
        for name in ('Q', 'K'):
            weight = weights[name]
            before = weight.clone()
            if active.numel():
                shift = state.offsets(name, grads[name], active, state.qk_steps, rates)
                if model.mode == 'tied':
                    shared = weight[0] + shift.sum(0)
                    weight.copy_(shared.expand_as(weight))
                else:
                    weight.index_add_(0, active, shift)
            delta_norm[name] = _norm(name, weight - before)

        for names, clock, rate in ((('A', 'B', 'U'), state.condition_steps, lr_c),
                                   (('V',), state.value_steps, lr_v)):
            if rate != 0:
                clock.add_(1)
            for name in names:
                weight = weights[name]
                if rate != 0:
                    before = weight.clone()
                    weight.add_(state.shared_offsets(name, grads[name], clock, rate))
                    delta_norm[name] = _norm(name, weight - before)
                else:
                    delta_norm[name] = weight.new_zeros(())
        return dict(loss=loss.detach(), loads=loads,
                    grad_norm={name: _norm(name, gradient) for name, gradient in grads.items()},
                    delta_norm=delta_norm, qk_steps=state.qk_steps.clone(),
                    condition_steps=state.condition_steps.clone(), value_steps=state.value_steps.clone())
