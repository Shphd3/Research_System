"""Learn prefix-only QK routing from one categorical observation per example."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

import qk_core as core

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '1216_learned_router'))
from prefix_bank import PrefixRouter

ROUTES = 4
PARAMETERS = ('Q', 'K', 'A', 'B', 'gate', 'V')
CONDITION = ('A', 'B', 'gate_weight', 'gate_bias')
SPEC_FIELDS = {'scale', 'jitter', 'p0', 'split', 'read', 'credit'}


def validate_spec(spec, *, mode='learned'):
    fields = SPEC_FIELDS | ({'min_mass'} if 'min_mass' in spec else set())
    if 'init' in spec:
        assert mode == 'learned' and spec['init'] == 'channel'
        fields = fields | {'init'}
    assert spec.keys() == fields
    if 'min_mass' in spec:
        minimum = spec['min_mass']
        assert type(minimum) in (int, float) and math.isfinite(minimum) and minimum >= 0
    assert all(math.isfinite(spec[key]) for key in ('scale', 'jitter', 'p0'))
    assert spec['jitter'] >= 0 and 0 < spec['p0'] < 1
    assert isinstance(spec['split'], bool)
    assert spec['credit'] in ('soft', 'winner')
    if mode == 'gain' and spec['read'] == 'channels':
        assert spec['credit'] == 'soft'
    else:
        assert spec['read'] in (('hard', 'mix') if mode == 'learned' else ('hard',))


def _channel_specialists(common, spec, seed):
    """Draw the three specialist gain vectors from a private CPU stream."""
    rng = torch.Generator(device='cpu').manual_seed(seed)
    noise = torch.randn(ROUTES - 1, common.shape[0], dtype=common.dtype, device='cpu', generator=rng)
    return spec['scale'] + spec['jitter'] * noise.to(common.device)


def _make_gate(warmed, spec):
    gate = PrefixRouter(context=warmed.cond_width, experts=3, kind='linear', split=spec['split'])
    gate = gate.to(device=warmed.Q.device, dtype=warmed.Q.dtype)
    p0 = spec['p0']
    bias = math.log(p0) - math.log1p(-p0)
    with torch.no_grad():
        gate.head.bias.zero_()
        gate.head.bias[0] = bias if spec['split'] else bias + math.log(3)
    return gate


class Latent(nn.Module):
    """Clone a shared warmup head. Prompt tokens reach only the learned gate."""

    mode = 'learned'

    def __init__(self, warmed: core.Head, spec: dict, seed: int):
        super().__init__()
        validate_spec(spec)
        assert warmed.mode == 'shared'
        self.spec = dict(spec)
        self.width, self.cond_width = warmed.width, warmed.cond_width
        self.A = nn.Parameter(warmed.A.detach().clone())
        self.B = nn.Parameter(warmed.B.detach().clone())
        self.V = nn.Parameter(warmed.V.detach().clone())
        self.K = nn.Parameter(warmed.K.detach().repeat(ROUTES, 1, 1))
        # Construct the imported router and sample specialist noise on a private CPU RNG stream.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(seed)
            gate = _make_gate(warmed, spec)
            if 'init' not in spec:
                noise = torch.randn(3, *warmed.Q.shape[1:], dtype=warmed.Q.dtype, device='cpu')
        common = warmed.Q.detach()
        if 'init' in spec:
            specialist = _channel_specialists(common[0], spec, seed).unsqueeze(-1) * common
        else:
            specialist = spec['scale'] * common + spec['jitter'] * noise.to(common.device)
        self.Q = nn.Parameter(torch.cat((common, specialist), dim=0))
        self.gate = gate

    def _read_routes(self, f, keys, values, q, k):
        return _read(f, keys, values, q, k, math.sqrt(self.width))

    def forward(self, x, group=None):
        assert group is None, 'learned routing accepts visible tokens only'
        return _predict(self, x, None)

    def budget(self):
        """Forward MAC counts exclude softmax and logsumexp scalar operations."""
        qk = self.Q.numel() + self.K.numel()
        gate = sum(p.numel() for p in self.gate.parameters())
        condition = self.A.numel() + self.B.numel() + gate
        total = qk + condition + self.V.numel()
        router_mac = self.gate.head.weight.numel()
        path_mac = (32 + 4 * 24 + 4) * self.width + 4 * 16
        hard = router_mac + path_mac
        train = router_mac + ROUTES * path_mac
        mix = train + ROUTES * 4  # Gate-weighted diagnostic attention.
        read_hard = self.spec['read'] == 'hard'
        return dict(stored_parameters=total, effective_parameters=total, qk_stored=qk,
                    qk_effective=qk, value_parameters=self.V.numel(), condition_parameters=condition,
                    router_parameters=gate, qk_adam_groups=ROUTES, selected_qk_groups=1 if read_hard else ROUTES,
                    forward_mac_per_example=hard if read_hard else mix, hard_forward_mac_per_example=hard,
                    mix_forward_mac_per_example=mix, train_forward_mac_per_example=train,
                    train_qk_groups=ROUTES, mix_logsumexp_terms=ROUTES * 16)


def _inputs(model, x, cues):
    f, keys, colors, a, b = core.cue_features(x, model.Q.dtype)
    if cues is not None:
        a, b = cues[:, 0] - 71, cues[:, 1] - 83
    gate = model.gate(model.A[a] * model.B[b])
    log_gate = gate if model.spec['split'] else gate.log_softmax(-1)
    return log_gate, f, keys, model.V[colors]


def _read(f, keys, values, q, k, scale):
    query = f[:, None, None, :] @ q
    row_keys = keys[:, None] @ k
    scores = (row_keys @ query.transpose(-1, -2)).squeeze(-1) / scale
    attention = scores.softmax(-1)
    logits = (attention.unsqueeze(-2) @ values[:, None]).squeeze(-2)
    return logits, attention


def predict_all(model, x):
    """Return normalized log gate, raw color logits, and attention for all routes."""
    log_gate, f, keys, values = _inputs(model, x, None)
    logits, attention = model._read_routes(f, keys, values, model.Q, model.K)
    return log_gate, logits, attention


def _predict(model, x, cues):
    if model.spec['read'] == 'channels':
        _, logits, attention = model._predict_channels(x, cues)
        return logits, attention
    log_gate, f, keys, values = _inputs(model, x, cues)
    if model.spec['read'] == 'hard':
        return _read_selected(model, f, keys, values, log_gate.argmax(-1))
    logits, attention = model._read_routes(f, keys, values, model.Q, model.K)
    log_probs = (log_gate.unsqueeze(-1) + logits.log_softmax(-1)).logsumexp(1)
    diagnostic_attention = (log_gate.exp().unsqueeze(-1) * attention).sum(1)
    return log_probs, diagnostic_attention


def _read_selected(model, f, keys, values, pick):
    q = model.Q.index_select(0, pick).unsqueeze(1)
    k = model.K.index_select(0, pick).unsqueeze(1)
    logits, attention = model._read_routes(f, keys, values, q, k)
    return logits.squeeze(1), attention.squeeze(1)


@torch.no_grad()
def evaluate(model, x, group=None):
    """Return color scores and attention using only the visible prefix."""
    return model(x, group)


@torch.no_grad()
def predict_with_cues(model, x, cues):
    """Replace only the gate's visible prompt tokens with [B,2] token IDs."""
    return _predict(model, x, cues)


def _weights(model):
    if model.mode == 'gain_oracle':
        return dict(Q=model.Q, K=model.K, V=model.V)
    return dict(Q=model.Q, K=model.K, A=model.A, B=model.B,
                gate_weight=model.gate.head.weight, gate_bias=model.gate.head.bias, V=model.V)


class AdamState(core.AdamState):
    """Core Adam offsets, with moments for the gate in place of the old U block."""

    def __init__(self, model):
        nn.Module.__init__(self)
        for name, weight in _weights(model).items():
            self.register_buffer(name + '_m', torch.zeros_like(weight))
            self.register_buffer(name + '_v', torch.zeros_like(weight))
        self.register_buffer('qk_steps', model.Q.new_zeros(ROUTES, dtype=torch.long))
        self.register_buffer('condition_steps', model.Q.new_zeros(1, dtype=torch.long))
        self.register_buffer('value_steps', model.Q.new_zeros(1, dtype=torch.long))


def _norms(values):
    gate = torch.stack([values[name].norm() for name in ('gate_weight', 'gate_bias')]).norm()
    return {name: gate if name == 'gate' else core._norm(name, values[name]) for name in PARAMETERS}


def step(model, state, x, y, group=None, *, lr_q, lr_c, lr_v):
    """Update from observed color y only. Winner credit changes only QK and V."""
    assert group is None, 'learned routing accepts no training groups'
    weights = _weights(model)
    log_gate, logits, _ = predict_all(model, x)
    target = y[:, None, None].expand(-1, ROUTES, 1)
    log_y = logits.log_softmax(-1).gather(-1, target).squeeze(-1)
    log_joint = log_gate + log_y
    loss = -log_joint.logsumexp(1).mean()
    responsibility = log_joint.detach().softmax(1)
    winner = responsibility.argmax(1)
    if model.spec['credit'] == 'winner':
        credit = F.one_hot(winner, ROUTES).to(log_y.dtype)
        gate_loss = -(log_gate + log_y.detach()).logsumexp(1).mean()
        objective = gate_loss - (credit * log_y).sum(1).mean()
    else:
        credit, objective = responsibility, loss
    grads = dict(zip(weights, torch.autograd.grad(objective, tuple(weights.values())), strict=True))
    with torch.no_grad():
        loads = torch.bincount(winner, minlength=ROUTES)
        gate_loads = torch.bincount(log_gate.argmax(1), minlength=ROUTES)
        mass = responsibility.sum(0)
        load = credit.sum(0)
        if 'min_mass' in model.spec:
            load = load.masked_fill(mass < model.spec['min_mass'], 0)
        changes = _apply_adam(state, weights, grads, load, CONDITION, lr_q, lr_c, lr_v)
        entropy = -(log_gate.exp() * log_gate).sum(1).mean()
        return dict(loss=loss.detach(), loads=loads, grad_norm=_norms(grads), delta_norm=_norms(changes),
                    qk_steps=state.qk_steps.clone(), condition_steps=state.condition_steps.clone(),
                    value_steps=state.value_steps.clone(), gate_loads=gate_loads,
                    responsibility_mass=mass, gate_entropy=entropy)


@torch.no_grad()
def _apply_adam(state, weights, grads, load, condition, lr_q, lr_c, lr_v):
    rates = torch.as_tensor(lr_q, dtype=torch.float64, device=weights['Q'].device).expand(ROUTES)
    advancing = (load > 0) & (rates != 0)
    active = advancing.nonzero(as_tuple=True)[0]
    state.qk_steps.add_(advancing)
    changes = {}
    for name in ('Q', 'K'):
        weight = weights[name]
        before = weight.clone()
        if active.numel():
            offset = state.offsets(name, grads[name], active, state.qk_steps, rates)
            weight.index_add_(0, active, offset)
        changes[name] = weight - before
    for members, clock, rate in ((condition, state.condition_steps, lr_c), (('V',), state.value_steps, lr_v)):
        if members and rate != 0:
            clock.add_(1)
        for name in members:
            weight = weights[name]
            if rate == 0:
                changes[name] = torch.zeros_like(weight)
            else:
                before = weight.clone()
                weight.add_(state.shared_offsets(name, grads[name], clock, rate))
                changes[name] = weight - before
    return changes
