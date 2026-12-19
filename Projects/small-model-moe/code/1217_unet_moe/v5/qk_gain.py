"""Route signed input-channel gains over a frozen shared QK match."""
import math

import torch
from torch import nn
import torch.nn.functional as F

import qk_core as core
import qk_latent as latent
from qk_latent import AdamState, PARAMETERS, ROUTES, evaluate

ORACLE_PARAMETERS = ('Q', 'K', 'V')


def validate_spec(spec, *, mode='gain'):
    if 'write' not in spec:
        latent.validate_spec(spec, mode=mode)
        return
    base = {key: value for key, value in spec.items() if key != 'write'}
    latent.validate_spec(base, mode=mode)
    assert mode == 'gain' and base['read'] == 'hard' and base['credit'] == 'soft'
    assert 'min_mass' not in base and 'init' not in base
    write = spec['write']
    assert isinstance(write, dict) and write.keys() == {'cut', 'scope', 'prior_power'}
    assert write['scope'] in ('qk', 'gate', 'both')
    cut, power = write['cut'], write['prior_power']
    assert type(cut) in (int, float) and math.isfinite(cut) and 0 < cut <= 1
    assert type(power) in (int, float) and math.isfinite(power) and 0 <= power <= 1


class Gain(latent.Latent):
    """Four gain pairs with a learned prefix gate or an oracle route."""

    def __init__(self, warmed, spec, seed, *, mode):
        nn.Module.__init__(self)
        assert warmed.mode == 'shared' and mode in ('gain', 'gain_oracle')
        validate_spec(spec, mode=mode)
        self.mode, self.spec = mode, dict(spec)
        self.width, self.cond_width = warmed.width, warmed.cond_width
        self.register_buffer('Q0', warmed.Q[0].detach().clone())
        self.register_buffer('K0', warmed.K[0].detach().clone())
        self.register_buffer('W', (self.Q0 @ self.K0.T) / math.sqrt(self.width))
        specialist = latent._channel_specialists(self.Q0, spec, seed)
        self.Q = nn.Parameter(torch.cat((self.Q0.new_ones(1, self.Q0.shape[0]), specialist)))
        self.K = nn.Parameter(self.K0.new_ones(ROUTES, self.K0.shape[0]))
        self.V = nn.Parameter(warmed.V.detach().clone())
        if mode == 'gain':
            self.A = nn.Parameter(warmed.A.detach().clone())
            self.B = nn.Parameter(warmed.B.detach().clone())
            with torch.random.fork_rng(devices=[]), torch.device('cpu'):
                torch.random.default_generator.manual_seed(seed)
                self.gate = latent._make_gate(warmed, spec)

    def _scores(self, f, keys, q, k):
        query = (f[:, None, :] * q) @ self.W
        row_keys = keys[:, None, :, :] * k.unsqueeze(-2)
        return (row_keys @ query.unsqueeze(-1)).squeeze(-1)

    def _read_routes(self, f, keys, values, q, k):
        attention = self._scores(f, keys, q, k).softmax(-1)
        logits = (attention.unsqueeze(-2) @ values[:, None]).squeeze(-2)
        return logits, attention

    def _predict_channels(self, x, cues):
        log_gate, f, keys, values = latent._inputs(self, x, cues)
        probability = log_gate.exp()
        q = (probability @ self.Q).unsqueeze(1)
        k = (probability @ self.K).unsqueeze(1)
        logits, attention = self._read_routes(f, keys, values, q, k)
        return log_gate, logits.squeeze(1), attention.squeeze(1)

    def forward(self, x, group=None):
        if self.mode == 'gain':
            return super().forward(x, group)
        assert group is not None, 'gain_oracle requires the true group'
        f, keys, colors, _, _ = core.cue_features(x, self.Q.dtype)
        return latent._read_selected(self, f, keys, self.V[colors], group)

    def verify_base(self, warmed):
        torch.testing.assert_close(self.Q0, warmed.Q[0], atol=0, rtol=0)
        torch.testing.assert_close(self.K0, warmed.K[0], atol=0, rtol=0)
        torch.testing.assert_close(self.W, (self.Q0 @ self.K0.T) / math.sqrt(self.width), atol=0, rtol=0)

    def budget(self):
        """Scalar counts separate trainable gains, frozen factors, and the redundant cache."""
        gain = self.Q.numel() + self.K.numel()
        frozen = self.Q0.numel() + self.K0.numel()
        cache = self.W.numel()
        trainable = sum(p.numel() for p in self.parameters())
        value = self.V.numel()
        condition = trainable - gain - value
        learned = self.mode == 'gain'
        router = sum(p.numel() for p in self.gate.parameters()) if learned else 0
        router_mac = self.gate.head.weight.numel() if learned else 0
        routes = ROUTES if learned else 1
        path_mac = 32 * 24 + 4 * 24 + 4 * 16
        path_multiply = 32 + 4 * 24
        prefix_multiply = self.cond_width if learned else 0
        budget = dict(effective_parameters=trainable + frozen, stored_parameters=trainable + frozen + cache,
                    trainable_parameters=trainable, qk_trainable_parameters=gain,
                    frozen_qk_parameters=frozen, merged_matrix_elements=cache,
                    qk_effective=gain + frozen, qk_stored=gain + frozen + cache,
                    value_parameters=value, condition_parameters=condition, router_parameters=router,
                    qk_adam_groups=ROUTES, selected_qk_groups=1, train_qk_groups=routes,
                    route_mac_per_example=path_mac, forward_mac_per_example=path_mac + router_mac,
                    train_forward_mac_per_example=routes * path_mac + router_mac,
                    forward_channel_multiplies_per_example=path_multiply + prefix_multiply,
                    train_channel_multiplies_per_example=routes * path_multiply + prefix_multiply)
        if self.spec['read'] == 'channels':
            fusion_mac = ROUTES * (32 + 24)
            mac = router_mac + fusion_mac + path_mac
            budget.update(selected_qk_groups=ROUTES, forward_mac_per_example=mac,
                          train_forward_mac_per_example=mac, channel_fusion_mac_per_example=fusion_mac,
                          attention_reads_per_example=1, train_attention_reads_per_example=1,
                          train_channel_multiplies_per_example=path_multiply + prefix_multiply,
                          responsibility_mass_kind='prefix_prior', loads_kind='gate_argmax')
        return budget


def _step_channels(model, state, x, y, *, lr_q, lr_c, lr_v):
    """Optimize the single fused read. The diagnostic mass is the gate prior."""
    weights = latent._weights(model)
    log_gate, logits, _ = model._predict_channels(x, None)
    loss = F.cross_entropy(logits, y)
    grads = dict(zip(weights, torch.autograd.grad(loss, tuple(weights.values())), strict=True))
    with torch.no_grad():
        probability = log_gate.detach().exp()
        mass = probability.sum(0)
        load = mass
        if 'min_mass' in model.spec:
            load = mass.masked_fill(mass < model.spec['min_mass'], 0)
        loads = torch.bincount(log_gate.argmax(1), minlength=ROUTES)
        changes = latent._apply_adam(state, weights, grads, load, latent.CONDITION, lr_q, lr_c, lr_v)
        return dict(loss=loss.detach(), loads=loads, grad_norm=latent._norms(grads), delta_norm=latent._norms(changes),
                    qk_steps=state.qk_steps.clone(), condition_steps=state.condition_steps.clone(),
                    value_steps=state.value_steps.clone(), gate_loads=loads, responsibility_mass=mass,
                    gate_entropy=-(probability * log_gate).sum(1).mean())


def _step_write(model, state, x, y, *, lr_q, lr_c, lr_v):
    """Apply a prefix-only admission mask and keep full-batch posterior diagnostics."""
    rates = torch.as_tensor(lr_q, dtype=torch.float64, device=model.Q.device).expand(ROUTES)
    assert rates[0] == 0, 'selective writes require a frozen QK slot 0'
    write = model.spec['write']
    cut, power = write['cut'], write['prior_power']
    if cut == 1 and power == 1:
        return latent.step(model, state, x, y, lr_q=lr_q, lr_c=lr_c, lr_v=lr_v)

    weights = latent._weights(model)
    log_gate, logits, _ = latent.predict_all(model, x)
    target = y[:, None, None].expand(-1, ROUTES, 1)
    log_y = logits.log_softmax(-1).gather(-1, target).squeeze(-1)
    log_joint = log_gate + log_y
    loss = -log_joint.logsumexp(1).mean()
    responsibility = log_joint.detach().softmax(1)
    public_log_prior = log_gate.detach()[:, 0]
    admit = torch.ones_like(public_log_prior, dtype=torch.bool) if cut == 1 else public_log_prior.exp() < cut
    mass = responsibility.sum(0)
    load = mass
    if power == 1 and admit.all():
        grads = dict(zip(weights, torch.autograd.grad(loss, tuple(weights.values())), strict=True))
    else:
        credit = (power * log_gate.detach() + log_y.detach()).softmax(1)
        mask_qk = write['scope'] in ('qk', 'both')
        mask_gate = write['scope'] in ('gate', 'both')
        qk_credit = credit * admit[:, None] if mask_qk else credit
        gate_credit = credit * admit[:, None] if mask_gate else credit
        objective = -(qk_credit * log_y).sum(1).mean() - (gate_credit * log_gate).sum(1).mean()
        value_grad, = torch.autograd.grad(loss, weights['V'], retain_graph=True)
        names = ('Q', 'K', *latent.CONDITION)
        block_grads = torch.autograd.grad(objective, tuple(weights[name] for name in names))
        grads = dict(zip(names, block_grads, strict=True), V=value_grad)
        if mask_qk:
            load = (responsibility * admit[:, None]).sum(0)
        if mask_gate and not admit.any():
            lr_c = 0.

    with torch.no_grad():
        loads = torch.bincount(responsibility.argmax(1), minlength=ROUTES)
        gate_loads = torch.bincount(log_gate.argmax(1), minlength=ROUTES)
        changes = latent._apply_adam(state, weights, grads, load, latent.CONDITION, lr_q, lr_c, lr_v)
        entropy = -(log_gate.exp() * log_gate).sum(1).mean()
        return dict(loss=loss.detach(), loads=loads, grad_norm=latent._norms(grads), delta_norm=latent._norms(changes),
                    qk_steps=state.qk_steps.clone(), condition_steps=state.condition_steps.clone(),
                    value_steps=state.value_steps.clone(), gate_loads=gate_loads,
                    responsibility_mass=mass, gate_entropy=entropy)


def step(model, state, x, y, group=None, *, lr_q, lr_c, lr_v):
    if model.mode == 'gain':
        if 'write' in model.spec:
            assert group is None, 'learned routing accepts no training groups'
            return _step_write(model, state, x, y, lr_q=lr_q, lr_c=lr_c, lr_v=lr_v)
        if model.spec['read'] == 'channels':
            assert group is None, 'learned routing accepts no training groups'
            return _step_channels(model, state, x, y, lr_q=lr_q, lr_c=lr_c, lr_v=lr_v)
        return latent.step(model, state, x, y, group, lr_q=lr_q, lr_c=lr_c, lr_v=lr_v)
    logits, _ = model(x, group)
    loss = F.cross_entropy(logits, y)
    weights = latent._weights(model)
    grads = dict(zip(weights, torch.autograd.grad(loss, tuple(weights.values())), strict=True))
    with torch.no_grad():
        loads = torch.bincount(group, minlength=ROUTES)
        changes = latent._apply_adam(state, weights, grads, loads, (), lr_q, lr_c, lr_v)
        return dict(loss=loss.detach(), loads=loads, qk_steps=state.qk_steps.clone(),
                    condition_steps=state.condition_steps.clone(), value_steps=state.value_steps.clone(),
                    grad_norm={name: core._norm(name, grads[name]) for name in ORACLE_PARAMETERS},
                    delta_norm={name: core._norm(name, changes[name]) for name in ORACLE_PARAMETERS})
