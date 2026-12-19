"""Position-local two-branch QK correction for one E59 attention head."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

import e95_signed


GATE_SEED = 71219
TRAINABLE_COEFFICIENTS = {
    'shared': (),
    'random': (),
    'fixed': (),
    'learn_z': ('w', 'b'),
    'learn': ('w', 'u', 'v', 'b'),
    'query': ('w', 'v', 'b'),
}


def initial_coefficients(rule, dim):
    if rule in ('random', 'learn_z', 'learn'):
        rng = torch.Generator(device='cpu').manual_seed(GATE_SEED)
        w = torch.randn(dim, generator=rng, device='cpu', dtype=torch.float32) / math.sqrt(dim)
    else:
        w = torch.zeros(dim, device='cpu', dtype=torch.float32)
    u = w.new_tensor(2. if rule in ('fixed', 'learn', 'query') else 0.)
    return dict(w=w, u=u, v=w.new_zeros(()), b=w.new_zeros(()))


def parameter_counts(rule, dim, head_dim, *, part=None):
    branch = (2 if part is None else 1) * dim * head_dim
    widths = dict(w=dim, u=1, v=1, b=1)
    gate = sum(widths[name] for name in TRAINABLE_COEFFICIENTS[rule])
    return dict(parameters_per_branch=branch, gate_trainable_parameters=gate,
                fixed_coefficient_elements=dim + 3 - gate, trainable_parameters=2 * branch + gate,
                active_parameters=2 * branch + gate)


def gate_probability(z, mass, cue, w, u, v, b):
    """Return the shared FP32 mixing probability at each causal position."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        projected = F.linear(z.detach().float(), w.float().unsqueeze(0)).squeeze(-1)
        logits = projected + (2. * mass.detach().float() - 1.) * u.float()
        return (logits + cue.detach().float() * v.float() + b.float()).sigmoid()


class FocusQK(nn.Module):
    def __init__(self, reference, dim, head_dim, spec):
        super().__init__()
        self.scale = spec['scale']
        self.part = spec.get('part')
        self.query_gain = spec['gain'] if spec['gate'] == 'query' else None
        self._query_capture = None
        self._writer_capture = None
        self.query_basis = None
        self._basis_capture = None
        self.fallback = None
        start = spec['head'] * head_dim
        self.rows = slice(start, start + head_dim)
        width = (4 if self.part is None else 2) * head_dim
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Linear(dim, width, bias=False, device='cpu', dtype=reference.dtype)
        nn.init.zeros_(self.projection.weight)
        trainable = TRAINABLE_COEFFICIENTS[spec['gate']]
        for name, value in initial_coefficients(spec['gate'], dim).items():
            if name in trainable:
                self.register_parameter(name, nn.Parameter(value))
            else:
                self.register_buffer(name, value)
        self.to(device=reference.device)

    @contextmanager
    def capture_query(self):
        captured = []
        self._query_capture = captured
        try:
            yield captured
        finally:
            self._query_capture = None
            captured.clear()

    @contextmanager
    def capture_writer(self):
        captured = []
        self._writer_capture = captured
        try:
            yield captured
        finally:
            self._writer_capture = None
            captured.clear()

    def single(self, z, activation, mass, cue):
        g = gate_probability(z, mass, cue, self.w, self.u, self.v, self.b).unsqueeze(-1)
        first, second = self.projection(z).chunk(2, dim=-1)
        delta = self.scale * ((1. - g) * first + g * second)
        head = (activation[..., self.rows] + delta).to(activation.dtype)
        return torch.cat((activation[..., :self.rows.start], head, activation[..., self.rows.stop:]), dim=-1)

    def forward(self, z, q, k, mass, cue):
        if self.query_gain is None:
            gq = gk = gate_probability(z, mass, cue, self.w, self.u, self.v, self.b)
        else:
            with torch.autocast(device_type=z.device.type, enabled=False):
                mass = mass.detach().float()
                base = (2. * mass - 1.) * self.u.float()
                projected = F.linear(z.detach().float(), self.w.float().unsqueeze(0)).squeeze(-1)
                score = projected + self.b.float() + math.sqrt(z.shape[-1]) * self.v.float() * cue.detach().float()
                gk = base.sigmoid()
                query_logit = base + self.query_gain * mass * score
                gq = query_logit.sigmoid()
            if self._query_capture is not None:
                self._query_capture.append((score, mass))
        projected = self.projection(z)
        if self._writer_capture is not None:
            projected.retain_grad()
            self._writer_capture.append((z.detach(), gq.detach(), projected))
        gk = gk.unsqueeze(-1)
        dq0, dk0, dq1, dk1 = projected.chunk(4, dim=-1)
        if self.query_basis is None:
            gq = gq.unsqueeze(-1)
            dq = self.scale * ((1. - gq) * dq0 + gq * dq1)
        else:
            a0, a1 = e95_signed.coefficients(query_logit, gq, self.query_basis)
            if self._basis_capture is not None:
                self._basis_capture.append((gq.detach(), a0.detach(), a1.detach()))
            dq = self.scale * (a0.unsqueeze(-1) * dq0 + a1.unsqueeze(-1) * dq1)
        if self.fallback is not None:
            dq = dq * self.fallback(z, mass)
        dk = self.scale * ((1. - gk) * dk0 + gk * dk1)
        start, stop = self.rows.start, self.rows.stop
        q_head = (q[..., self.rows] + dq).to(q.dtype)
        k_head = (k[..., self.rows] + dk).to(k.dtype)
        return (torch.cat((q[..., :start], q_head, q[..., stop:]), dim=-1),
                torch.cat((k[..., :start], k_head, k[..., stop:]), dim=-1))
