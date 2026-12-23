"""Detached, per-loop residual logits for the V7 routed experts."""

import torch
from torch import nn

from need_write import NEED_MODES
from revisit import REVISIT_MODES, Revisit
from source_gate import SourceGate
from split_write import SPLIT_MODES, SplitWrite


DELTA_MODES = ('coupled', 'gain', 'pick', 'view')
BIAS_MODES = ('defer', 'phase')
BANK_MODES = ('bank_cached', 'bank_compact')
DEFER_BANK_MODES = ('defer_cached', 'defer_compact')
SLOT_MODES = ('defer_mix', 'defer_credit')
SOURCE_MODES = ('source_static', 'source_tied', 'source_split')


class DeltaView(nn.Module):
    """Per-expert coefficients for the two final Loop FFNs."""

    def __init__(self, d, experts, mode):
        super().__init__()
        self.mode = mode
        self.A = nn.Parameter(torch.zeros(2, experts, d, dtype=torch.float32))

    def input(self, norm, unit_rms, z, xf, previous):
        if self.mode == 'gain':
            return xf
        return norm(unit_rms(z) - previous)


def remaining(u, v):
    """Remove positive alignment with v independently in each four-channel block."""
    shape = u.shape
    u = u.float().unflatten(-1, (-1, 4))
    v = v.float().unflatten(-1, (-1, 4))
    alignment = (u * v).sum(dim=-1, keepdim=True).relu()
    energy = v.square().sum(dim=-1, keepdim=True)
    return (u - v * (alignment / (energy + 1.e-6))).reshape(shape)


def _rms(x):
    x = x.detach().float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.e-6)


class ResidualRouter(nn.Module):
    def __init__(self, d, experts, loops, mode, width=32):
        super().__init__()
        if mode not in ('common', 'previous', 'current'):
            raise ValueError(f'Unknown residual routing mode: {mode!r}')
        self.mode = mode
        self.need = nn.Linear(d, width, bias=False)
        self.given = nn.Linear(d, width, bias=False)
        self.write = nn.ModuleList(nn.Linear(width, experts, bias=False) for _ in range(loops - 1))
        for layer in self.write:
            nn.init.zeros_(layer.weight)

    def forward(self, xf, carry, step_idx):
        context = xf if self.mode == 'current' else carry
        with torch.autocast(device_type=xf.device.type, enabled=False):
            u = self.need(_rms(xf))
            v = self.given(_rms(context))
            return self.write[step_idx - 1](remaining(u, v)).float()


def attach(model, mode, width=32):
    """Attach the requested policy after loading the original model and optimizers."""
    if mode == 'native':
        return None
    if model.stride != 1 or model.aux_ntp != 0:
        raise ValueError('Residual routing requires stride=1 and aux_ntp=0')
    ffn = model.ffn
    if any(hasattr(ffn, name) for name in ('extra_gates', 'write_policy', 'delta_view', 'bias_policy',
                                          'bank_policy', 'source_gate', 'split_write', 'revisit')):
        raise ValueError('A routing policy is already attached')
    if mode in BANK_MODES:
        if (model.n_loops, model.narrow, ffn.k, ffn.route_act) != (10, False, 3, 'sigmoid'):
            raise ValueError('Expert banks require ten full-width loops with native sigmoid Top3 routing')
        ffn.bank_policy = mode.removeprefix('bank_')
        return None
    defer_bank = mode in DEFER_BANK_MODES
    slot = mode in SLOT_MODES
    use_source = mode in SOURCE_MODES
    split = mode in SPLIT_MODES
    revisit = mode in REVISIT_MODES
    need = mode in NEED_MODES
    if mode in BIAS_MODES or defer_bank or slot or use_source or split or revisit or need:
        if (model.n_loops, model.narrow, ffn.k, ffn.route_act, ffn.aux_free, ffn.per_loop_bias) != (
                10, False, 3, 'sigmoid', True, False):
            raise ValueError('Bias read policies require ten full-width loops with shared aux-free sigmoid Top3 bias')
        if need:
            if not (ffn.route_norm and ffn.n_shared > 0 and ffn.shared_gate):
                raise ValueError('Need writes require normalized routing and a gated shared FFN')
            ffn.need_write_policy = mode
            ffn.bias_policy = 'defer'
            ffn.bank_policy = 'compact'
            return None
        if split:
            if (ffn.n_shared <= 0 or ffn.n_shared_stages != 3 or not ffn.shared_gate or not ffn.route_norm
                    or tuple(model.shared_stage_map) != (0, 0, 0, 0, 1, 1, 1, 2, 2, 2)):
                raise ValueError('Split writes require three V7 shared stages, a shared gate, and normalized routing')
            ffn.split_write = SplitWrite(ffn.sh_w2_list[2].weight, mode)
            ffn.bias_policy = 'defer'
            ffn.bank_policy = 'compact'
            return ffn.split_write
        if revisit:
            if not ffn.route_norm:
                raise ValueError('Revisit requires normalized routing')
            ffn.revisit = Revisit(ffn.d, mode).to(device=ffn.w1.device)
            ffn.bias_policy = 'defer'
            ffn.bank_policy = 'compact'
            return ffn.revisit
        if use_source:
            if not ffn.route_norm:
                raise ValueError('Source gates require normalized routing')
            ffn.source_gate = SourceGate(ffn.d, ffn.E, mode).to(device=ffn.w1.device)
            ffn.bias_policy = 'defer'
            ffn.bank_policy = 'compact'
            return ffn.source_gate
        if mode == 'phase':
            ffn.register_buffer('bias_phase', torch.zeros(model.n_loops, ffn.E, dtype=torch.float32,
                                                          device=ffn.expert_bias.device))
        if slot:
            if not ffn.route_norm or ffn.E < 4:
                raise ValueError('Slot competition requires normalized routing and at least four experts')
            ffn.bank_policy = 'compact'
            ffn.slot_policy = mode
        elif defer_bank:
            ffn.bank_policy = mode.removeprefix('defer_')
        ffn.bias_policy = 'defer' if defer_bank or slot else mode
        return None
    if mode in DELTA_MODES:
        if model.n_loops != 10 or model.narrow:
            raise ValueError('Delta views require ten loops and the full residual width')
        ffn.delta_view = DeltaView(ffn.d, ffn.E, mode).to(device=ffn.w1.device)
        return ffn.delta_view
    if mode in ('tilt', 'shift'):
        ffn.write_policy = mode
        return None
    router = ResidualRouter(ffn.d, ffn.E, model.n_loops, mode, width)
    router.to(device=ffn.w1.device, dtype=torch.float32)
    ffn.extra_gates = router
    return router
