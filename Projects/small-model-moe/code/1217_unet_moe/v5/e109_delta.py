"""Parameter-only interventions on paired native model states."""
from contextlib import contextmanager
from hashlib import sha256
from math import sqrt

import torch

from e106_swap import group_definitions, same_bits


MODES = ('native', 'replace', 'zero', 'random', 'center')


def _center_delta(pair):
    x, y = (value.double() for value in pair)
    return .5 * (x + y), .5 * (x - y)


def _column_signs(name, width, seed, device):
    digest = sha256(f'{seed}:{name}'.encode()).digest()
    generator = torch.Generator(device='cpu').manual_seed(int.from_bytes(digest[:8], 'little'))
    signs = torch.randint(0, 2, (width,), generator=generator, device='cpu')
    return (2 * signs - 1).to(device=device, dtype=torch.float64)


@torch.no_grad()
def transplant_tensor(base, other, *, mode, name, seed=109):
    """Return X/Y tensors on the input device, using FP64 arithmetic and one FP32 cast.

    Each argument is an (X, Y) pair for one named FP32 parameter. Random
    flips columns of the replace displacement with a shared sign per column.
    Its displacement norm matches replace before rounding to FP32.
    """
    assert mode in MODES
    if mode == 'native':
        return tuple(value.clone() for value in base)
    center, delta = _center_delta(base)
    if mode == 'zero':
        return center.float(), center.float()
    other_center, other_delta = _center_delta(other)
    if mode == 'replace':
        delta = other_delta
    elif mode == 'center':
        center = other_center
    else:
        signs = _column_signs(name, delta.shape[-1], seed, delta.device)
        delta = delta + (other_delta - delta) * signs
    return (center + delta).float(), (center - delta).float()


def _group_definitions(model):
    atoms, unions = group_definitions(model)
    for i in range(1, model.depth + 1):
        layer = f'L{i}'
        unions[f'{layer}.FFN'] = atoms[f'{layer}.W1'] + atoms[f'{layer}.W2']
        unions[f'{layer}.VO'] = atoms[f'{layer}.V'] + atoms[f'{layer}.O']
    unions['no_lm_head'] = tuple(name for name in unions['all'] if name not in atoms['lm_head'])
    unions['body'] = tuple(name for name in unions['no_lm_head'] if name not in atoms['tok_emb'])
    return atoms, unions


class DeltaPair:
    """Use X/Y as work models and privately own detached copies of both endpoints.

    Pass early and late as (state_dict_X, state_dict_Y), in that order.
    `groups` maps names to parameter names. `intervene` yields the original
    work models in X/Y order and restores the requested base on exit.
    Use contexts sequentially. Construction leaves the work models in place.
    """

    @torch.no_grad()
    def __init__(self, x, y, *, early, late):
        self.models = (x, y)
        self.atoms, self.unions = _group_definitions(x)
        assert _group_definitions(y) == (self.atoms, self.unions)
        self.groups = dict(self.atoms, **self.unions)
        self._states = tuple(model.state_dict(keep_vars=True) for model in self.models)
        self._buffers = tuple(dict(model.named_buffers()) for model in self.models)
        self._params = tuple(dict(model.named_parameters()) for model in self.models)
        left, right = self._states
        device = next(x.parameters()).device
        assert left.keys() == right.keys() and self._buffers[0].keys() == self._buffers[1].keys()
        assert self._params[0].keys() == self._params[1].keys()
        self._trainable = {name for name, p in self._params[0].items() if p.requires_grad}
        assert self._trainable == {name for name, p in self._params[1].items() if p.requires_grad}
        for endpoint in (early, late):
            for state in endpoint:
                assert state.keys() == left.keys()
        self._snapshots = {'early': ({}, {}), 'late': ({}, {})}
        checks = []
        for name, reference in left.items():
            live = (reference, right[name])
            for value in live:
                assert (value.shape, value.dtype, value.device) == (reference.shape, reference.dtype, device)
            if name in self._trainable:
                assert reference.dtype == torch.float32
                checks.extend(value.isfinite().all() for value in live)
            else:
                checks.append(same_bits(*live))
            for base, states in (('early', early), ('late', late)):
                for target, state in zip(self._snapshots[base], states, strict=True):
                    value = state[name]
                    assert (value.shape, value.dtype) == (reference.shape, reference.dtype), name
                    copied = value.detach().to(device=device, copy=True)
                    target[name] = copied
                    checks.append(copied.isfinite().all() if name in self._trainable else same_bits(copied, reference))
        self._fixed_buffers = {}
        for name, buffer in self._buffers[0].items():
            other = self._buffers[1][name]
            assert (buffer.shape, buffer.dtype, buffer.device) == (other.shape, other.dtype, other.device)
            assert buffer.device == device
            checks.append(same_bits(buffer, other))
            if name not in left:
                self._fixed_buffers[name] = buffer.detach().clone()
        assert torch.stack(checks).all().item(), 'Nonfinite parameters or unequal fixed state'

    @torch.no_grad()
    def set_base(self, *, base):
        """Install the named endpoint exactly, including fixed state."""
        for live, snapshot, buffers in zip(self._states, self._snapshots[base], self._buffers, strict=True):
            for name, value in live.items():
                value.copy_(snapshot[name])
            for name, value in self._fixed_buffers.items():
                buffers[name].copy_(value)

    @torch.no_grad()
    def verify_restored(self, *, base):
        """Assert bitwise equality of both work states with the named endpoint."""
        checks = []
        for live, snapshot, buffers in zip(self._states, self._snapshots[base], self._buffers, strict=True):
            checks.extend(same_bits(value, snapshot[name]) for name, value in live.items())
            checks.extend(same_bits(buffers[name], value) for name, value in self._fixed_buffers.items())
        assert torch.stack(checks).all().item(), 'Work state differs from the requested base'

    @contextmanager
    def intervene(self, *, base, group, mode, seed=109):
        """Temporarily intervene relative to base='early' or base='late'."""
        assert mode in MODES
        selected = self.groups[group]
        source = self._snapshots[base]
        other = self._snapshots[{'early': 'late', 'late': 'early'}[base]]
        try:
            with torch.no_grad():
                self.set_base(base=base)
                if mode != 'native':
                    for name in selected:
                        if name in self._trainable:
                            values = transplant_tensor(tuple(state[name] for state in source),
                                                       tuple(state[name] for state in other),
                                                       mode=mode, name=name, seed=seed)
                            for live, value in zip(self._states, values, strict=True):
                                live[name].copy_(value)
            yield self.models
        finally:
            self.set_base(base=base)

    @torch.no_grad()
    def metrics(self):
        """Return full-parameter longitudinal metrics for every atom and union.

        Squared norms and dot products are accumulated in FP64 on device.
        Orthogonal norm is the residual from projecting dk onto d0. When
        d0 is zero, the residual is dk and retention and cosine are undefined.
        """
        early, late = (self._snapshots[base] for base in ('early', 'late'))
        names = self.unions['all']
        per_tensor = []
        for name in names:
            mu0, d0 = _center_delta(tuple(state[name] for state in early))
            muk, dk = _center_delta(tuple(state[name] for state in late))
            per_tensor.append(torch.stack((d0.square().sum(), dk.square().sum(), (d0 * dk).sum(),
                                           (muk - mu0).square().sum())))
        stats = dict(zip(names, torch.stack(per_tensor).cpu().tolist(), strict=True))
        result = {}
        for group, members in self.groups.items():
            d0_sq, dk_sq, dot, center_sq = (sum(stats[name][i] for name in members) for i in range(4))
            retention = dot / d0_sq if d0_sq else None
            d0_norm, dk_norm = sqrt(d0_sq), sqrt(dk_sq)
            residual_sq = dk_sq - retention * dot if retention is not None else dk_sq
            # Roundoff in the Gram identity can leave a small negative residual.
            result[group] = dict(parameters=sum(early[0][name].numel() for name in members),
                                 d0_norm=d0_norm, dk_norm=dk_norm, dot=dot, retention=retention,
                                 orthogonal_norm=sqrt(max(0., residual_sq)),
                                 cosine=dot / (d0_norm * dk_norm) if d0_sq and dk_sq else None,
                                 center_shift_norm=sqrt(center_sq))
        return result
