"""Control the direction of realized AdamW writes on the last two W2 banks."""
from hashlib import sha256
import math
from time import perf_counter

import numpy as np
import torch


METHODS = ('pc', 'norm', 'random')
LAYERS = (4, 5)
RANDOM_SEED = 9401
ENERGY_RTOL = 1e-3
FIELDS = ('dw_enabled', 'dw_native_sq', 'dw_pc_sq', 'dw_random_sq', 'dw_target_sq',
          'dw_final_sq', 'dw_max_relative_error', 'dw_final_pc_sq')
FLOP_FIELD = 'dw_projection_matrix_flops'


def axis_hashes(axes):
    rows = axes.detach().cpu().numpy().astype('<f8', copy=False)
    return {name: sha256(row.tobytes()).hexdigest() for name, row in zip(('pc', 'random'), rows, strict=True)}


def matrix_flops(hidden, dim, experts):
    # D @ [u, r] and stored displacement @ u. Outer products are elementwise.
    return 6 * len(LAYERS) * experts * hidden * dim


def initialize(base):
    tick = perf_counter()
    head = base.lm_head.weight.detach().to(device='cpu', dtype=torch.float64).numpy()
    scale = base.final_norm.weight.detach().to(device='cpu', dtype=torch.float64).numpy()
    rows = head * scale
    values, vectors = np.linalg.eigh(rows.T @ rows)
    assert np.isfinite(values[-2:]).all() and values[-1] > values[-2] >= 0.
    pc = vectors[:, -1]
    pc = pc * np.sign(pc[np.abs(pc).argmax()])
    random = np.random.default_rng(RANDOM_SEED).normal(size=pc.size)
    random /= np.linalg.norm(random)
    axes = torch.from_numpy(np.stack((pc, random))).to(base.lm_head.weight.device)
    receipt = dict(axis_sha256=axis_hashes(axes), gram_eigenvalues=values[-2:][::-1].tolist(),
                   axis_wall_seconds=perf_counter() - tick)
    return axes, receipt


def settings(cfg, axes_receipt, hidden, dim, experts):
    return dict(method=cfg['detail_write'], layers=list(LAYERS), phase='mix', steps=cfg['mix'],
                random_seed=RANDOM_SEED, energy_rtol=ENERGY_RTOL,
                projection_matrix_flops=matrix_flops(hidden, dim, experts), **axes_receipt,
                axes='FP64 uncentered Gram of the parent LM head scaled by final RMSNorm. The largest '
                     'absolute PC coordinate is positive. Random is a fixed normalized Gaussian vector.',
                write='D is the FP32 native AdamW displacement. PC doubles the orthogonal part. '
                      'Norm keeps the native direction. Random doubles the part orthogonal to its fixed axis. '
                      'Both controls match the PC Frobenius norm separately for each expert.',
                precision='Compute projections and scales in FP64. Measure final energy from rounded FP32 weights. '
                          'Zero native writes remain zero. Review uses native AdamW and logs zeros.',
                accounting='The matrix count includes two native-displacement projections and one final PC '
                           'projection. It excludes elementwise work, reductions, copies and CPU axis preparation.')


def banks(base):
    return tuple(base.layers[layer].expert_w2 for layer in LAYERS)


@torch.no_grad()
def capture(base):
    return torch.stack(banks(base))


def squared_norm(matrix):
    return matrix.square().sum(dim=(-2, -1))


def transform(delta, axes, method):
    """Return prescribed writes and their per-expert native and target energies."""
    with torch.autocast(delta.device.type, enabled=False):
        work = delta.double()
        pc, random = axes.unbind()
        projection = (work.flatten(0, -2) @ axes.T).reshape(*work.shape[:-1], 2)
        along_pc, along_random = projection.unbind(-1)
        pc_write = 2. * work - along_pc.unsqueeze(-1) * pc
        target = squared_norm(pc_write)
        native = squared_norm(work)
        if method == 'pc':
            write = pc_write
        else:
            candidate = work if method == 'norm' else 2. * work - along_random.unsqueeze(-1) * random
            energy = native if method == 'norm' else squared_norm(candidate)
            denominator = torch.where(energy == 0., 1., energy)
            write = candidate * (target / denominator).sqrt()[..., None, None]
        return write, native, along_pc.square().sum(-1), along_random.square().sum(-1), target


def audit(saved, cfg, phase):
    present = {key for key in saved if key.startswith('dw_')}
    if 'detail_write' not in cfg:
        assert not present
        return {}
    assert present == set(FIELDS)
    fields = {FIELDS[0]: int(saved[FIELDS[0]]), **{key: float(saved[key]) for key in FIELDS[1:]}}
    assert fields['dw_enabled'] == int(phase == 'mix')
    if phase == 'review':
        assert not any(fields.values())
        return fields
    native, pc, random, target, final, error, final_pc = (fields[key] for key in FIELDS[1:])
    assert all(math.isfinite(value) and value >= 0. for value in (native, pc, random, target, final, error, final_pc))
    assert pc <= native * (1. + 1e-12) and random <= native * (1. + 1e-12)
    assert math.isclose(target, 4. * native - 3. * pc, rel_tol=1e-12)
    assert error <= ENERGY_RTOL and math.isclose(final, target, rel_tol=ENERGY_RTOL)
    assert final_pc <= final * (1. + 1e-12)
    return fields


@torch.no_grad()
def apply(base, before, axes, method):
    """Replace W2 values after the caller's sole AdamW step."""
    params = banks(base)
    after = torch.stack(params)
    assert before.dtype == after.dtype == torch.float32
    with torch.autocast(after.device.type, enabled=False):
        delta = after - before
        write, native, pc, random, target = transform(delta, axes, method)
        stored = (before.double() + write).float()
        realized = stored.double() - before.double()
        final = squared_norm(realized)
        relative = (final - target).abs() / torch.where(target == 0., 1., target)
        projected = (realized.flatten(0, -2) @ axes[:1].T).square().sum()
        valid = ((target != 0.) | (final == 0.)).all()
        valid, *stats = torch.stack((valid, native.sum(), pc.sum(), random.sum(), target.sum(),
                                     final.sum(), relative.amax(), projected)).tolist()
    assert valid, 'An expert with zero target displacement moved'
    fields = dict(zip(FIELDS, (1, *stats), strict=True))
    audit(fields, {'detail_write': method}, 'mix')
    for param, value in zip(params, stored.unbind(), strict=True):
        param.copy_(value)
    return fields
