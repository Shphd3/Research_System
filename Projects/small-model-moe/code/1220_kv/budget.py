"""Compare low-constant quantization controls with FP16 cache replay."""

import torch

import fit_controls
import value_quant as vq
from v6cache import SOURCE, materialized


CONTROL_MODES = ('mean', 'post', 'weighted', 'split', 'source_shuffle', 'diagonal')
BASE_MODES = {'direct': 'direct', 'bare': 'direct', 'matrix': 'matrix', 'scalar': 'scalar',
              'optim': 'direct', 'matrix_optim': 'matrix'}


def reduced(stats, k):
    """Fit a scalar baseline plus a rank-k correction in the ridge metric."""
    result = {}
    for write, record in stats.items():
        gram = record['source'].to(device='cpu', dtype=torch.float64)
        hkv, twice_d, _ = gram.shape
        d = twice_d // 2
        xx, xy = gram[:, :d, :d], gram[:, :d, d:]
        xx_diag = xx.diagonal(dim1=-2, dim2=-1)
        a = (xy.diagonal(dim1=-2, dim2=-1).sum(-1) / xx_diag.sum(-1))[:, None, None]
        if k == 0:
            u = a.new_empty((hkv, d, 0))
            right = a.new_empty((hkv, 0, d))
        else:
            eye = torch.eye(d, dtype=torch.float64, device='cpu')
            ridge = 1e-5 * xx_diag.mean(-1)
            covariance = xx + ridge[:, None, None] * eye
            chol_t = torch.linalg.cholesky(covariance).transpose(-2, -1)
            b = torch.linalg.solve(covariance, xy)
            left, singular, vh = torch.linalg.svd(chol_t @ (b - a * eye), full_matrices=False)
            u = torch.linalg.solve_triangular(chol_t, left.narrow(-1, 0, k), upper=True)
            right = singular.narrow(-1, 0, k).unsqueeze(-1) * vh.narrow(-2, 0, k)
        result[write] = tuple(tensor.float().contiguous() for tensor in (a, u, right))
    return result


def build(stats, mode, bits=3, controls=None):
    if mode in CONTROL_MODES:
        plan = controls[mode]
        if any(item['bits'] != bits for item in plan.values()):
            raise ValueError(f'{mode} was calibrated at a different bit width')
        return move(plan, 'cpu')

    factors = reduced(stats, int(mode[4:])) if mode.startswith('rank') else None
    base_mode = 'direct' if factors is not None else BASE_MODES[mode]
    base = vq.make_plan(stats, base_mode, bits, rotate=mode != 'bare')
    return {
        write: {'H': item['H'], 'levels': item['levels'], 'bits': item['bits'],
                'U': item['B'], 'D': item['B'], 'mean': None,
                'polish': mode in ('optim', 'matrix_optim'),
                **({'factors': factors[write]} if factors is not None else {})}
        for write, item in base.items()
    }


def move(plan, device):
    """Move each shared tensor object once and preserve aliases in the plan."""
    moved = {}

    def visit(value):
        if isinstance(value, torch.Tensor):
            key = id(value)
            if key not in moved:
                moved[key] = value.to(device)
            return moved[key]
        if isinstance(value, tuple):
            return tuple(visit(part) for part in value)
        if isinstance(value, dict):
            return {key: visit(part) for key, part in value.items()}
        return value

    return visit(plan)


def nbytes(plan):
    storages = {}

    def visit(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            storages[storage._cdata] = storage.nbytes()
        elif isinstance(value, dict):
            for part in value.values():
                visit(part)
        elif isinstance(value, tuple):
            for part in value:
                visit(part)

    visit(plan)
    return sum(storages.values())


def predict_reduced(x, factors):
    a, u, right = factors
    repeats = x.shape[1] // a.shape[0]
    if repeats != 1:
        a, u, right = (part.repeat_interleave(repeats, dim=0) for part in factors)
    baseline = x * a
    return baseline if u.shape[-1] == 0 else baseline + (x @ u) @ right


def encode(v0, fused, item):
    if 'factors' in item:
        fused = fused - predict_reduced(v0, item['factors'])
    return fit_controls.encode_control(v0, fused, item)


def restore(x, az, item):
    restored = fit_controls.restore_control(x, az, item)
    if 'factors' in item:
        restored = restored + predict_reduced(x, item['factors'])
    return restored


@torch.inference_mode()
def replay(net, ids, plan, key_item=None):
    v0 = fused = rounded_key = None

    def attend(loop, q, k, values, mask, window, native):
        nonlocal v0, fused, rounded_key
        write = SOURCE[loop]
        item = plan.get(write)
        if loop == 0:
            v0 = values.half().float()
        if loop == write:
            if key_item is not None and write in (4, 6):
                z = vq.decode(*vq.encode(k, k, key_item), key_item)
                rounded_key = vq.restore(k, z, key_item)
            else:
                rounded_key = k.half().float()
            if loop != 0:
                fresh = values[..., net.dh:]
                fused = fresh.half().float() if item is None else vq.decode(*encode(v0, fresh, item), item)
        if loop == 0:
            return native(q, rounded_key, v0, mask)
        read = native(q, rounded_key, torch.cat((v0, fused), dim=-1), mask)
        if item is None:
            return read
        x, az = read.split(net.dh, dim=-1)
        return torch.cat((x, restore(x, az, item)), dim=-1)

    previous = net.attention_transform
    try:
        net.attention_transform = attend
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return net(ids)
    finally:
        net.attention_transform = previous


def forward(net, ids, plan):
    if plan is None:
        return materialized(net, ids, None)
    return replay(net, ids, plan)


def K_only(net, ids, bits=3, rotate=True):
    """Replay quantized post-RoPE K4 and K6 with all value slots in FP16."""
    item = {'B': None, 'H': vq.signed_hadamard(net.dh).to(ids.device) if rotate else None,
            'levels': torch.tensor(vq.normal_levels(bits), dtype=torch.float32, device=ids.device),
            'bits': bits}
    return replay(net, ids, {}, key_item=item)
