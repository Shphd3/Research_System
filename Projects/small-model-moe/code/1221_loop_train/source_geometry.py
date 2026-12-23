"""Measure the local E182 response outside the native roster's weighting span."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from bias_causality import BATCH, EXPERTS, LOOPS, PARENT_SHA, PARENT_STEP, SEQ, digest, require, save_json
from route import attach


PREFIX = 128
STEPS = (8, 9)
FD_POSITIONS = 8
FD_STEP = 1e-3
QUANTILES = (0., .05, .25, .5, .75, .95, 1.)


def full_prefix_mask(length, window, device):
    require(device.type == 'cpu' and 0 < length <= PREFIX and (window is None or window >= length),
            'Expected a CPU prefix covered by the full causal window')
    return None


def dense_attention(q, k, v, *, score_mod, block_mask, enable_gqa):
    require(block_mask is None and q.shape[-2] == k.shape[-2] <= PREFIX, 'Expected square short-prefix attention')
    if enable_gqa:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scores = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -.5
    if score_mod is not None:
        scores = 12 * (scores / 12).tanh()
    future = torch.ones(scores.shape[-2:], device=scores.device, dtype=torch.bool).triu(1)
    return scores.masked_fill(future, -torch.inf).softmax(dim=-1) @ v


def swiglu_direction(x, v, w1, w3, w2):
    left, right = x @ w1, x @ w3
    s = left.sigmoid()
    silu = F.silu(left)
    derivative = s + left * s * (1 - s)
    value = (silu * right) @ w2
    tangent = ((derivative * (v @ w1)) * right + silu * (v @ w3)) @ w2
    return value, tangent


def finite_difference(x, v, w1, w3, w2):
    x, v, w1, w3, w2 = (part.double() for part in (x, v, w1, w3, w2))
    _, analytic = swiglu_direction(x, v, w1, w3, w2)
    plus, minus = x + FD_STEP * v, x - FD_STEP * v
    f_plus = (F.silu(plus @ w1) * (plus @ w3)) @ w2
    f_minus = (F.silu(minus @ w1) * (minus @ w3)) @ w2
    measured = (f_plus - f_minus) / (2 * FD_STEP)
    torch.testing.assert_close(measured, analytic, rtol=1e-3, atol=1e-7)
    return (measured - analytic).norm(dim=-1) / analytic.norm(dim=-1).clamp_min(1e-30)


def roster(ffn, x, step):
    scores = ffn.gates[step](x).float().sigmoid()
    idx = (scores + ffn.expert_bias).topk(3, dim=-1).indices
    w = scores.gather(1, idx)
    return idx, w / (w.sum(dim=-1, keepdim=True) + 1e-9)


def expert_responses(ffn, x, v, idx):
    values = x.new_empty((*idx.shape, x.shape[-1]))
    tangents = torch.empty_like(values)
    errors = []
    for expert in idx.unique().tolist():
        pos, slot = torch.where(idx == expert)
        weights = ffn.w1[expert], ffn.w3[expert], ffn.w2[expert]
        values[pos, slot], tangents[pos, slot] = swiglu_direction(x[pos], v[pos], *weights)
        sample = pos[pos < FD_POSITIONS]
        if sample.numel():
            errors.append(finite_difference(x[sample], v[sample], *weights))
    return values, tangents, torch.cat(errors)


def residual_energy(response, basis):
    coeff = torch.linalg.pinv(basis) @ response.transpose(1, 2)
    residual = response - (basis @ coeff).transpose(1, 2)
    return residual.square().sum(dim=(1, 2))


def projection_energies(values, tangents, weights):
    values, tangents, weights = (part.double() for part in (values, tangents, weights))
    mass = weights.sum(dim=1, keepdim=True)
    w = (weights / torch.where(mass == 0, 1., mass)).unsqueeze(-1)
    common = (w * tangents).sum(dim=1, keepdim=True)
    response = w * (tangents - common)
    basis = (values[:, :2] - values[:, 2:3]).transpose(1, 2)
    joint_basis = torch.cat((basis, common.transpose(1, 2)), dim=-1)
    return torch.stack((response.square().sum(dim=(1, 2)), residual_energy(response, basis),
                        residual_energy(response, joint_basis)), dim=1)


def measure_ffn(ffn, x, v, step):
    x, v = x.flatten(0, 1), v.flatten(0, 1)
    require(torch.isfinite(x).all() and torch.isfinite(v).all(), f'Non-finite L{step} inputs')
    idx, weights = roster(ffn, x, step)
    values, tangents, errors = expert_responses(ffn, x, v, idx)
    require(torch.isfinite(values).all() and torch.isfinite(tangents).all() and torch.isfinite(errors).all(),
            f'Non-finite L{step} response')
    return (projection_energies(values, tangents, weights), float(x.double().square().sum()),
            float(v.double().square().sum()), x.numel(), float(errors.max()), errors.numel())


def summarize(parts):
    energies = torch.cat([part[0] for part in parts])
    require(torch.isfinite(energies).all(), 'Non-finite projection energy')
    total = energies[:, 0]
    nonzero = total > 0
    require(nonzero.any(), 'No positions have nonzero E182 response energy')
    result = dict(positions=len(total), nonzero_response_positions=int(nonzero.sum()),
                  response_energy=float(total.sum()), input_rms=(sum(p[1] for p in parts) / sum(p[3] for p in parts)) ** .5,
                  source_delta_rms=(sum(p[2] for p in parts) / sum(p[3] for p in parts)) ** .5,
                  finite_difference_max_relative_error=max(p[4] for p in parts),
                  finite_difference_expert_positions=sum(p[5] for p in parts))
    for i, name in enumerate(('after_reweighting', 'after_reweighting_and_common'), 1):
        local = energies[nonzero, i] / total[nonzero]
        quantiles = torch.quantile(local, torch.tensor(QUANTILES, dtype=local.dtype))
        result[name] = dict(remaining_energy_fraction=float(energies[:, i].sum() / total.sum()),
                            per_position_quantiles=dict(zip(map(str, QUANTILES), quantiles.tolist(), strict=True)))
    return result


def read_batches(panel, vocab):
    batches, sources = [], []
    for i in range(2):
        path = panel / f'batch_{i:03d}.npz'
        with np.load(path, allow_pickle=False) as archive:
            ids = archive['ids']
        require(ids.shape == (BATCH, SEQ) and ids.dtype.kind in 'iu', f'Invalid token layout in {path.name}')
        prefix = ids[:, :PREFIX]
        require(((prefix >= 0) & (prefix < vocab)).all(), f'Invalid prefix token in {path.name}')
        batches.append(torch.from_numpy(prefix.astype(np.int64)))
        sources.append(dict(file=path.name, sha256=digest(path), rows=len(prefix)))
    return batches, sources


@torch.inference_mode()
def audit(parent, panel):
    parent_sha = digest(parent)
    require(parent_sha == PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    import compat
    import train_d3_v6_ceiling as source

    compat.install(source)
    import pair_single
    import v7_arch

    ck = torch.load(parent, weights_only=False, map_location='cpu', mmap=True)
    config = ck['config']
    cfg = config['model']
    require(ck['step'] == PARENT_STEP and list(ck['arms']) == config['arms'] == ['base'], 'Expected V7 Base at step 26200')
    require((cfg['d_model'], cfg['seq']) == (384, SEQ), 'Unexpected parent width or sequence length')
    model = pair_single.build_model(v7_arch, cfg).to(device='cpu', dtype=torch.float32).eval()
    model.load_state_dict(ck['arms']['base']['model'], strict=True)
    del ck
    ffn = model.ffn
    require((ffn.E, model.n_loops) == (EXPERTS, LOOPS), 'Unexpected parent expert geometry')
    ids_batches, files = read_batches(panel, cfg['vocab'])
    bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()
    measured = {step: [] for step in STEPS}
    captured, differences = {}, []

    def capture(_ffn, args, kwargs):
        step = kwargs['step_idx']
        if step in STEPS:
            require(step not in captured, f'Duplicate L{step} FFN call')
            captured[step] = args[0], kwargs['source_delta']

    with (patch.object(v7_arch, '_flex_attn_compiled', dense_attention),
          patch.object(model, '_get_block_mask', full_prefix_mask), torch.autocast('cpu', enabled=False)):
        references = [model(ids)[0] for ids in ids_batches]
        attach(model, 'source_split')
        for ids in ids_batches:
            with ffn.register_forward_pre_hook(capture, with_kwargs=True):
                logits, _ = model(ids)
            reference = references.pop(0)
            require(logits.shape == reference.shape == (*ids.shape, cfg['vocab']), 'Unexpected logit layout')
            for lhs, rhs in zip(logits, reference, strict=True):
                require(torch.isfinite(lhs).all() and torch.isfinite(rhs).all(), 'Non-finite logits')
                differences.append(float((lhs - rhs).abs().max()))
            require(max(differences) <= 1e-5, 'Zero-initialized source_split changed native logits')
            del logits, reference, lhs, rhs
            require(tuple(captured) == STEPS, 'Missing L8 or L9 source input')
            for step, (x, v) in captured.items():
                measured[step].append(measure_ffn(ffn, x, v, step))
            captured.clear()
    require(torch.equal(ffn.expert_bias, bias) and torch.equal(ffn.usage_ema, usage), 'Evaluation changed routing buffers')
    return dict(parent=str(parent.resolve()), parent_sha256=parent_sha, parent_step=PARENT_STEP, model=cfg,
                panel=str(panel.resolve()), batches=files, rows=sum(item['rows'] for item in files), prefix_tokens=PREFIX,
                modes=['native', 'source_split_zero'], device='cpu', dtype='float32', attention='dense_causal',
                logits_max_abs_diff=max(differences), finite_difference_step=FD_STEP,
                layers={f'L{step}': summarize(parts) for step, parts in measured.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'panel', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    torch.set_float32_matmul_precision('highest')
    save_json(args.output, audit(args.parent, args.panel))


if __name__ == '__main__':
    main()
