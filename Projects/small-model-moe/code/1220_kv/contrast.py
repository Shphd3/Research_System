"""Measure how F6 quantization preserves a same-token context contrast."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import context_swap as ctx
from split_context import separated
import value_quant as vq
from v6score import disable_tf32, load_net, score


SCHEMES = (('direct3', 'direct', 3), ('scalar3', 'scalar', 3),
           ('matrix3', 'matrix', 3), ('direct4', 'direct', 4))
SOURCE_FIELDS = ('f_host_sq', 'f_donor_sq', 'delta_sq')
ERROR_FIELDS = ('e_host_sq', 'e_donor_sq', 'e_host_dot_donor', 'error_delta_sq',
                'delta_dot_reconstructed', 'difference_identity_max_abs',
                'energy_identity_abs', 'identity_failed')
PREFIX_FIELDS = ('prefix_max_abs', 'prefix_sum_abs', 'prefix_drift')


def inner(x, y):
    return (x * y).sum(dim=(-2, -1), dtype=torch.float64)


def error_terms(host, donor, host_hat, donor_hat):
    """Audit the vector contrast and its error energy per document and KV head."""
    host, donor, host_hat, donor_hat = (value.double() for value in (host, donor, host_hat, donor_hat))
    delta = donor - host
    e_host, e_donor = host_hat - host, donor_hat - donor
    error_delta = e_donor - e_host
    reconstructed = donor_hat - host_hat
    vector_error = (reconstructed - (delta + error_delta)).abs()
    e_host_sq, e_donor_sq = inner(e_host, e_host), inner(e_donor, e_donor)
    cross = inner(e_host, e_donor)
    error_delta_sq = inner(error_delta, error_delta)
    energy_error = (error_delta_sq - (e_host_sq + e_donor_sq - 2 * cross)).abs()
    # Bound FP64 roundoff using the scale of the terms on each side of the identities.
    eps = torch.finfo(torch.float64).eps
    vector_scale = host.abs() + donor.abs() + host_hat.abs() + donor_hat.abs()
    energy_scale = error_delta_sq + e_host_sq + e_donor_sq + 2 * cross.abs()
    vector_bad = (vector_error > 8 * eps * vector_scale).any(dim=(-2, -1))
    energy_bad = energy_error > (8 + host.shape[-2] * host.shape[-1]) * eps * energy_scale
    result = dict(e_host_sq=e_host_sq, e_donor_sq=e_donor_sq, e_host_dot_donor=cross,
                  error_delta_sq=error_delta_sq, delta_dot_reconstructed=inner(delta, reconstructed),
                  difference_identity_max_abs=vector_error.amax(dim=(-2, -1)),
                  energy_identity_abs=energy_error)
    finite = torch.stack(tuple(result.values())).isfinite().all(dim=0)
    return {**result, 'identity_failed': vector_bad | energy_bad | ~finite}


def rebuild(v0, fused, item):
    packed, scale = vq.encode(v0, fused, item)
    return vq.restore(v0, vq.decode(packed, scale, item), item)


def score_block(net, rows, donors, buckets, plans, start, width, device):
    ids = torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device)
    donor_ids = torch.as_tensor(donors[:, :-1], dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, enabled=False):
        donor_logits, donor_path = ctx.capture_path(net, ctx.donor_input(ids, donor_ids, start, width, 0),
                                                   start, width)
        del donor_logits
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        before = perf_counter()
        host_logits, host_path = ctx.capture_path(net, ids, start, width)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        native_seconds = perf_counter() - before
        host_f, donor_f = host_path[6]['F'], donor_path[6]['F']
        v0 = host_path[6]['V0']
        v0_error = (v0 - donor_path[6]['V0']).abs().amax(dim=(1, 2, 3))
        host64, donor64 = host_f.double(), donor_f.double()
        delta = donor64 - host64
        source = {'f_host_sq': inner(host64, host64), 'f_donor_sq': inner(donor64, donor64),
                  'delta_sq': inner(delta, delta)}
        replacements = {'shifted': donor_f}
        terms = []
        for name, item in plans.items():
            host_hat, donor_hat = rebuild(v0, host_f, item), rebuild(v0, donor_f, item)
            replacements[f'{name}_host'], replacements[f'{name}_donor'] = host_hat, donor_hat
            terms.append(error_terms(host_f, donor_f, host_hat, donor_hat))
    del host_path, donor_path

    reference_prefix = host_logits[:, :start].clone()
    cached_native = [host_logits]
    del host_logits
    maxima = [torch.zeros(len(rows), dtype=torch.float32, device=device)]
    totals = [torch.zeros(len(rows), dtype=torch.float64, device=device)]

    def native(_ids):
        return cached_native.pop()

    def replay(_model, inputs, replacement):
        logits = ctx.replace_forward(net, inputs, 6, 'F', start, replacement)
        difference = (logits[:, :start] - reference_prefix).abs()
        maxima.append(difference.amax(dim=(1, 2)))
        totals.append(difference.sum(dim=(1, 2), dtype=torch.float64))
        return logits

    methods = {name: partial(replay, replacement=value) for name, value in replacements.items()}
    result = score(native, rows, buckets, methods, batch=len(rows), device=device)
    result['seconds'][0] = native_seconds
    prefix_max = torch.stack(maxima).cpu().numpy()
    return {**result, **{key: value.cpu().numpy() for key, value in source.items()},
            **{key: torch.stack([term[key] for term in terms], dim=1).cpu().numpy() for key in ERROR_FIELDS},
            'v0_max_abs': v0_error.cpu().numpy(), 'prefix_max_abs': prefix_max,
            'prefix_sum_abs': torch.stack(totals).cpu().numpy(), 'prefix_drift': prefix_max != 0}


@torch.inference_mode()
def run_panel(net, rows, donors, buckets, stats, start=256, width=64, batch=8, device='cuda'):
    """Return score arrays [arm, document, target] and source norms [document, KV head].

    Error decompositions and identity diagnostics are [document, scheme, KV head].
    Prefix diagnostics are [arm, document] and compare every logit at queries < start.
    """
    if donors.shape[1] != rows.shape[1] or len(donors) < len(rows):
        raise ValueError('Each host needs a donor of the same length')
    if start < 1 or width < 1 or start + width > rows.shape[1] - 1:
        raise ValueError('The F6 span must fit within the teacher-forcing input')
    device = torch.device(device)
    disable_tf32(device)
    plans = {name: vq.move_plan(vq.make_plan({6: stats[6]}, mode, bits), device)[6]
             for name, mode, bits in SCHEMES}
    chunks = []
    with separated(net, start):
        for offset in range(0, len(rows), batch):
            block = slice(offset, offset + batch)
            chunks.append(score_block(net, rows[block], donors[block], buckets, plans, start, width, device))

    result = {'names': chunks[0]['names']}
    for key in ('targets', 'bucket', 'nll', 'kl', 'hit', 'flip'):
        axis = 0 if key in ('targets', 'bucket') else 1
        result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=axis)
    result['seconds'] = np.stack([chunk['seconds'] for chunk in chunks]).sum(axis=0)
    for key in (*SOURCE_FIELDS, *ERROR_FIELDS, 'v0_max_abs'):
        result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=0)
    for key in PREFIX_FIELDS:
        result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=1)
    return {**result, 'schemes': np.asarray(tuple(plans)), 'write': np.asarray(6),
            'gap': np.asarray(0), 'start': np.asarray(start), 'width': np.asarray(width)}


def write_checked(out, result, command):
    with out.open('xb') as stream:
        np.savez_compressed(stream, **result, command=np.asarray(command))
    affected = result['names'][result['prefix_drift'].any(axis=1)]
    v0_error = result['v0_max_abs'].max()
    identity_failures = np.count_nonzero(result['identity_failed'])
    if affected.size or v0_error != 0 or identity_failures:
        raise AssertionError(f'Prefix drift arms={affected.tolist()}, V0 max error={v0_error:.9g}, '
                             f'identity failures={identity_failures}. Diagnostics saved to {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--stats', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--donors', type=Path, required=True)
    parser.add_argument('--buckets', type=Path, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    if args.rows.samefile(args.donors):
        raise ValueError('The CLI requires separate host and donor document panels')
    rows = np.load(args.rows, mmap_mode='r')
    donors = np.load(args.donors, mmap_mode='r')
    if not 0 < args.limit <= min(len(rows), len(donors)):
        raise ValueError('Both panels must cover the requested positive limit')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    net = load_net(args.ckpt)
    stats = torch.load(args.stats, map_location='cpu', weights_only=True)
    result = run_panel(net, rows[:args.limit], donors[:args.limit], np.load(args.buckets), stats,
                       batch=args.batch)
    write_checked(args.out, result, sys.argv)


if __name__ == '__main__':
    main()
