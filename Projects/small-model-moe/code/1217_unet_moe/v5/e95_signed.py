"""Equal-norm bases for the E82 query correction and sampled A/C statistics."""
from contextlib import contextmanager
import math

import torch


METHODS = ('rotate', 'signed', 'absolute')
PERIOD = 32
ATOL = 1e-6
INV_SQRT2 = 1. / math.sqrt(2.)
GROUPS = ('a', 'b', 'c')
COUNTS = tuple(f'qb_{group}_n' for group in GROUPS)
MEANS = tuple(f'qb_{group}_{axis}' for group in GROUPS for axis in ('a0', 'a1'))
FIELDS = ('qb_sample', *COUNTS, *MEANS, 'qb_ac_dot', 'qb_ac_negative', 'qb_max_norm_sq_error')


def settings(cfg):
    return dict(method=cfg['query_basis'], layer=4, head=3, sample_period=PERIOD,
                coefficient_dtype='float32', norm_sq_atol=ATOL, parameters_added=0,
                definition='Modify only the pair of pre-RoPE Q coefficients. Preserve their per-position squared norm.',
                diagnostics='Sample mix steps congruent to 1 modulo 32. Use supervised tail targets. '
                            'A is unseen in the visible prefix. C has a visible successor match. B is the remainder. '
                            'A/C statistics use all ordered A-by-C pairs in the batch. Empty denominators and '
                            'unsampled updates report zero.',
                accounting='Use the same matrix and attention work as E82qf. Coefficient scalar arithmetic, '
                           'diagnostic sorting, searches, and reductions are outside the matrix count.')


def sampled(cfg, step):
    return step <= cfg['mix'] and (step - 1) % PERIOD == 0


def coefficients(logit, probability, method):
    with torch.autocast(logit.device.type, enabled=False):
        logit, probability = logit.float(), probability.float()
        signed = 2. * probability - 1.
        if method == 'rotate':
            return torch.full_like(signed, INV_SQRT2), signed * INV_SQRT2
        # The root stays differentiable at saturated sigmoid outputs.
        half = (-.5 * logit.abs()).exp()
        shared = math.sqrt(2.) * half / (1. + half.square())
        return shared, signed if method == 'signed' else signed.abs()


@contextmanager
def capture(focus):
    records = []
    focus._basis_capture = records
    try:
        yield records
    finally:
        focus._basis_capture = None


def negative_pairs(a0, a1, a_sites, c_sites):
    # Only opposite signs can give a negative dot. For each A, count C ratios
    # strictly above a0_A / abs(a1_A) using two sorted vectors.
    magnitude = a1.abs()
    ratio = magnitude / torch.where(magnitude == 0., 1., a0)
    threshold = a0 / torch.where(magnitude == 0., 1., magnitude)
    total = a_sites.new_zeros((), dtype=torch.long)
    for positive in (a1 > 0., a1 < 0.):
        candidates = ratio.masked_fill(~(c_sites & ~positive & (magnitude > 0.)), -torch.inf).sort().values
        above = candidates.numel() - torch.searchsorted(candidates, threshold, right=True)
        total = total + (above * (a_sites & positive)).sum()
    return total


@torch.no_grad()
def diagnostics(sample, x, y, keep, common, echo):
    g, a0, a1 = sample
    with torch.autocast(x.device.type, enabled=False):
        length = x.shape[1]
        positions = torch.arange(length, device=x.device).expand_as(x)
        first = x.new_full((len(x), common.numel()), length)
        first.scatter_reduce_(1, x, positions, reduce='amin')
        labels = y.masked_fill(~keep, 0)
        tail = keep & ~common[labels]
        a = tail & (first.gather(1, labels) > positions)
        c = tail & echo
        b = tail & ~(a | c)
        masks = torch.stack((a, b, c)).flatten(1)
        counts = masks.sum(1)
        weights = torch.stack((a0.flatten(), a1.flatten()), dim=-1)
        means = (masks.unsqueeze(-1) * weights).sum(1) / counts.clamp_min(1)[:, None]
        dots = (means[0] * means[2]).sum()
        pairs = counts[0] * counts[2]
        negative = negative_pairs(weights[:, 0].contiguous(), weights[:, 1].contiguous(), masks[0], masks[2])
        norm_error = (a0.square() + a1.square() - ((1. - g).square() + g.square())).abs().amax()
        n_a, n_b, n_c, *values = torch.cat((counts.float(), means.flatten(),
                                          torch.stack((dots, negative / pairs.clamp_min(1), norm_error)))).tolist()
    return dict(zip(FIELDS, (1, int(n_a), int(n_b), int(n_c), *values), strict=True))


def audit(saved, cfg, step, tails):
    present = {key for key in saved if key.startswith('qb_')}
    if 'query_basis' not in cfg:
        assert not present
        return {}
    assert present == set(FIELDS)
    fields = {key: int(saved[key]) for key in ('qb_sample', *COUNTS)}
    fields.update({key: float(saved[key]) for key in FIELDS[1 + len(COUNTS):]})
    assert fields['qb_sample'] == int(sampled(cfg, step))
    if not fields['qb_sample']:
        assert not any(fields.values())
        return fields
    sizes = [fields[key] for key in COUNTS]
    assert all(0 <= count <= tails for count in sizes) and sum(sizes) == tails
    method = cfg['query_basis']
    for group, count in zip(GROUPS, sizes, strict=True):
        a0, a1 = (fields[f'qb_{group}_{axis}'] for axis in ('a0', 'a1'))
        if not count:
            assert a0 == a1 == 0.
        else:
            assert 0. <= a0 <= INV_SQRT2 + ATOL and a0 * a0 + a1 * a1 <= 1. + ATOL
            if method == 'rotate':
                assert abs(a0 - INV_SQRT2) <= ATOL and abs(a1) <= INV_SQRT2 + ATOL
            elif method == 'absolute':
                assert a1 >= 0.
    dot = fields['qb_a_a0'] * fields['qb_c_a0'] + fields['qb_a_a1'] * fields['qb_c_a1']
    assert abs(fields['qb_ac_dot'] - dot) <= ATOL
    negative = fields['qb_ac_negative']
    assert 0. <= negative <= 1.
    if not sizes[0] * sizes[2] or method != 'signed':
        assert negative == 0.
    assert 0. <= fields['qb_max_norm_sq_error'] <= ATOL
    return fields
