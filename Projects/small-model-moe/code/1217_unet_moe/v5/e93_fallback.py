"""Prefix-only attenuation of the L5H4 private query correction."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F


METHODS = ('ce', 'constant', 'frequency', 'shuffle')
TEACHERS = ('frequency', 'shuffle')
LAYER = 4
PRIOR, BCE_COEFFICIENT = .2, .01
INITIAL_LOGIT = math.log(PRIOR / (1. - PRIOR))
COUNT_FIELDS = ('qf_train', 'qf_bce_enabled', 'qf_low_n', 'qf_high_n',
                'qf_low_tail_n', 'qf_low_common_n')
LOSS_FIELDS = ('qf_bce_raw', 'qf_bce_coefficient', 'qf_bce_weighted')
MOMENT_FIELDS = tuple(f'qf_{group}_{key}' for group in ('low', 'high')
                      for key in ('a_mean', 'a_second', 'p_mean')) + ('qf_low_tail_a_mean', 'qf_low_common_a_mean')
FIELDS = (*COUNT_FIELDS, *LOSS_FIELDS, *MOMENT_FIELDS)
FLOP_FIELDS = ('qf_forward_matrix_flops', 'qf_weight_backward_matrix_flops')


def parameter_count(dim):
    return dim + 1


def matrix_flops(inputs, dim, mix):
    forward = 2 * inputs * dim
    return dict(zip(FLOP_FIELDS, (forward, forward * int(mix)), strict=True))


def settings(cfg, dim):
    method = cfg['q_fallback']
    count = parameter_count(dim)
    return dict(method=method, layer=LAYER, head=3, trainable_parameters=count, active_parameters=count,
                optimizer_steps=cfg['mix'], initial_logit=INITIAL_LOGIT,
                bce_coefficient=BCE_COEFFICIENT if method in TEACHERS else 0.,
                definition='In FP32 form p = sigmoid(logit(.2) + w*z + b) with detached norm1 z and zero '
                           'initial w and b. Constant uses zero features. Multiply the blended private Q '
                           'correction by a = 1 + 1.25*(1-clamp(m,0,1))*(.2-p) before adding it to native Q.',
                gradients='CE and constant use the full factual objective in mix. Frequency and shuffle stop '
                          'the coefficient gradient and train only w and b with mean BCE. Shuffle rolls the '
                          'gold tail labels by one document. Review uses the learned coefficient and skips '
                          'both parameter updates. Labels are read after the factual model call.',
                diagnostics='Use supervised targets. Split at m < .5. Record E[a], E[a^2], E[p], '
                            'and E[a] by true frequency in the low-mass group. Empty means are blank.',
                matrix_flops_per_input=dict(forward=2 * dim, mix_weight_backward=2 * dim, review_weight_backward=0))


class QueryFallback(nn.Module):
    def __init__(self, reference, dim, method, mix_steps):
        super().__init__()
        self.method, self.mix_steps = method, mix_steps
        self.w = nn.Parameter(torch.zeros(1, dim, device=reference.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(1, device=reference.device, dtype=torch.float32))
        self._record = None

    @contextmanager
    def capture(self, mix):
        records = []
        self._record = mix, records
        try:
            yield records
        finally:
            self._record = None
            records.clear()

    def forward(self, z, mass):
        record = self._record
        mix = record is not None and record[0]
        with torch.autocast(z.device.type, enabled=False):
            features = z.detach().float()
            if self.method == 'constant':
                features = torch.zeros_like(features)
            with torch.set_grad_enabled(mix and torch.is_grad_enabled()):
                logits = F.linear(features, self.w, self.b).squeeze(-1) + INITIAL_LOGIT
            p = logits.sigmoid()
            if self.method in TEACHERS:
                p = p.detach()
            mass = mass.detach().float()
            a = 1. + 1.25 * (1. - mass.clamp(0., 1.)) * (PRIOR - p)
        if record is not None:
            record[1].append((logits, mass, p.detach(), a.detach()))
        return a.unsqueeze(-1)


def auxiliary(logits, tail, keep, method):
    assert keep.all(), 'E93 mix uses all real targets'
    target = tail.roll(1, dims=0) if method == 'shuffle' else tail
    with torch.autocast(logits.device.type, enabled=False):
        return F.binary_cross_entropy_with_logits(logits, target.float())


@torch.no_grad()
def fields(sample, tail, keep, mix, raw):
    _, mass, p, a = sample
    low = mass < .5
    masks = (keep & low, keep & ~low, keep & low & tail, keep & low & ~tail)
    a = a.double()
    values = (a, a.square(), p.double())
    counts, moments = [], []
    for i, mask in enumerate(masks):
        count = mask.sum()
        counts.append(count)
        denominator = count.clamp_min(1)
        selected = values if i < 2 else (a,)
        moments.extend((value * mask).sum() / denominator for value in selected)
    finite = (torch.isfinite(mass) & torch.isfinite(a) & torch.isfinite(p)).all()
    raw_value = raw.double() if raw is not None else a.new_zeros(())
    valid, bce, *stats = torch.stack((finite, raw_value, *counts, *moments)).cpu().tolist()
    assert valid
    low_n, high_n, tail_n, common_n = map(int, stats[:4])
    counts = (low_n, high_n, tail_n, common_n)
    moment_counts = (low_n, low_n, low_n, high_n, high_n, high_n, tail_n, common_n)
    coefficient = BCE_COEFFICIENT if raw is not None else 0.
    return dict(qf_train=int(mix), qf_bce_enabled=int(raw is not None),
                qf_bce_raw=bce, qf_bce_coefficient=coefficient, qf_bce_weighted=bce * coefficient,
                **dict(zip(COUNT_FIELDS[2:], counts, strict=True)),
                **{key: value if n else None for key, value, n in
                   zip(MOMENT_FIELDS, stats[4:], moment_counts, strict=True)})
