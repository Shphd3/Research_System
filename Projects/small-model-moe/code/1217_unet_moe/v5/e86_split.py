"""Prefix-only expert selection with a mix-only local write coefficient."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from e1_model import primary_expert


METHODS = ('teacher', 'prefix', 'shuffle', 'plain')
LAYER = 4
PRIOR, WIDTH, BCE_COEFFICIENT = .2, .4, .01
INITIAL_BIAS = math.log(PRIOR / (1. - PRIOR))
LOSS_FIELDS = ('es_bce_raw', 'es_bce_coefficient', 'es_bce_weighted')
STATS = ('es_bce_base', 'es_p_mean', 'es_p_var', 'es_top1_change', 'es_top2_change')
FIELDS = ('es_enabled', *LOSS_FIELDS, *STATS)


def parameter_count(dim, experts):
    return (experts + 1) * dim + 1


def settings(cfg, dim, experts):
    count = parameter_count(dim, experts)
    return dict(method=cfg['ffn_split'], layer=LAYER, trainable_parameters=count, active_parameters=count,
                initial_predictor_bias=INITIAL_BIAS, bce_coefficient=BCE_COEFFICIENT,
                predictor_steps=cfg['mix'], correction_steps=cfg['mix'] + cfg['review'],
                definition='FP32 scores = native + 0.5*a*tanh(D(stopgrad(x))). x is the norm2 input. '
                           'a=(stopgrad(p)-0.2)/0.4, p=sigmoid(predictor(stopgrad(x))). Plain uses a=1. '
                           'Select Top-2, mix and balance using corrected scores. Both projection weights start at zero.',
                gradients='Mix teacher substitutes (t-0.2)/0.4 in the D adjoint only. Shuffle rolls t by '
                          'one document first. Prefix and plain use their forward coefficient. '
                          'All four train the predictor with 0.01 times mean BCE against unrolled tail labels '
                          'over all mix positions. Predictor gradients are clipped independently at norm one. '
                          'Review uses the predicted coefficient or plain one and skips predictor AdamW.',
                accounting='Count both projections in the parameter budget. Run the correction projection in every '
                           'phase. Run the predictor in every phase except plain outside mix. Execute two experts '
                           'per position. Diagnostics are mix-only, with population variance, constant 0.2 BCE '
                           'and same-position native Top-1 and unordered Top-2 switch rates.')


class WriteCredit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, term, forward_scale, backward_scale):
        ctx.save_for_backward(backward_scale)
        return term * forward_scale

    @staticmethod
    def backward(ctx, grad):
        (backward_scale,) = ctx.saved_tensors
        return grad * backward_scale, None, None


class ConditionalSplit(nn.Module):
    def __init__(self, reference, dim, experts, method, mix_steps):
        super().__init__()
        self.method = method
        self.mix_steps = mix_steps
        self._capture = None
        with torch.random.fork_rng(devices=[]):
            self.correction = nn.Linear(dim, experts, bias=False, device='cpu', dtype=torch.float32)
            self.predictor = nn.Linear(dim, 1, device='cpu', dtype=torch.float32)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.predictor.weight)
        nn.init.constant_(self.predictor.bias, INITIAL_BIAS)
        self.to(device=reference.device)

    @contextmanager
    def capture(self, target):
        records = []
        self._capture = target, records
        try:
            yield records
        finally:
            self._capture = None
            records.clear()

    def forward(self, x, native):
        with torch.autocast(x.device.type, enabled=False):
            features = x.detach().float()
            term = .5 * self.correction(features).tanh()
            capture = self._capture
            if capture is not None or self.method != 'plain':
                with torch.set_grad_enabled(capture is not None and torch.is_grad_enabled()):
                    logits = self.predictor(features).squeeze(-1)
                p = logits.detach().sigmoid()
            if self.method == 'plain':
                scale = 1.
            else:
                scale = ((p - PRIOR) / WIDTH).unsqueeze(-1)
            if capture is not None:
                target, records = capture
                records.append((logits, p))
                if self.method in ('teacher', 'shuffle'):
                    write_target = target.roll(1, dims=0) if self.method == 'shuffle' else target
                    credit = ((write_target - PRIOR) / WIDTH).unsqueeze(-1)
                    return native + WriteCredit.apply(term, scale, credit)
            return native + term * scale

    @torch.no_grad()
    def record_routes(self, native, routes):
        if self._capture is not None:
            native_top, native_primary = primary_expert(native)
            top1 = (native_primary != routes[..., :1]).float().mean()
            top2 = (native_top.sort(-1).values != routes.sort(-1).values).any(-1).float().mean()
            self._capture[1].append((top1, top2))


def auxiliary(prediction, switches, target):
    logits, p = prediction
    with torch.autocast(logits.device.type, enabled=False):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        constant = -math.log1p(-PRIOR) + target.mean() * math.log((1. - PRIOR) / PRIOR)
        return bce, (constant, p.mean(), p.var(unbiased=False), *switches)


def fields(raw, stats):
    return dict(es_enabled=1, es_bce_raw=raw, es_bce_coefficient=BCE_COEFFICIENT,
                es_bce_weighted=BCE_COEFFICIENT * raw, **dict(zip(STATS, stats, strict=True)))
