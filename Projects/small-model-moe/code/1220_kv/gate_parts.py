"""Separate the V0 gate contribution from the other fused value sources."""

import torch

from cond_value import pair_gram, regression
import value_quant as vq
from v6score import disable_tf32


SOURCE_COUNTS = {4: 4, 6: 5}
MODES = ('shallow', 'others', 'mean_gate', 'uniform')


@torch.inference_mode()
def fit(net, rows, stats, batch=16, device='cuda'):
    """Fit both components on the same native FP32 calibration trajectory."""
    if net.training:
        raise ValueError('Gate decomposition requires eval mode')
    device = torch.device(device)
    disable_tf32(device)
    shape = (net.hkv, 2 * net.dh, 2 * net.dh)
    grams = {write: {name: torch.zeros(shape, dtype=torch.float64, device=device)
                     for name in ('shallow', 'others', 'full')}
             for write in SOURCE_COUNTS}
    means = {write: torch.zeros(net.hkv, dtype=torch.float64, device=device) for write in SOURCE_COUNTS}
    m2 = {write: torch.zeros_like(mean) for write, mean in means.items()}
    counts = dict.fromkeys(SOURCE_COUNTS, 0)

    def collect(loop, v0, raw_slots, gates, fused):
        if loop not in grams:
            return fused
        if gates is None:
            raise ValueError(f'L{loop} has no V6 fusion gates')
        g0 = gates[..., 0]
        shallow = g0.unsqueeze(-1) * v0
        for name, value in (('shallow', shallow), ('others', fused - shallow), ('full', fused)):
            grams[loop][name].add_(pair_gram(v0, value))

        variance, mean = torch.var_mean(g0.double(), dim=(0, 2), correction=0)
        n = g0.shape[0] * g0.shape[2]
        previous_count = counts[loop]
        total = previous_count + n
        difference = mean - means[loop]
        m2[loop].add_(variance * n + difference.square() * (previous_count * n / total))
        means[loop].add_(difference * (n / total))
        counts[loop] = total
        return fused

    previous_attention, previous_fusion = net.attention_transform, net.fusion_transform
    try:
        net.attention_transform = None
        net.fusion_transform = collect
        with torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(rows), batch):
                ids = torch.as_tensor(rows[start:start + batch], dtype=torch.long, device=device)
                net(ids)
    finally:
        net.attention_transform, net.fusion_transform = previous_attention, previous_fusion

    result = {}
    for write, source_count in SOURCE_COUNTS.items():
        if counts[write] == 0:
            raise ValueError(f'No V6 fusion gates captured at L{write}')
        reference = stats[write]['source'].to(device='cpu', dtype=torch.float64)
        full = grams[write]['full'].cpu()
        torch.testing.assert_close(full, reference, rtol=2e-5, atol=1e-6,
                                   msg=f'L{write} source Gram differs from calibration stats')
        shallow = regression(grams[write]['shallow'].cpu(), True)[0].float()
        others = regression(grams[write]['others'].cpu(), True)[0].float()
        full_b = regression(reference, True)[0].float()
        mean = means[write].cpu().float().reshape(net.hkv, 1, 1)
        std = (m2[write].cpu() / counts[write]).sqrt().float().reshape(net.hkv, 1, 1)
        result[write] = {'shallow': shallow, 'others': others, 'mean_gate': mean,
                         'uniform': torch.full_like(mean, 1 / source_count), 'std_gate': std,
                         'check': (shallow + others - full_b).abs().max(),
                         'source_gram_max_abs': (full - reference).abs().max()}
    return result


def plan(stats, fit_result, mode, bits=3, rotate=True):
    """Return a standard CPU quantization plan with the selected predictor."""
    if mode not in MODES:
        raise ValueError(f'Unknown gate decomposition mode {mode!r}')
    base = vq.make_plan({write: stats[write] for write in SOURCE_COUNTS}, 'direct', bits, rotate=rotate)
    return {write: {**item, 'B': fit_result[write][mode].to(device='cpu', dtype=torch.float32)}
            for write, item in base.items()}
