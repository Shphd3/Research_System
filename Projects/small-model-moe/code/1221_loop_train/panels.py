"""Fixed-panel next-token losses with within-document EOT buckets."""

import numpy as np
import torch
from torch.nn import functional as F


EOT = 50256
NAMES = ('all', 'common', 'rare_first', 'rare_repeat')


def masks(rows, buckets):
    """Return one [rows, length - 1] mask per reported group."""
    eot = rows == EOT
    # The terminating EOT belongs to the document it closes. The next token
    # starts a fresh history. Stable sorting retains time order within a key.
    document = np.cumsum(eot, axis=1) - eot
    keys = document * len(buckets) + rows
    order = np.argsort(keys, axis=1, kind='stable')
    sorted_keys = np.take_along_axis(keys, order, axis=1)
    first_sorted = np.ones_like(eot)
    first_sorted[:, 1:] = sorted_keys[:, 1:] != sorted_keys[:, :-1]
    first = np.empty_like(eot)
    np.put_along_axis(first, order, first_sorted, axis=1)
    target_bucket = buckets[rows[:, 1:]]
    rare = target_bucket >= 3
    return dict(all=np.ones_like(rare), common=target_bucket == 0,
                rare_first=rare & first[:, 1:], rare_repeat=rare & ~first[:, 1:])


@torch.no_grad()
def evaluate(model, rows, groups, batch, device):
    """Return float64 rowwise NLL sums and integer counts in NAMES order."""
    training = model.training
    numpy_rng = np.random.get_state()
    ffn = model.ffn
    bias, ema = ffn.expert_bias.clone(), ffn.usage_ema.clone()
    counts = np.stack([groups[name].sum(axis=1, dtype=np.int64) for name in NAMES], axis=1)
    sums = np.empty(counts.shape, dtype=np.float64)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    model.eval()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        with torch.random.fork_rng(devices=[device]):
            for start in range(0, len(rows), batch):
                stop = min(start + batch, len(rows))
                ids = torch.from_numpy(rows[start:stop].astype(np.int64)).to(device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, _ = model(ids, targets=None, eval_window=None)
                targets = ids[:, 1:]
                ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                     targets.reshape(-1), reduction='none').view_as(targets)
                del logits
                selected = torch.as_tensor(np.stack([groups[name][start:stop] for name in NAMES], axis=1),
                                           device=device)
                sums[start:stop] = ce.double().unsqueeze(1).masked_fill(~selected, 0.).sum(-1).cpu().numpy()
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        np.random.set_state(numpy_rng)
        model.train(training)
    if not torch.equal(bias, ffn.expert_bias) or not torch.equal(ema, ffn.usage_ema):
        raise RuntimeError('Evaluation changed the expert bias or usage EMA')
    if not np.isfinite(sums).all():
        raise FloatingPointError('Non-finite evaluation NLL')
    totals = sums.sum(axis=0, dtype=np.float64)
    denominators = counts.sum(axis=0, dtype=np.int64)
    summary = {name: dict(nll_sum=float(total), count=int(count), mean=float(total / count) if count else None)
               for name, total, count in zip(NAMES, totals, denominators, strict=True)}
    return sums, counts, summary
