"""Split next-token NLL into frequency-bucket mass and within-bucket selection."""

import torch


@torch.no_grad()
def split_nll(logits, target, bucket):
    """Return FP32 NLL and FP64 bucket and within-bucket NLL, all shaped [B, T]."""
    if logits.ndim != 3 or logits.dtype != torch.float32 or logits.shape[-1] == 0:
        raise ValueError('logits must be FP32 [B, T, V] with a nonempty vocabulary')
    if target.shape != logits.shape[:2] or target.dtype != torch.long:
        raise ValueError('target must be int64 [B, T] matching logits')
    vocab = logits.shape[-1]
    if bucket.shape != (vocab,) or bucket.is_floating_point() or bucket.is_complex() or bucket.dtype == torch.bool:
        raise ValueError('bucket must be an integer table with one entry per vocabulary ID')
    if target.device != logits.device or bucket.device != logits.device:
        raise ValueError('logits, target, and bucket must share a device')
    if ((target < 0) | (target >= vocab)).any():
        raise ValueError('target contains an ID outside the vocabulary')
    bucket = bucket.long()
    if ((bucket < 0) | (bucket > 4)).any():
        raise ValueError('bucket IDs must be in 0..4')

    logp = logits.log_softmax(dim=-1, dtype=torch.float32)
    nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    del logp

    group_nll = torch.empty(target.numel(), dtype=torch.float64, device=logits.device)
    within_nll = torch.empty_like(group_nll)
    target_ids = target.reshape(-1)
    columns = [(bucket == group).nonzero(as_tuple=True)[0] for group in range(5)]
    time = target.shape[1]
    for start in range(0, target.numel(), 512):
        stop = min(start + 512, target.numel())
        positions = torch.arange(start, stop, device=logits.device)
        chunk = logits[positions // time, positions % time]
        if not torch.isfinite(chunk).all():
            raise ValueError('logits must be finite')
        labels = target_ids[start:stop]
        true_bucket = bucket[labels]
        true_logits = chunk.gather(1, labels[:, None]).squeeze(1).double()

        full = chunk.double()
        full_max = full.amax(dim=-1)
        full_lse = full.sub_(full_max[:, None]).logsumexp(dim=-1)
        del full

        for group, ids in enumerate(columns):
            selected = (true_bucket == group).nonzero(as_tuple=True)[0]
            if selected.numel() == 0:
                continue
            same = chunk[selected[:, None], ids[None, :]].double()
            same_max = same.amax(dim=-1)
            same_lse = same.sub_(same_max[:, None]).logsumexp(dim=-1)
            output = start + selected
            group_nll[output] = (full_max[selected] - same_max) + (full_lse[selected] - same_lse)
            within_nll[output] = same_lse - (true_logits[selected] - same_max)

    return nll, group_nll.view_as(target), within_nll.view_as(target)
