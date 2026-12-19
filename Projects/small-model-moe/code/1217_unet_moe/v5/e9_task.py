"""Supervise query residual gates with causal next-token task labels."""
from contextlib import ExitStack, contextmanager

import torch
from torch.nn import functional as F

from e1_model import ResidualKey


TASK_CLASSES = ('common', 'tail_first', 'tail_linked', 'tail_separate')
TASK_LOSS_FIELDS = ('task_raw', 'task_coefficient', 'task_weighted')
TASK_COUNT_FIELDS = tuple(f'task_count_{i}' for i in range(len(TASK_CLASSES)))
TASK_HIT_FIELDS = tuple(f'task_hit_{i}' for i in range(len(TASK_CLASSES)))
TASK_NULL_HIT_FIELDS = tuple(f'task_null_hit_{i}' for i in range(len(TASK_CLASSES)))
TASK_FIELDS = (*TASK_LOSS_FIELDS, *TASK_COUNT_FIELDS, *TASK_HIT_FIELDS, *TASK_NULL_HIT_FIELDS, 'task_depth')


def task_labels(x, y, common):
    """Match the held bucket definitions using only each training row's prefix."""
    positions = torch.arange(x.shape[1], device=x.device)
    through = positions[None, :] <= positions[:, None]
    same_target = y.unsqueeze(-1) == x.unsqueeze(1)
    seen = (same_target & through).any(-1)
    # Candidate transitions end in the visible prefix, including at x_t.
    same_start = x.unsqueeze(-1) == x[:, None, :-1]
    linked = (same_start & same_target[..., 1:] & through[:, 1:]).any(-1)
    labels = 1 + seen.long() * (2 - linked.long())
    return labels.masked_fill(common[y], 0)


@contextmanager
def capture(model):
    """Collect detached gate inputs from one factual forward."""
    assert model.residual_rank is not None and model.gain_side == 'query'
    assert model.mode in ('split', 'continuous')
    records = []

    def record(adapter, args):
        normalized, = args
        records.append((normalized.detach(), adapter.gate))

    with ExitStack() as hooks:
        for adapter in model.adapters:
            assert isinstance(adapter, ResidualKey)
            hooks.callback(adapter.register_forward_pre_hook(record).remove)
        yield records


def zero_fields(coefficient):
    return dict.fromkeys(TASK_FIELDS, 0) | dict(task_raw=0., task_coefficient=float(coefficient), task_weighted=0.)


def teach(records, labels, method, coefficient):
    """Add the balanced classifier gradient to every captured gate."""
    assert method in ('aligned', 'shuffle')
    if labels.numel() == 0:
        return zero_fields(coefficient)
    assert records
    classes = len(TASK_CLASSES)
    flat = labels.flatten()
    shuffled = labels.roll(1, dims=0).flatten()
    membership = flat[:, None] == torch.arange(classes, device=labels.device)
    shuffled_membership = membership.reshape(*labels.shape, classes).roll(1, dims=0).flatten(0, 1)
    counts = membership.sum(0)
    present = counts.count_nonzero()
    target = flat if method == 'aligned' else shuffled
    # Rolling documents preserves the counts, so every supervised target has a positive denominator.
    denominator = counts[target]
    hits = torch.zeros_like(counts)
    null_hits = torch.zeros_like(counts)
    losses = []
    with torch.enable_grad(), torch.autocast(labels.device.type, enabled=False):
        for normalized, gate in records:
            logits = F.linear(normalized.detach().float(), gate.weight.float(), gate.bias.float()).flatten(0, 1)
            nll = F.cross_entropy(logits, target, reduction='none')
            losses.append((nll / denominator).sum() / present)
            chosen = logits.detach().argmax(-1)
            hits += (membership & (chosen == flat)[:, None]).sum(0)
            null_hits += (shuffled_membership & (chosen == shuffled)[:, None]).sum(0)
        raw = torch.stack(losses).mean()
        weighted = raw * coefficient
        if coefficient:
            weighted.backward()
    keys = (*TASK_COUNT_FIELDS, *TASK_HIT_FIELDS, *TASK_NULL_HIT_FIELDS)
    statistics = dict(zip(keys, torch.cat((counts, hits, null_hits)).tolist(), strict=True))
    return dict(task_raw=float(raw.detach()), task_coefficient=float(coefficient),
                task_weighted=float(weighted.detach()), **statistics, task_depth=len(records))
