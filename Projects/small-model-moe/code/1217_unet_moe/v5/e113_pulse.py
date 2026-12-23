"""One natural A-only pulse and independent A/B cue-transfer readouts."""
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import e110_pulse as native


ARMS = native.ARMS
VARIANTS = ('A', 'B', 'B_target_swap', 'B_unrelated_swap', 'B_matched_swap')
EVAL_MICRO = 32


def pulse_batch(panel):
    """Flatten A in group-major, context-minor order; masks have X/Y columns."""
    a = panel['prefixes'][:, 0]
    y = panel['y']
    assignment = panel['arm_context']
    n = len(y)
    assert a.shape[:2] == assignment.shape == (n, 2)
    assert np.unique(y).size == n
    np.testing.assert_array_equal(np.sort(assignment, axis=1), np.broadcast_to([0, 1], (n, 2)))
    mask = np.arange(2)[None, :, None] == assignment[:, None, :]
    return dict(x=a.reshape(2 * n, a.shape[-1]).astype(np.int64),
                y=np.repeat(y, 2).astype(np.int64), arm_mask=mask.reshape(2 * n, 2))


def compute_pulse(model, batch, arm, device, *, micro=32, lb=.01):
    """Accumulate FP32 pulse gradients for native.apply_pulse.

    Count and active_count follow the E110 logical clock. Supervised_rows and
    target_weight give the physical support and weight per supervised row.
    ce_xy reports both factual-arm losses at the unchanged parameters.
    """
    assert arm in ARMS
    device = torch.device(device)
    inputs = torch.as_tensor(batch['x'], device=device)
    labels = torch.as_tensor(batch['y'], device=device)
    mask = torch.as_tensor(batch['arm_mask'], device=device)
    forward_rows = len(inputs)
    n = forward_rows // 2
    supervised, target_weight = {
        'X': (n, 1 / n), 'Y': (n, 1 / n),
        'neutral': (forward_rows, 1 / forward_rows), 'skip': (0, 0.),
    }[arm]
    model.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    tick = perf_counter()
    records, finite = [], []
    parts = zip(inputs.split(micro), labels.split(micro), mask.split(micro), strict=True)
    with native.full_precision(), torch.autocast(device.type, enabled=False), torch.enable_grad():
        for x, y, selected in parts:
            output = model(x, last=True)
            logits = output['logits'].float()
            losses = F.cross_entropy(logits, y, reduction='none')
            ce_xy = (losses[:, None] * selected).sum(0) / n
            if arm == 'X':
                ce = ce_xy[0]
            elif arm == 'Y':
                ce = ce_xy[1]
            else:
                ce = losses.sum() * target_weight
            weight = len(x) / forward_rows
            aux, loads = output['aux'] * weight, output['loads'] * weight
            objective = ce + lb * aux
            objective.backward()
            records.append(torch.cat((torch.stack((ce.detach(), aux.detach(), objective.detach())),
                                      ce_xy.detach(), loads.detach().flatten())))
            finite.append(logits.detach().isfinite().all())
    totals = torch.stack(records).sum(0)
    assert torch.stack((*finite, totals.isfinite().all())).all().item()
    gradients = []
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        gradients.append(param.grad)
    native._check_gradients(gradients)
    values = totals.cpu().tolist()
    return dict(arm=arm, ce=values[0], aux=values[1], objective=values[2], ce_xy=values[3:5],
                loads=totals[5:].reshape_as(loads), count=n, active_count=0 if arm == 'skip' else n,
                forward_rows=forward_rows, forward_inputs=inputs.numel(), supervised_rows=supervised,
                target_weight=target_weight, target_weight_sum=supervised * target_weight,
                backward_wall_seconds=perf_counter() - tick)


def _evaluation_inputs(panel):
    a, b = panel['prefixes'].transpose(1, 0, 2, 3)
    unrelated = panel['b_unrelated_valid']
    matched = panel['b_matched_valid']
    variants = np.stack((a, b, panel['b_target_swap'], panel['b_unrelated_swap'], panel['b_matched_swap']))
    np.testing.assert_array_equal(variants[3, ~unrelated], b[~unrelated])
    np.testing.assert_array_equal(variants[4, ~matched], b[~matched])
    valid = np.ones(variants.shape[:-1], dtype=bool)
    valid[3] = unrelated[:, None]
    valid[4] = matched[:, None]
    a_rows, b_rows = panel['source_row'].transpose(1, 0, 2)
    return variants, valid, np.stack((a_rows, b_rows, b_rows, b_rows, b_rows))


@torch.no_grad()
def measure(model, panel, groups):
    """FP32 last-position readouts on five variants, with [variant, group, context] axes.

    The class is the target's fixed vocabulary frequency bucket. Its NLL is
    the loss of predicting that bucket. Within NLL conditions on the bucket.
    """
    prompts, valid, source = _evaluation_inputs(panel)
    shape = prompts.shape[:-1]
    device = next(model.parameters()).device
    x = torch.as_tensor(prompts.reshape(-1, prompts.shape[-1]), dtype=torch.long, device=device)
    targets = np.broadcast_to(panel['y'][None, :, None], shape).flatten()
    y = torch.as_tensor(targets, dtype=torch.long, device=device)
    buckets = torch.as_tensor(groups, device=device)
    fields = ('nll', 'target_logit', 'log_z', 'hit', 'class_nll', 'within_nll')
    chunks = {name: [] for name in fields}
    finite = []
    training = model.training
    model.eval()
    try:
        with native.full_precision(), torch.autocast(device.type, enabled=False):
            for inputs, gold in zip(x.split(EVAL_MICRO), y.split(EVAL_MICRO), strict=True):
                logits = model(inputs, last=True)['logits'].float()
                target = logits.gather(1, gold[:, None]).squeeze(1)
                in_bucket = buckets[None, :] == buckets[gold, None]
                relative = logits - target[:, None]
                within = relative.masked_fill(~in_bucket, -torch.inf).logsumexp(1)
                outside = relative.masked_fill(in_bucket, -torch.inf).logsumexp(1)
                values = (F.cross_entropy(logits, gold, reduction='none'), target, logits.logsumexp(1),
                          logits.argmax(1) == gold, F.softplus(outside - within), within)
                for name, value in zip(fields, values, strict=True):
                    chunks[name].append(value)
                finite.append(logits.isfinite().all())
    finally:
        model.train(training)
    result = {key: torch.cat(parts).reshape(shape).cpu().numpy() for key, parts in chunks.items()}
    assert torch.stack(finite).all().item() and all(np.isfinite(value).all() for value in result.values())
    return dict(result, variant_names=np.asarray(VARIANTS), y=panel['y'], y_group=np.asarray(groups)[panel['y']],
                arm_context=panel['arm_context'], source_row=source, valid=valid)


def contrasts(x, y, skip, *, metric='nll'):
    """Return H=skip−matched, W=skip−other, D=H−W for a loss metric.

    Match arms to the original A/B context, including on the swapped prompts.
    The returned validity mask specifies the eligible sites for aggregation.
    """
    assert metric in ('nll', 'class_nll', 'within_nll')
    for side in (x, y):
        for key in ('variant_names', 'y', 'y_group', 'arm_context', 'source_row', 'valid'):
            np.testing.assert_array_equal(side[key], skip[key])
        assert side[metric].shape == skip[metric].shape == skip['valid'].shape
    x_matches = np.arange(2)[None, :] == skip['arm_context'][:, :1]
    xp, yp, baseline = (entry[metric].astype(np.float64) for entry in (x, y, skip))
    h = baseline - np.where(x_matches, xp, yp)
    w = baseline - np.where(x_matches, yp, xp)
    return dict(H=h, W=w, D=h - w, valid=skip['valid'], variant_names=skip['variant_names'])
