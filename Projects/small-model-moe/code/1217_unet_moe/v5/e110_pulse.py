"""One synchronized answer update and offline gradient measurements."""
from math import sqrt
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from e106_swap import full_precision


ARMS = ('X', 'Y', 'skip', 'neutral')


def pulse_batch(arrays, round_index=0):
    """Return x, labels and source_rows in pair-major, subject-minor order.

    Labels have columns X and Y. Both come from the held-in training rows.
    Each paired swap preserves the answer-token multiset across worlds.
    """
    rounds = arrays['injection_source_row']
    assert 0 <= round_index < len(rounds)
    source = rounds[round_index]
    source_table = arrays['train_source_row']
    local = source - source_table[0]
    rows = arrays['train_rows']
    assert np.unique(source).size == source.size
    assert ((0 <= local) & (local < int(arrays['mix_rows'])) & (local < len(source_table))
            & (local < rows.shape[1])).all()
    np.testing.assert_array_equal(source_table[local], source)
    position = int(arrays['answer_position'])
    assert 0 < position == rows.shape[-1] - 2
    answer_x, answer_y = arrays['answer_x'], arrays['answer_y']
    np.testing.assert_array_equal(answer_y, answer_x[:, ::-1])
    assert (answer_x != answer_y).all()
    np.testing.assert_array_equal(rows[0, local, position], answer_x)
    np.testing.assert_array_equal(rows[1, local, position], answer_y)
    x = rows[0, local, :position]
    np.testing.assert_array_equal(x, rows[1, local, :position])
    labels = np.stack((answer_x, answer_y), axis=-1)
    return dict(x=x.reshape(-1, position).astype(np.int64),
                labels=labels.reshape(-1, 2).astype(np.int64), source_rows=source.ravel().copy())


def _parts(batch, device, micro):
    x = torch.as_tensor(batch['x'], device=device)
    labels = torch.as_tensor(batch['labels'], device=device)
    return zip(x.split(micro), labels.split(micro), strict=True)


def _candidate_ce(logits, labels):
    return torch.stack([F.cross_entropy(logits, target, reduction='sum') for target in labels.unbind(1)])


def _arm_ce(ce, arm):
    if arm == 'X':
        return ce[0]
    if arm == 'Y':
        return ce[1]
    return ce.mean() * (0. if arm == 'skip' else 1.)


def get_detached_grad(model):
    """Copy every parameter gradient by name, with no aliases to live .grad."""
    gradients = {}
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        gradients[name] = param.grad.detach().clone()
    return gradients


def _check_gradients(gradients):
    assert torch.stack([grad.isfinite().all() for grad in gradients]).all().item()


def compute_pulse(model, batch, arm, device, *, micro=32, lb=.01):
    """Clear old grads and accumulate FP32 gradients at unchanged weights.

    Leaves native grads ready to clip. CE is divided by the number of answers.
    Aux and loads are weighted means of the native microbatch outputs.
    Reported wall time includes synchronized forward/backward and their audit.
    """
    assert arm in ARMS
    device = torch.device(device)
    examples = len(batch['x'])
    model.zero_grad(set_to_none=True)
    parts = _parts(batch, device, micro)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    tick = perf_counter()
    rows, finite = [], []
    with full_precision(), torch.autocast(device.type, enabled=False), torch.enable_grad():
        for x, labels in parts:
            output = model(x, last=True)
            candidate_ce = _candidate_ce(output['logits'], labels) / examples
            ce = _arm_ce(candidate_ce, arm)
            weight = len(x) / examples
            aux, loads = output['aux'] * weight, output['loads'] * weight
            objective = ce + lb * aux
            objective.backward()
            rows.append(torch.cat((torch.stack((ce.detach(), aux.detach(), objective.detach())),
                                   candidate_ce.detach(), loads.detach().flatten())))
            finite.append(output['logits'].detach().isfinite().all())
    totals = torch.stack(rows).sum(0)
    assert torch.stack((*finite, totals.isfinite().all())).all().item()
    gradients = []
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        gradients.append(param.grad)
    _check_gradients(gradients)
    values = totals.cpu().tolist()
    return dict(arm=arm, ce=values[0], aux=values[1], objective=values[2], ce_xy=values[3:5],
                loads=totals[5:].reshape_as(loads), count=examples,
                active_count=0 if arm == 'skip' else examples, backward_wall_seconds=perf_counter() - tick)


def apply_pulse(model, opt, pulse, *, lr=.0002):
    """Consume the accumulated gradients with one native AdamW step."""
    for group in opt.param_groups:
        group['lr'].fill_(lr * group['scale'])
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True, error_if_nonfinite=True)
    opt.step()
    model.update_balance(pulse['loads'])
    value = float(norm)
    return dict(pulse, lr=lr, grad_norm=value, clip_factor=min(1., 1. / (value + 1e-6)))


def compute_pulse_ce_grad(model, batch, arm, device, *, micro=32):
    """Return detached CE-only gradients without touching .grad or AdamW."""
    assert arm in ARMS
    device = torch.device(device)
    params = dict(model.named_parameters())
    parts = _parts(batch, device, micro)
    count = len(batch['x'])
    with full_precision(), torch.autocast(device.type, enabled=False), torch.enable_grad():
        x, labels = next(parts)
        ce = _arm_ce(_candidate_ce(model(x, last=True)['logits'], labels), arm) / count
        gradients = torch.autograd.grad(ce, tuple(params.values()))
        for x, labels in parts:
            ce = _arm_ce(_candidate_ce(model(x, last=True)['logits'], labels), arm) / count
            addition = torch.autograd.grad(ce, tuple(params.values()))
            for total, value in zip(gradients, addition, strict=True):
                total.add_(value)
    _check_gradients(gradients)
    return dict(zip(params, gradients, strict=True))


def compute_common_grad(model, x, y):
    """Read FP32 natural CE gradients over a fixed target-position denominator.

    x and y are tensors on the model device. Targets of -100 contribute zero
    but still occupy their positions in the denominator. Live .grad is untouched.
    """
    params = dict(model.named_parameters())
    with full_precision(), torch.autocast(x.device.type, enabled=False), torch.enable_grad():
        logits = model(x)['logits']
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction='sum') / y.numel()
        gradients = torch.autograd.grad(ce, tuple(params.values()))
    _check_gradients(gradients)
    return dict(zip(params, gradients, strict=True))


@torch.no_grad()
def group_alignment(left, right, groups):
    """Return FP64 dot/norm statistics, using right as the projection reference.

    signed_projection is dot / ||right||. projection_coefficient is
    dot / ||right||². Undefined ratios are None, including for empty groups.
    Pass a name-to-parameter-names mapping such as DeltaPair.groups.
    """
    assert left.keys() == right.keys()
    rows = []
    for name, value in left.items():
        other = right[name]
        assert value.shape == other.shape, name
        a, b = value.double(), other.double()
        rows.append(torch.stack((a.square().sum(), b.square().sum(), (a * b).sum())))
    table = torch.stack(rows).cpu().numpy()
    assert np.isfinite(table).all()
    stats = dict(zip(left, table.tolist(), strict=True))
    result = {}
    for group, members in groups.items():
        a2, b2, dot = (sum(stats[name][i] for name in members) for i in range(3))
        a, b = sqrt(a2), sqrt(b2)
        result[group] = dict(left_norm=a, right_norm=b, dot=dot,
                             cosine=dot / (a * b) if a and b else None,
                             signed_projection=dot / b if b else None,
                             projection_coefficient=dot / b2 if b2 else None)
    return result
