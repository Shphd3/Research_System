"""Paired cross-document interventions on a trained E1 split model."""
from contextlib import contextmanager
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class Intervention(nn.Module):
    """Wrap one split selector for a factual forward without probes."""

    def __init__(self, selector, expert, action, write, forced=None, *, features=False):
        super().__init__()
        self.selector = selector
        self.expert = expert
        self.action = action
        self.write = write
        self.forced = forced
        self.features = features

    def select(self, normalized):
        with torch.no_grad():
            log_gate = self.selector.log_gate(normalized)
            self.hard = log_gate.argmax(-1)
            probs = log_gate.exp()
            choice = self.hard if self.forced is None else self.forced
            delta = self.selector.bank()[choice]
            if self.features:
                selected = self.hard.eq(self.expert)
                self.evidence = dict(a_selected=selected.sum(), a_share=selected.float().mean())
                if selected.any():
                    relative = torch.linspace(0., 1., normalized.shape[1], device=normalized.device)
                    hidden = normalized[selected]
                    raw_logits = self.selector.gate(normalized)[selected]
                    self.evidence.update(a_hidden=hidden.mean(0), a_probs=probs[selected].mean(0),
                                         a_relative_position=relative.expand_as(selected)[selected].mean(),
                                         a_logit_norm=raw_logits.norm(dim=-1).mean())
        if self.action == 'private':
            delta = torch.where(choice.eq(self.expert)[..., None], delta + self.write, delta)
        elif self.action == 'shared':
            delta = delta + self.write
        return delta, probs


@contextmanager
def installed(model, layer, expert, action, write, routes=None, *, features=False):
    original = model.adapters[layer]
    adapter = Intervention(original, expert, action, write, routes, features=features)
    model.adapters[layer] = adapter
    try:
        yield adapter
    finally:
        model.adapters[layer] = original


@contextmanager
def fp32(device):
    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(precision)


def token_nll(out, labels):
    return F.cross_entropy(out['logits'].flatten(0, 1), labels.reshape(-1), reduction='none').reshape_as(labels)


@torch.no_grad()
def score(model, words, layer, expert, action, write, routes=None):
    with installed(model, layer, expert, action, write, routes) as adapter:
        out = model(words[:, :-1])
    return token_nll(out, words[:, 1:]).cpu(), adapter.hard


def continue_base(model, optimizer, batches, layer, expert, action, write):
    """Keep the model in eval mode while updating every base parameter."""
    trace = []
    for words in batches:
        optimizer.zero_grad(set_to_none=True)
        if action == 'none':
            out = model(words[:, :-1])
        else:
            with installed(model, layer, expert, action, write):
                out = model(words[:, :-1])
        ce = token_nll(out, words[:, 1:]).mean()
        aux = out['aux']
        objective = ce + .01 * aux
        objective.backward()
        grad = nn.utils.clip_grad_norm_(model.base.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        model.base.update_balance(out['loads'])
        trace.append(torch.stack((ce.detach(), aux.detach(), objective.detach(), grad.detach())))
    optimizer.zero_grad(set_to_none=True)
    return torch.stack(trace).cpu() if trace else torch.empty((0, 4))


@torch.enable_grad()
def episode(model, base_optimizer, a, b, c, *, layer, expert, lr):
    """Run one paired episode and return a flat dict of CPU tensors.

    model is a native E1 split model and base_optimizer is its base AdamW.
    a and b are long [batch, time+1] tensors on the model device. c is an
    iterable of same-shaped batches, replayed in order. The caller chooses
    expert in 1..3 before inspecting targets. Layer indices are zero-based.

    The A features use the selected prefix states only. a_logit_norm is the
    mean L2 norm of raw gate logits. Relative position runs from zero to one
    within the input sequence, with zero for a single input position. An
    empty group returns its mask, count, share and A forward/backward counts.

    All B NLL arrays are [batch, time]. b_routes are the original hard lane
    IDs and delayed switch rates compare native IDs at the intervention layer
    to those IDs. Fixed scoring forces only that layer. C and the other
    layers always route natively. Each C trace has columns CE, balance,
    objective and pre-clip base gradient norm. Scope-specific counts include
    full E1 forwards for scoring and C updates, and full reverse passes for
    the two sensitivities and C updates. The no-write counts include the two
    late scores. Each write branch includes its immediate score.

    The same constant vector is used for both writes, so their per-site
    amplitudes match and their numbers of affected sites can differ. The
    first-order prediction is for the private write at the original B state.
    A zero gradient makes its cosine undefined (NaN). The optimizer state
    and hard choices are those of the supplied checkpoint. This measures a
    short continuation for the supplied documents and chosen lane.
    """
    assert model.mode == 'split' and type(expert) is int and expert in (1, 2, 3)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    work = deepcopy(model).eval().requires_grad_(False)
    device = next(work.parameters()).device
    with fp32(device):
        return _episode(model, base_optimizer, work, a, b, c, layer, expert, lr)


def _episode(model, base_optimizer, work, a, b, c, layer, expert, lr):
    u = torch.zeros(work.base.dim, device=a.device, dtype=torch.float32, requires_grad=True)
    with installed(work, layer, expert, 'private', u, features=True) as adapter:
        out = work(a[:, :-1])
    selected = adapter.hard.eq(expert)
    result = dict(**{key: value.cpu() for key, value in adapter.evidence.items()},
                  a_routes=adapter.hard.cpu(), a_forwards=torch.tensor(1), a_backwards=torch.tensor(0))
    if not selected.any():
        return result
    a_loss = token_nll(out, a[:, 1:])[selected].mean()
    a_grad, = torch.autograd.grad(a_loss, u)
    write = -lr * a_grad / (a_grad.square().mean().sqrt() + 1e-12)
    result.update(a_nll=a_loss.detach().cpu(), a_grad=a_grad.cpu(), write=write.cpu(),
                  write_l2=write.norm().cpu(), a_backwards=torch.tensor(1))
    del out, adapter, a_loss, selected

    with installed(work, layer, expert, 'private', u) as adapter:
        out = work(b[:, :-1])
    routes = adapter.hard
    reference = token_nll(out, b[:, 1:])
    b_grad, = torch.autograd.grad(reference.mean(), u)
    result.update(b_start=reference.detach().cpu(), b_routes=routes.cpu(), b_grad=b_grad.cpu(),
                  b_grad_cosine=(a_grad.dot(b_grad) / (a_grad.norm() * b_grad.norm())).cpu(),
                  b_predicted_improvement=(-b_grad.dot(write)).cpu(),
                  b_reference_forwards=torch.tensor(1), b_reference_backwards=torch.tensor(1))
    del out, adapter, reference, u, a_grad, b_grad

    batches = tuple(c)
    base_state = model.base.state_dict()
    optimizer_state = base_optimizer.state_dict()
    copies = {id(p): q for p, q in zip(model.base.parameters(), work.base.parameters(), strict=True)}
    optimizer = torch.optim.AdamW([dict(params=[copies[id(p)] for p in group['params']])
                                   for group in base_optimizer.param_groups])
    for action in ('none', 'shared', 'private'):
        work.base.load_state_dict(base_state)
        optimizer.state.clear()
        optimizer.load_state_dict(deepcopy(optimizer_state))
        forwards = len(batches) + 2
        if action != 'none':
            immediate, _ = score(work, b, layer, expert, action, write, routes)
            result['b_immediate_' + action] = immediate
            forwards += 1
        work.base.requires_grad_(True)
        result['c_' + action] = continue_base(work, optimizer, batches, layer, expert, action, write)
        work.base.requires_grad_(False)
        fixed, _ = score(work, b, layer, expert, action, write, routes)
        free, current = score(work, b, layer, expert, action, write)
        result['b_fixed_' + action] = fixed
        result['b_free_' + action] = free
        result['b_switch_' + action] = current.ne(routes).float().mean().cpu()
        if action == 'none':
            for late in ('shared', 'private'):
                result['b_late_' + late], _ = score(work, b, layer, expert, late, write, routes)
                forwards += 1
        result['forwards_' + action] = torch.tensor(forwards)
        result['backwards_' + action] = torch.tensor(len(batches))
    return result
