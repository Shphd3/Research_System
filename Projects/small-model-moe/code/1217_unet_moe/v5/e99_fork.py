"""Fork one native PerLayer Q/K pair and merge candidate logits causally."""
from copy import deepcopy

import torch
from torch import nn
from torch.func import functional_call


PARTS = ('qk', 'q', 'k')
RULES = ('abc', 'permute', 'mean', 'swap', 'left', 'right')


def attach(model, opt, layer, part='qk'):
    """At an update boundary, append right-side parameters and clone AdamW slots.

    For reload, attach the recorded layer and part on a fresh native model and
    optimizer before loading both state dicts. Attach before capturing a graph.
    """
    assert part in PARTS and 0 <= layer < model.depth
    assert not hasattr(model, 'fork_qk'), 'Only one layer can be forked'
    attention = model.layers[layer].attn
    params = nn.ParameterDict()
    placements = []
    for name in part:
        original = getattr(attention, f'{name}_proj').weight
        group, = (group for group in opt.param_groups if any(p is original for p in group['params']))
        copy = nn.Parameter(original.detach().clone(), requires_grad=original.requires_grad)
        params[name] = copy
        state = deepcopy(opt.state[original]) if original in opt.state else None
        placements.append((group, copy, state))
    model.add_module('fork_qk', params)
    model._fork_layer = layer
    for group, copy, state in placements:
        group['params'].append(copy)
        if state is not None:
            opt.state[copy] = state
    return params


def make_perm(tail, seed=9914):
    """Make a seeded random cycle of tail IDs with a private CPU generator."""
    ids = tail.cpu().nonzero(as_tuple=True)[0]
    assert ids.numel() != 1, 'A one-token tail has no derangement'
    generator = torch.Generator(device='cpu').manual_seed(seed)
    cycle = ids[torch.randperm(len(ids), generator=generator)]
    perm = torch.arange(tail.numel(), device='cpu')
    perm[cycle] = cycle.roll(1)
    return perm.to(tail.device)


def causal_masks(x, tail, *, last=False):
    """Return A and C masks with [batch, time, vocab] or [batch, vocab] shape."""
    x = x.long()
    batch, length = x.shape
    positions = torch.arange(length, device=x.device)
    query_positions = positions[-1:] if last else positions
    queries = x[:, -1:] if last else x
    first = x.new_full((batch, tail.numel()), length)
    first.scatter_reduce_(1, x, positions.expand_as(x), reduce='amin')
    a = tail & (first.unsqueeze(1) > query_positions[:, None])

    # Each predecessor pair ends at a visible input position. Accumulating
    # integer hits gives OR semantics even when successors repeat.
    visible = positions[1:] <= query_positions[:, None]
    hits = (queries.unsqueeze(-1) == x[:, None, :-1]) & visible
    successors = x[:, None, 1:].expand_as(hits)
    occurrences = torch.zeros(a.shape, dtype=torch.int32, device=x.device)
    occurrences.scatter_add_(-1, successors, hits.to(torch.int32))
    c = tail & occurrences.ne(0)
    return (a.squeeze(1), c.squeeze(1)) if last else (a, c)


def merge_logits(left, right, x, tail, rule, perm=None, *, last=False):
    """Merge two raw logit tensors in FP32 before the caller's single CE."""
    assert rule in RULES
    with torch.autocast(left.device.type, enabled=False):
        left, right = left.float(), right.float()
        if rule in ('left', 'right'):
            # Keep both branches in autograd, with zero logit credit to the unused side.
            choose_left = left.new_full((), rule == 'left', dtype=torch.bool)
            return torch.where(choose_left, left, right)
        mean = .5 * left + .5 * right
        if rule == 'mean':
            return mean
        a, c = causal_masks(x, tail, last=last)
        if rule == 'permute':
            a, c = a.index_select(-1, perm), c.index_select(-1, perm)
        elif rule == 'swap':
            a, c = c, a
        return torch.where(a, left, torch.where(c, right, mean))


def work_counts(model, x, layer, *, last=False):
    """Count actual layer and LM-head positions, including both executed branches."""
    inputs = x.numel()
    return dict(shared_layer_positions=layer * inputs,
                forked_layer_positions=2 * (model.depth - layer) * inputs,
                lm_head_positions=2 * (x.shape[0] if last else inputs))


def fork_forward(model, x, layer, tail, rule, perm=None, *, last=False, details=False):
    """Run the shared prefix once and execute two native-shape suffixes."""
    assert layer == model._fork_layer
    phase = (model._rope_cos[:x.shape[1]], model._rope_sin[:x.shape[1]])
    aux, loads = [], []
    left = model.tok_emb(x)
    for block in model.layers[:layer]:
        left, term, load, *_ = block(left, model.topk, None, rotary=phase)
        aux.append(term)
        loads.append(load)

    right = left
    replacement = {f'attn.{name}_proj.weight': p for name, p in model.fork_qk.items()}
    for i, block in enumerate(model.layers[layer:], layer):
        left, left_aux, left_load, *_ = block(left, model.topk, None, rotary=phase)
        if i == layer:
            right, right_aux, right_load, *_ = functional_call(
                block, replacement, (right, model.topk, None), {'rotary': phase})
        else:
            right, right_aux, right_load, *_ = block(right, model.topk, None, rotary=phase)
        aux.append(.5 * left_aux + .5 * right_aux)
        loads.append(.5 * left_load + .5 * right_load)
    if last:
        left, right = left[:, -1, :], right[:, -1, :]
    left_logits = model.lm_head(model.final_norm(left))
    right_logits = model.lm_head(model.final_norm(right))
    logits = merge_logits(left_logits, right_logits, x, tail, rule, perm, last=last)
    result = dict(logits=logits, aux=torch.stack(aux).mean(), loads=torch.stack(loads))
    if details:
        result.update(left_logits=left_logits, right_logits=right_logits,
                      work=work_counts(model, x, layer, last=last))
    return result


@torch.no_grad()
def clip_fork(model, layer, max_norm=1.):
    """Double fork gradients, then clip all present grads in the paired norm.

    Use in place of ordinary global clipping, after one backward and before
    one optimizer step. The paired contribution is the mean of the two
    squared norms after doubling, with shared gradients counted once.
    """
    assert layer == model._fork_layer
    attention = model.layers[layer].attn
    paired = set(model.fork_qk.values())
    paired.update(getattr(attention, f'{name}_proj').weight for name in model.fork_qk)
    shared_grads, paired_grads = [], []
    for parameter in model.parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if parameter in paired:
            grad.mul_(2.)
            paired_grads.append(grad)
        else:
            shared_grads.append(grad)
    shared_sq = torch.stack(torch._foreach_norm(shared_grads, 2.)).square().sum()
    paired_sq = torch.stack(torch._foreach_norm(paired_grads, 2.)).square().sum()
    norm = (shared_sq + .5 * paired_sq).sqrt()
    factor = (max_norm / (norm + 1e-6)).clamp(max=1.)
    torch._foreach_mul_(shared_grads + paired_grads, factor)
    return norm
