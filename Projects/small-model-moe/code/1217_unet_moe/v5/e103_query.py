"""Stage a private residual on one native Query projection.

Attach before graph capture. Run iteration once per update and call advance
outside the graph at the completed-update boundary. Reload by attaching the
saved layer and gate rule before loading model and optimizer state.
"""
import torch
from torch import nn
from torch.nn import functional as F

import e101_stage as e101


POLICIES = e101.POLICIES
RULES = ('constant', 'prior', 'learned', 'neutral', 'permuted')
BUCKETS = ('A', 'C', 'all')


def outcome_masks(x, y, tail):
    """Return strict retrieval-opportunity A/C masks over supervised positions."""
    pos = torch.arange(x.shape[1], device=x.device)
    prior = pos < pos[:, None]
    same_x = x.unsqueeze(-1) == x.unsqueeze(1)
    prior_y = (y.unsqueeze(-1) == x.unsqueeze(1)) & prior
    ny = prior_y.sum(dim=-1, dtype=torch.int32)
    linked = (prior_y[..., 1:] & same_x[..., :-1]).any(dim=-1)
    valid = y != -100
    target_tail = tail[y.masked_fill(~valid, 0)]
    eligible = ((pos >= 16) & valid & ~tail[x] & target_tail & (x != y)
                & (same_x & prior).any(dim=-1))
    return eligible & (ny == 0), eligible & (ny == 1) & linked


class Stage(e101.Stage):
    """Use the E101 scheduler with A/C in place of its left/right sketches."""

    def __init__(self, layer, tail, policy, rule, start, block, seed, heads, weight, clock):
        nn.Module.__init__(self)
        self.layer, self.part, self.heads = layer, 'q', heads
        self.policy, self.rule, self.start, self.block, self.seed = policy, rule, start, block, seed
        device = weight.device
        rows, width = weight.shape
        head_dim = rows // heads
        rng = torch.Generator(device='cpu').manual_seed(seed)
        tail = tail.detach().to(device).clone()
        self.register_buffer('tail', tail)
        if rule == 'permuted':
            perm = torch.randperm(tail.numel(), generator=rng, device='cpu').to(device)
            self.register_buffer('route_tail', tail[perm])
        out = torch.stack([torch.randperm(head_dim, generator=rng, device='cpu')[:8] + h * head_dim
                           for h in range(heads)])
        inp = torch.randperm(width, generator=rng, device='cpu')[:64]
        self.register_buffer('output_indices', out.to(device))
        self.register_buffer('input_indices', inp.to(device))
        self.delta = nn.Parameter(torch.zeros_like(weight))
        gate = None
        if rule in ('learned', 'neutral'):
            gate = torch.zeros((heads, width), dtype=torch.float32, device='cpu')
            if rule == 'neutral':
                gate.normal_(std=.02, generator=rng)
            gate = nn.Parameter(gate.to(device))
        self.register_parameter('gate_weight', gate)

        self.register_buffer('steps', clock.clone())
        self.register_buffer('window_start', clock.clone())
        self.register_buffer('alpha', weight.new_zeros(heads, dtype=torch.float32))
        self.register_buffer('previous_proposal', torch.zeros_like(self.alpha))
        # E101 treats the last dimension as a vector when it computes cosines.
        self.register_buffer('gradient_sums', self.alpha.new_zeros((2, 2, heads, out.shape[1] * inp.numel())))
        self.register_buffer('parity_counts', clock.new_zeros(2))
        self.register_buffer('sample_counts', clock.new_zeros((2, len(BUCKETS))))
        self.register_buffer('gate_sums', torch.zeros((len(BUCKETS), heads), dtype=torch.float64, device=device))
        self.register_buffer('route_mass', self.gate_sums.new_zeros(1))
        self.register_buffer('route_tokens', clock.new_zeros(1))
        if policy == 'always':
            self.alpha.fill_(1.)
        elif policy == 'fixed':
            self.alpha.copy_(clock.ge(start).expand_as(self.alpha))
        elif policy == 'ramp':
            level = .5 * (clock.ge(start - block).float() + clock.ge(start + block).float())
            self.alpha.copy_(level.expand_as(self.alpha))

    def gate_values(self, x, features):
        if self.rule == 'constant':
            return self.alpha.new_ones((*x.shape, self.heads))
        if self.rule == 'neutral':
            return F.linear(features.float(), self.gate_weight).sigmoid()
        tail = self.route_tail if self.rule == 'permuted' else self.tail
        prior, _ = e101.prior_masks(x, tail)
        prior = prior.unsqueeze(-1).float()
        if self.rule == 'learned':
            return (F.linear(features.float(), self.gate_weight) + (2. * prior - 1.)).sigmoid()
        return prior.expand(*x.shape, self.heads)

    @torch.no_grad()
    def record(self, x, y, features, query_grad, gate):
        """Accumulate sketches of total-loss query adjoints times sampled inputs."""
        with torch.autocast(x.device.type, enabled=False):
            masks = torch.stack((*outcome_masks(x, y, self.tail), y != -100)).flatten(1)
            z = features.flatten(0, 1).index_select(1, self.input_indices).float()
            dq = query_grad.flatten(0, 1).index_select(1, self.output_indices.flatten()).float()
            products = [(dq * mask[:, None]).T @ z for mask in masks[:2].unbind()]
            sketch = torch.stack(products).reshape_as(self.gradient_sums[0])
            self.steps.add_(1)
            odd = self.steps.remainder(2)
            parity = torch.stack((1 - odd, odd))
            self.gradient_sums.add_(parity[:, None, None, None] * sketch)
            self.parity_counts.add_(parity)
            counts = masks.sum(dim=1)
            self.sample_counts.add_(parity[:, None] * counts)
            masses = (masks.unsqueeze(-1) * gate.flatten(0, 1)).sum(dim=1, dtype=torch.float64)
            self.gate_sums.add_(masses)
            self.route_mass.add_(masses[-1].mean())
            self.route_tokens.add_(counts[-1])

    @torch.no_grad()
    def advance(self, completed_steps, override=None):
        counts = self.sample_counts.tolist()
        masses = self.gate_sums.tolist()
        receipt = super().advance(completed_steps, override=override)
        receipt['outcomes'] = {}
        for name, even, odd, mass in zip(BUCKETS, *counts, masses, strict=True):
            n = even + odd
            receipt['outcomes'][name] = dict(even=even, odd=odd, tokens=n,
                                             gate_mean=[value / n if n else None for value in mass])
        self.sample_counts.zero_()
        self.gate_sums.zero_()
        return receipt


def attach_stage(model, opt, layer, tail, policy, rule, *, start=1536, block=128, seed=10311):
    """Append a zero residual and an optional gate to the native Q AdamW group."""
    assert not hasattr(model, 'stage')
    assert 0 <= layer < model.depth and policy in POLICIES and rule in RULES and block > 0
    q = model.layers[layer].attn.q_proj.weight
    group, = (entry for entry in opt.param_groups if any(param is q for param in entry['params']))
    native = opt.state[q] if q in opt.state else None
    clock = (torch.zeros((), device=q.device, dtype=torch.long) if native is None else
             native['step'].detach().to(device=q.device, dtype=torch.long))
    stage = Stage(layer, tail, policy, rule, start, block, seed, model.heads, q, clock)
    model.add_module('stage', stage.train(model.training))
    for param in stage.parameters():
        group['params'].append(param)
        if native is not None:
            slot = dict(step=native['step'].detach().clone(), exp_avg=torch.zeros_like(param),
                        exp_avg_sq=torch.zeros_like(param))
            if group['amsgrad']:
                slot['max_exp_avg_sq'] = torch.zeros_like(param)
            opt.state[param] = slot
    return stage


def stage_forward(model, x, teacher_y=None):
    """Run one native forward. The optional labels are read only in backward."""
    control = model.stage
    projection = model.layers[control.layer].attn.q_proj

    def replace(_module, args, q):
        z, = args
        z = z.detach()
        residual = F.linear(z, control.delta).unflatten(-1, (control.heads, -1))
        with torch.autocast(z.device.type, enabled=False):
            gate = control.gate_values(x, z)
            delta = (residual.float() * (gate * control.alpha).unsqueeze(-1)).flatten(-2)
        mixed = q + delta.to(q.dtype)
        if model.training and teacher_y is not None and mixed.requires_grad:
            def observe(dq):
                control.record(x, teacher_y, z, dq, gate.detach())
            mixed.register_hook(observe)
        return mixed

    handle = projection.register_forward_hook(replace)
    try:
        return model(x)
    finally:
        handle.remove()


@torch.no_grad()
def clip(model):
    """Mirror native clipping, then apply the smaller cap to private grads."""
    private = tuple(model.stage.parameters())
    private_set = set(private)
    native = [p for p in model.parameters() if p not in private_set]
    norm = nn.utils.clip_grad_norm_(native, 1., foreach=True)
    grads = [p.grad for p in private]
    private_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.)), 2.)
    factor = (1. / (norm.maximum(private_norm) + 1e-6)).clamp(max=1.)
    torch._foreach_mul_(grads, factor)
    return norm


def iteration(cfg, model, opt, x, y, lr, guard=None):
    """Native CE and balance, one backward, one optimizer update."""
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    with torch.autocast(x.device.type, torch.bfloat16, enabled=cfg['bf16']):
        result = stage_forward(model, x, teacher_y=y)
        loss = F.cross_entropy(result['logits'].flatten(0, -2), y.reshape(-1), ignore_index=-100)
        aux, loads = result['aux'], result['loads']
        total = loss + cfg['lb'] * aux
    total.backward()
    norm = clip(model)
    opt.step()
    if guard is not None:
        guard.apply(model)
    model.update_balance(loads)
    return torch.stack([loss.detach(), aux.detach(), norm.detach(), total.detach(), *loads.detach().flatten().unbind()])
