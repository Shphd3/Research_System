"""Route Q/K once and use two parity sums to schedule per-head writes.

Attach before capture. Each update calls stage_forward, one backward,
stage_clip, then AdamW.step. Call Stage.advance outside the graph after each
block and after the final partial block. Use the absolute optimizer coordinate.
To reload, attach the saved layer, part and rule before loading model and AdamW.
"""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

import e99_fork


POLICIES = ('tied', 'always', 'fixed', 'ramp', 'adaptive', 'replay')
RULES = ('prior', 'learned', 'neutral', 'permute')


def prior_masks(x, tail):
    """Return query and key right-route masks shaped [batch, time]."""
    key = tail[x]
    positions = torch.arange(x.shape[1], device=x.device)
    visible = positions[:-1] < positions[:, None]
    same = x.unsqueeze(-1) == x[:, None, :-1]
    query = (same & visible & key[:, None, 1:]).any(dim=-1)
    return query, key


class Stage(nn.Module):
    def __init__(self, layer, part, tail, policy, rule, start, block, seed, heads, weight, clock):
        super().__init__()
        self.layer, self.part, self.heads = layer, part, heads
        self.policy, self.rule, self.start, self.block, self.seed = policy, rule, start, block, seed
        device = weight.device
        width = weight.shape[1]
        per_head = len(part) * (weight.shape[0] // heads) * width
        generator = torch.Generator(device='cpu').manual_seed(seed)
        self.register_buffer('sample', torch.stack([
            torch.randperm(per_head, generator=generator, device='cpu')[:max(1, per_head // 16)]
            for _ in range(heads)
        ]).to(device))
        tail = tail.detach().to(device=device).clone()
        if rule == 'permute':
            perm = torch.randperm(tail.numel(), generator=generator, device='cpu').to(device)
            tail = tail[perm]
        self.register_buffer('tail', tail)
        self.gates = nn.ParameterDict()
        if rule in ('learned', 'neutral'):
            for name in part:
                if rule == 'neutral':
                    initial = torch.randn((1, width), generator=generator, dtype=torch.float32, device='cpu')
                    initial.mul_(.01 / sqrt(width))
                else:
                    initial = torch.zeros((1, width), dtype=torch.float32, device='cpu')
                self.gates[name] = nn.Parameter(initial.to(device))

        self.register_buffer('steps', clock.clone())
        self.register_buffer('window_start', clock.clone())
        self.register_buffer('alpha', weight.new_zeros(heads, dtype=torch.float32))
        self.register_buffer('previous_proposal', torch.zeros_like(self.alpha))
        self.register_buffer('gradient_sums', self.alpha.new_zeros((2, 2, heads, self.sample.shape[1])))
        self.register_buffer('parity_counts', clock.new_zeros(2))
        self.register_buffer('route_mass', torch.zeros(len(part), dtype=torch.float64, device=device))
        self.register_buffer('route_tokens', clock.new_zeros(len(part)))
        if policy == 'always':
            self.alpha.fill_(1.)
        elif policy == 'fixed':
            self.alpha.copy_(clock.ge(start).expand_as(self.alpha))
        elif policy == 'ramp':
            half = clock.ge(start - block).float() * .5 + clock.ge(start + block).float() * .5
            self.alpha.copy_(half.expand_as(self.alpha))

    def get_extra_state(self):
        return dict(layer=self.layer, part=self.part, rule=self.rule, policy=self.policy,
                    start=self.start, block=self.block, seed=self.seed, heads=self.heads)

    def set_extra_state(self, state):
        assert (state['layer'], state['part'], state['rule'], state['heads']) == (
            self.layer, self.part, self.rule, self.heads)
        self.policy, self.start, self.block, self.seed = (
            state['policy'], state['start'], state['block'], state['seed'])

    @torch.no_grad()
    def advance(self, completed_steps, override=None):
        """Audit and close the active window. Replay requires an explicit next alpha."""
        actual, beginning = torch.stack((self.steps, self.window_start)).tolist()
        assert actual == completed_steps and 0 < actual - beginning <= self.block
        counts = self.parity_counts.tolist()
        assert sum(counts) == actual - beginning
        sums = self.gradient_sums.cpu().double()
        assert torch.isfinite(sums).all()
        even_l, even_r = sums[0]
        odd_l, odd_r = sums[1]
        used = self.alpha.cpu().clone()
        previous = self.previous_proposal.cpu()

        def cosine(x, y):
            den = x.norm().item() * y.norm().item()
            return x.dot(y).item() / den if den else None

        heads = []
        for h in range(self.heads):
            a = cosine(even_l[h], odd_l[h])
            b = cosine(even_r[h], odd_r[h])
            u = cosine(even_l[h], odd_r[h])
            v = cosine(odd_l[h], even_r[h])
            sufficient = None not in (a, b, u, v)
            s = (a + b) / 2 if a is not None and b is not None else None
            c = (u + v) / 2 if u is not None and v is not None else None
            proposal = 0.
            if sufficient and a > 0 and b > 0 and s > c:
                proposal = 1. if u < 0 and v < 0 else .5
            heads.append(dict(a=a, b=b, u=u, v=v, S=s, C=c, proposal=proposal))

        proposal = used.new_tensor([row['proposal'] for row in heads])
        if self.policy == 'adaptive':
            next_alpha = used.maximum(used.add(.5).minimum(previous.minimum(proposal)))
        elif self.policy == 'replay':
            assert override is not None
            next_alpha = torch.as_tensor(override, dtype=used.dtype, device='cpu').expand_as(used)
            assert ((0 <= next_alpha) & (next_alpha <= 1)).all()
        else:
            level = 0.
            if self.policy == 'always' or (self.policy == 'fixed' and actual >= self.start):
                level = 1.
            elif self.policy == 'ramp':
                level = .5 * (int(actual >= self.start - self.block) + int(actual >= self.start + self.block))
            next_alpha = torch.full_like(used, level)
        if self.policy != 'replay':
            assert override is None

        masses, tokens = self.route_mass.tolist(), self.route_tokens.tolist()
        routes = {name: dict(tokens=n, right_mass=mass, right_fraction=mass / n if n else None)
                  for name, mass, n in zip(self.part, masses, tokens, strict=True)}
        for row, old, new in zip(heads, used.tolist(), next_alpha.tolist(), strict=True):
            row.update(alpha_used=old, alpha_next=new)
        receipt = dict(start_step=beginning, completed_steps=actual, steps=actual - beginning,
                       even_steps=counts[0], odd_steps=counts[1], heads=heads, routes=routes)
        self.alpha.copy_(next_alpha)
        self.previous_proposal.copy_(proposal)
        self.window_start.copy_(self.steps)
        for buffer in (self.gradient_sums, self.parity_counts, self.route_mass, self.route_tokens):
            buffer.zero_()
        return receipt


def attach_stage(model, opt, layer, tail, policy, rule, *, start=1536, block=128, part='qk', seed=10117):
    """Clone projections and their AdamW slots at the current update boundary."""
    assert policy in POLICIES and rule in RULES and block > 0
    copies = e99_fork.attach(model, opt, layer, part)
    attention = model.layers[layer].attn
    original = getattr(attention, f'{part[0]}_proj').weight
    clock = (opt.state[original]['step'].detach().to(device=original.device, dtype=torch.long)
             if original in opt.state else torch.zeros((), dtype=torch.long, device=original.device))
    stage = Stage(layer, part, tail, policy, rule, start, block, seed, model.heads, original, clock)
    model.add_module('stage', stage.train(model.training))
    for name, gate in stage.gates.items():
        group, = (g for g in opt.param_groups if any(p is copies[name] for p in g['params']))
        group['params'].append(gate)
    return stage


def stage_forward(model, x):
    """Run the original model once with temporary Q/K projection hooks."""
    stage = model.stage
    attention = model.layers[stage.layer].attn
    masks = {} if stage.rule == 'neutral' else dict(zip('qk', prior_masks(x, stage.tail), strict=True))

    def route(name, slot):
        def hook(_module, args, left):
            z, = args
            right = F.linear(z, model.fork_qk[name])
            if name in stage.gates:
                with torch.autocast(z.device.type, enabled=False):
                    logits = F.linear(z.detach().float(), stage.gates[name])
                    if stage.rule == 'learned':
                        logits = logits + (2. * masks[name].unsqueeze(-1).float() - 1.)
                    p = logits.sigmoid()
                    mixed = (left.float() + p * (right.float() - left.float())).to(left.dtype)
            else:
                p = masks[name].unsqueeze(-1)
                mixed = torch.where(p, right, left)
            if model.training:
                with torch.no_grad():
                    stage.route_mass[slot].add_(p.detach().sum(dtype=torch.float64))
                    stage.route_tokens[slot].add_(p.numel())
            return mixed
        return hook

    handles = [getattr(attention, f'{name}_proj').register_forward_hook(route(name, slot))
               for slot, name in enumerate(stage.part)]
    try:
        return model(x)
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def stage_clip(model, max_norm=1.):
    """Record raw gradient sketches, mix the actual writes and clip once."""
    stage = model.stage
    attention = model.layers[stage.layer].attn
    pairs = [(getattr(attention, f'{name}_proj').weight, model.fork_qk[name]) for name in stage.part]
    paired = {p for pair in pairs for p in pair}
    raw = [(left.grad, right.grad) for left, right in pairs]
    sketches = torch.stack([
        torch.cat([pair[side].reshape(stage.heads, -1) for pair in raw], dim=1)
        .gather(1, stage.sample).float() for side in (0, 1)
    ])
    stage.steps.add_(1)
    odd = stage.steps.remainder(2)
    parity = torch.stack((1 - odd, odd))
    stage.gradient_sums.add_(sketches.unsqueeze(0) * parity[:, None, None, None])
    stage.parity_counts.add_(parity)

    alpha = stage.alpha[:, None, None]
    own, other = 1. + alpha, 1. - alpha
    for left, right in raw:
        gl = left.reshape(stage.heads, -1, left.shape[-1])
        gr = right.reshape_as(gl)
        ul, ur = own * gl + other * gr, other * gl + own * gr
        left.copy_(ul.reshape_as(left))
        right.copy_(ur.reshape_as(right))

    shared = [p.grad for p in model.parameters() if p not in paired and p.grad is not None]
    private = [g for pair in raw for g in pair]
    pair_sq = torch.stack(torch._foreach_norm(private, 2.)).square().sum()
    shared_sq = torch.stack(torch._foreach_norm(shared, 2.)).square().sum() if shared else pair_sq.new_zeros(())
    norm = (shared_sq + .5 * pair_sq).sqrt()
    coefficient = (max_norm / (norm + 1e-6)).clamp(max=1.)
    torch._foreach_mul_(shared + private, coefficient)
    return norm
