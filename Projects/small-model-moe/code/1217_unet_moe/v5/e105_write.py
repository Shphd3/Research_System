"""Adjust a native projection's AdamW write using a shadow gradient history.

Attach before graph capture. Train through iteration and set writer.alpha in
place between updates. Close windows outside capture. To reload, attach the
same writer topology before loading the model and native optimizer states.
"""
import torch
from torch import nn

import engine


MODES = ('token', 'shuffle', 'global', 'identity', 'common')
ADJUSTMENTS = ('rotate', 'scaled', 'length')
PARTS = ('q', 'k', 'v')
HEAD_METRICS = ('raw_grad_norm', 'contrast_norm', 'contrast_raw_cos', 'shadow_direction_norm',
                'native_step_norm', 'actual_step_norm', 'actual_native_cos', 'write_change_norm')
_native_iteration = engine.iteration


def group_labels(x, mode):
    return (x.roll(1, dims=0) if mode == 'shuffle' else x).reshape(-1).long()


@torch.no_grad()
def contrast_gradient(x, z, dq, vocab, mode):
    """Return the FP32 contraction and contributing/repeated-position counts.

    CUDA index_add may use nondeterministic floating-point accumulation.
    The sequence roll changes only the group labels, preserving their histogram.
    """
    with torch.autocast(z.device.type, enabled=False):
        features = z.flatten(0, 1).float()
        adjoint = dq.flatten(0, 1).float()
        labels = group_labels(x, mode)
        size = vocab
        if mode == 'global':
            labels = torch.zeros_like(labels)
            size = 1
        counts = labels.new_zeros(size).index_add_(0, labels, torch.ones_like(labels))
        repeated = counts.index_select(0, labels).gt(1).sum()
        if mode == 'identity':
            inputs = features
        else:
            sums = features.new_zeros((size, features.shape[-1])).index_add_(0, labels, features)
            means = sums / counts.clamp_min(1).unsqueeze(-1)
            centers = means.index_select(0, labels)
            inputs = centers if mode == 'common' else features - centers
        covered = labels.new_full((), labels.numel()) if mode in ('identity', 'common') else repeated
        return adjoint.T @ inputs, covered, repeated


def unit(vector, norm):
    denominator = torch.where(norm > 0, norm, 1.)
    return vector / denominator[:, None]


def cosine(left, right, left_norm, right_norm):
    return (unit(left, left_norm) * unit(right, right_norm)).sum(dim=-1)


class Writer(nn.Module):
    def __init__(self, weight, heads, layer, part, vocab, mode, strength, adjustment):
        super().__init__()
        self.heads, self.layer, self.part = heads, layer, part
        self.vocab, self.mode, self.strength, self.adjustment = vocab, mode, strength, adjustment
        self.register_buffer('alpha', weight.new_zeros(heads, dtype=torch.float32))
        self.register_buffer('exp_avg', torch.zeros_like(weight, dtype=torch.float32))
        self.register_buffer('exp_avg_sq', torch.zeros_like(self.exp_avg))
        self.register_buffer('steps', torch.zeros((), device=weight.device, dtype=torch.long))
        self.register_buffer('active_steps', self.steps.new_zeros(heads))
        self.register_buffer('window_steps', torch.zeros_like(self.steps))
        self.register_buffer('window_active_steps', torch.zeros_like(self.active_steps))
        self.register_buffer('window_counts', self.steps.new_zeros(3))
        self.register_buffer('window_clip', weight.new_zeros((), dtype=torch.float64))
        self.register_buffer('window_head_sums', weight.new_zeros((len(HEAD_METRICS), heads), dtype=torch.float64))
        self.register_buffer('window_cos_counts', self.steps.new_zeros((2, heads)))

    def get_extra_state(self):
        return dict(heads=self.heads, layer=self.layer, part=self.part, vocab=self.vocab,
                    mode=self.mode, strength=self.strength, adjustment=self.adjustment)

    def set_extra_state(self, state):
        assert state == self.get_extra_state()

    @torch.no_grad()
    def rewrite(self, weight, before, raw_grad, contrast, clip_factor, covered, repeated, tokens):
        """Update shadow Adam and adjust the actual native parameter displacement."""
        self.steps.add_(1)
        self.window_steps.add_(1)
        shadow_grad = contrast * clip_factor
        self.exp_avg.lerp_(shadow_grad, .1)
        self.exp_avg_sq.mul_(.95).addcmul_(shadow_grad, shadow_grad, value=.05)
        clock = self.steps.double()
        first = 1. - torch.pow(.9, clock)
        second = 1. - torch.pow(.95, clock)
        direction = -(self.exp_avg / first.float()) / ((self.exp_avg_sq / second.float()).sqrt() + 1e-8)

        origin = before.float().reshape(self.heads, -1)
        native = weight.float().reshape_as(origin) - origin
        shadow = direction.reshape_as(origin)
        native_norm = native.norm(dim=-1)
        shadow_norm = shadow.norm(dim=-1)
        amount = self.strength * self.alpha
        enabled = (amount > 0) & (native_norm > 0) & (shadow_norm > 0)
        proposed = native + (amount * native_norm)[:, None] * unit(shadow, shadow_norm)
        if self.adjustment == 'rotate':
            proposed = native_norm[:, None] * unit(proposed, proposed.norm(dim=-1))
        elif self.adjustment == 'length':
            proposed = proposed.norm(dim=-1)[:, None] * unit(native, native_norm)
        updated = (origin + proposed).reshape_as(weight).to(weight.dtype)
        weight.copy_(torch.where(enabled.repeat_interleave(weight.shape[0] // self.heads)[:, None], updated, weight))

        actual = weight.float().reshape_as(origin) - origin
        actual_norm = actual.norm(dim=-1)
        raw, estimate = (matrix.float().reshape_as(origin) for matrix in (raw_grad, contrast))
        raw_norm, estimate_norm = raw.norm(dim=-1), estimate.norm(dim=-1)
        self.window_head_sums.add_(torch.stack((
            raw_norm, estimate_norm, cosine(estimate, raw, estimate_norm, raw_norm), shadow_norm,
            native_norm, actual_norm, cosine(actual, native, actual_norm, native_norm),
            (actual - native).norm(dim=-1))))
        self.window_cos_counts.add_(torch.stack(((raw_norm > 0) & (estimate_norm > 0),
                                                 (actual_norm > 0) & (native_norm > 0))))
        self.active_steps.add_(enabled)
        self.window_active_steps.add_(enabled)
        self.window_counts[0].add_(tokens)
        self.window_counts[1].add_(covered)
        self.window_counts[2].add_(repeated)
        self.window_clip.add_(clip_factor)

    @torch.no_grad()
    def close_window(self):
        """Return JSON-ready window means and clear the window counters."""
        steps = self.window_steps.item()
        assert steps > 0
        end = self.steps.item()
        tokens, covered, repeated = self.window_counts.tolist()
        sums = self.window_head_sums.T.tolist()
        raw_cos, write_cos = self.window_cos_counts.tolist()
        heads = []
        for i, values in enumerate(sums):
            averages = {key: value / steps for key, value in zip(HEAD_METRICS, values, strict=True)}
            for key, count in (('contrast_raw_cos', raw_cos[i]), ('actual_native_cos', write_cos[i])):
                total = values[HEAD_METRICS.index(key)]
                averages[key] = total / count if count else None
                averages[f'{key}_count'] = count
            heads.append(averages)
        for row, used, cumulative, alpha in zip(heads, self.window_active_steps.tolist(),
                                                self.active_steps.tolist(), self.alpha.tolist(), strict=True):
            row.update(active_steps=used, cumulative_active_steps=cumulative, alpha_next=alpha)
        receipt = dict(start_step=end - steps, completed_steps=end, steps=steps, tokens=tokens,
                       covered_tokens=covered, repeated_tokens=repeated, coverage=covered / tokens,
                       clip_factor=self.window_clip.item() / steps, heads=heads)
        for counter in (self.window_steps, self.window_active_steps, self.window_counts,
                        self.window_clip, self.window_head_sums, self.window_cos_counts):
            counter.zero_()
        return receipt


def attach(model, opt, layer, part, vocab, mode, strength=.5, *, adjustment='rotate'):
    """Attach a parameter-free controller to an existing projection."""
    assert not hasattr(model, 'writer') and 0 <= layer < model.depth
    assert part in PARTS and mode in MODES and adjustment in ADJUSTMENTS and 0. <= strength <= .9
    weight = getattr(model.layers[layer].attn, f'{part}_proj').weight
    assert any(p is weight for group in opt.param_groups for p in group['params'])
    writer = Writer(weight, model.heads, layer, part, vocab, mode, strength, adjustment)
    model.add_module('writer', writer.train(model.training))
    return writer


def iteration(c, m, opt, x, y, lr, guard=None):
    """One native objective, backward and AdamW step, with a post-step write."""
    if not m.training:
        return _native_iteration(c, m, opt, x, y, lr, guard)
    writer = m.writer
    projection = getattr(m.layers[writer.layer].attn, f'{writer.part}_proj')
    seen = {}

    def capture(_module, args, output):
        z, = args
        seen['z'] = z.detach()

        def capture_grad(grad):
            seen['dq'] = grad.detach()

        output.register_hook(capture_grad)

    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    handle = projection.register_forward_hook(capture)
    try:
        total, loss, aux, loads, teaching = engine.objective(c, m, x, y)
    finally:
        handle.remove()
    total.backward()
    weight = projection.weight
    with torch.no_grad(), torch.autocast(weight.device.type, enabled=False):
        raw_grad = weight.grad.detach().clone()
        contrast, covered, repeated = contrast_gradient(x, seen['z'], seen['dq'], writer.vocab, writer.mode)
        norm = nn.utils.clip_grad_norm_(m.parameters(), 1., foreach=True)
        factor = (1. / (norm + 1e-6)).clamp(max=1.)
        before = weight.detach().clone()
    opt.step()
    with torch.autocast(weight.device.type, enabled=False):
        writer.rewrite(weight, before, raw_grad, contrast, factor, covered, repeated, x.numel())
    if guard is not None:
        guard.apply(m)
    m.update_balance(loads)
    return torch.stack([loss.detach(), aux.detach(), norm.detach(), total.detach(),
                        *loads.detach().flatten().unbind(), *teaching])
