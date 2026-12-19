"""Index causal token recurrence and mix recalled evidence into selected execution."""
import math

import torch
from torch.nn import functional as F

from e1_model import _disable_autocast, prior_gate_features


def recall_positions(prefix, past, rule):
    """Return indices into the visible prefix and a strict recurrence mask."""
    if past:
        match = prefix[:, :past].eq(prefix[:, past:])
        successors = torch.arange(1, past + 1, device=prefix.device)
        positions = (match * successors).amax(-1, keepdim=True)
    else:
        tokens, order = prefix.sort(dim=-1, stable=True)
        successors = (order[:, :-1] + 1).masked_fill(tokens[:, 1:].ne(tokens[:, :-1]), 0)
        sorted_positions = torch.cat((torch.zeros_like(order[:, :1]), successors), dim=-1)
        positions = torch.empty_like(order).scatter_(-1, order, sorted_positions)
    valid = positions.ne(0)
    if rule in ('rec_lag', 'rec_wrong'):
        previous = torch.arange(past, prefix.shape[1], device=prefix.device).sub(1).clamp_min(0)
        positions = torch.where(valid, previous, 0)
    return positions, valid


def recall_left_cue(prefix, past, positions, valid, rule):
    """Compare the recalled occurrence's left neighbor with the current prefix."""
    if rule == 'rec_match_half':
        rule = 'rec_match'
    current = torch.arange(past, prefix.shape[1], device=prefix.device)
    eligible = valid & positions.ge(2) & current.ge(2)
    if rule == 'rec_present':
        return eligible
    offset = 1 if rule == 'rec_match' else 2
    recalled_left = prefix.gather(-1, (positions - 2).clamp_min(0))
    current_left = prefix.gather(-1, (current - offset).clamp_min(0).expand_as(positions))
    return eligible & recalled_left.eq(current_left)


def recall_alpha(features, gate):
    return .5 * F.linear(features, gate.weight.float(), gate.bias.float()).tanh()


def recall_read(attention, values, normalized, gate, rule, positions, valid, *, cue=None, alpha_scale=1.):
    with _disable_autocast(attention.device):
        index = positions[:, None, :, None].expand(-1, values.shape[1], -1, values.shape[-1])
        recalled = values.gather(-2, index).float()
        features = (torch.zeros_like(normalized, dtype=torch.float32) if rule == 'rec_bias' else
                    prior_gate_features(normalized))
        if cue is None:
            alpha = recall_alpha(features, gate)
        else:
            # Evaluate the extra column separately to retain the original D-wide projection.
            weight = gate.weight.float()
            base_logits = F.linear(features, weight[:, :-1].contiguous(), gate.bias.float())
            cue_feature = cue.unsqueeze(-1).float() * math.sqrt(features.shape[-1])
            alpha = .5 * (base_logits + cue_feature * weight[:, -1]).tanh()
        if rule == 'rec_tied':
            alpha = alpha.mean(-1, keepdim=True)
        if alpha_scale != 1.:
            alpha = alpha * alpha_scale
        alpha = alpha.masked_fill(~valid.unsqueeze(-1), 0.).transpose(1, 2).unsqueeze(-1)
        read = attention.float()
        return (read + alpha * (recalled - read)).to(attention.dtype)


def recall_ffn_scores(native, x, router, gate, rule, recalled, valid):
    alpha = recall_alpha(prior_gate_features(x), gate).masked_fill(~valid.unsqueeze(-1), 0.)
    scores = native if rule == 'rec_input' else native + alpha * F.linear(recalled.to(native.dtype), router)
    return scores, alpha
