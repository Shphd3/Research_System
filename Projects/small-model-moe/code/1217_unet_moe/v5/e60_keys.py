"""Use a causal mixture of rotated public keys to steer the native query."""
import math

import torch
from torch.nn import functional as F

from e1_model import _disable_autocast, prior_gate_features
from e53_match import recalled_values


def steer_query(query, key, normalized, gate, rule, match, *, training):
    """Return a query for one native SDPA using the original key and value."""
    probabilities, _, cue = match
    length, head_dim = query.shape[-2:]
    prefix = key.shape[-2]
    with _disable_autocast(query.device):
        bank = (key if rule == 'pull_live' else key.detach()).float()
        bank = bank / bank.square().sum(dim=-1, keepdim=True).clamp_min(head_dim / 64.)
        direction = recalled_values(query, bank, probabilities, successor=rule != 'pull_prev')
        width = normalized.shape[-1]
        if rule == 'pull_const':
            features = normalized.new_zeros((*normalized.shape[:-1], width + 1), dtype=torch.float32)
        else:
            features = torch.cat((prior_gate_features(normalized), cue.unsqueeze(-1) * math.sqrt(width)), dim=-1)
        logits = F.linear(features, gate.weight.float(), gate.bias.float())
        eta = (1. if training else .5) * logits.tanh().transpose(1, 2).unsqueeze(-1)
        visible = torch.arange(prefix - length + 1, prefix + 1, device=query.device, dtype=torch.float32)
        scale = visible.log().view(1, 1, length, 1) * math.sqrt(head_dim)
        return (query.float() + eta * scale * direction).to(query.dtype)
