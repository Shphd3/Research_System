"""Apply causal source-position biases to one native attention read."""
import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from e1_model import _disable_autocast, prior_gate_features
from e60_keys import steer_query


def score_prior(probabilities, rule, positions):
    """Map predecessor mass onto key positions and apply the absolute-time scale."""
    source = probabilities.float()
    if rule != 'score_prev':
        source = F.pad(source[..., :-1], (1, 0))
    time = positions.float().unsqueeze(-1)
    if rule == 'score_spread':
        return (time * source).log1p()
    return time.log1p() * source


def score_attention(query, key, value, normalized, gate, rule, match, *, training):
    probabilities, _, cue = match
    length, prefix = query.shape[-2], key.shape[-2]
    sources = torch.arange(prefix, device=query.device)
    positions = sources[prefix - length:]
    with _disable_autocast(query.device):
        if rule == 'score_gram':
            if query.dtype == torch.float64:
                # Compute the FP32 steering term separately to preserve the FP64 base query.
                correction = steer_query(torch.zeros_like(query), key, normalized, gate, 'pull_key',
                                         match, training=training)
                corrected = query + correction
            else:
                corrected = steer_query(query, key, normalized, gate, 'pull_key', match, training=training)
            # Keep the mask differentiable without repeating the gate projection.
            zero = (corrected[..., :1].float() - query[..., :1].float()) * 0.
            bias = zero.expand(-1, -1, -1, prefix)
            query = corrected
        else:
            features = torch.cat((prior_gate_features(normalized),
                                  cue.unsqueeze(-1) * math.sqrt(normalized.shape[-1])), dim=-1)
            logits = F.linear(features, gate.weight.float(), gate.bias.float())
            eta = (1. if training else .5) * logits.tanh().transpose(1, 2).unsqueeze(-1)
            bias = eta * score_prior(probabilities, rule, positions).unsqueeze(1)
        mask = bias.masked_fill(sources > positions[:, None], -torch.inf)
        # Preserve the native MATH kernel's dtype-dependent rounding.
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(query, key, value, attn_mask=mask.to(query.dtype),
                                                  is_causal=False)
