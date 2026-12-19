"""Shared causal embedding matches and per-layer soft value retrieval."""
import math

import torch
from torch.nn import functional as F

from e1_model import (SEPARATE_CONF_GATES, SEPARATE_GATES, SOFT_WRITE_GATES,
                      _disable_autocast, merge_heads, prior_gate_features)


def soft_match(embeddings, past, rule):
    """Build predecessor probabilities, their real mass and the left cue."""
    with _disable_autocast(embeddings.device):
        z = F.normalize(embeddings.float(), dim=-1)
        if rule in ('soft_detach', *SOFT_WRITE_GATES, *SEPARATE_GATES):
            z = z.detach()
        plain = rule == 'soft_plain'
        start = past - 1 if past and not plain else past
        similarity = torch.bmm(z[:, start:], z.transpose(1, 2))
        if plain:
            current = similarity
        elif past:
            current = similarity[:, 1:]
            left = F.pad(similarity[:, :1, :-1], (1, 0))
        else:
            current = similarity
            left = F.pad(similarity[:, :-1, :-1], (1, 0, 1, 0))
        scores = 16. * current - 11. if plain else 16. * current + 4. * left - 11.
        keys = torch.arange(z.shape[1], device=z.device)
        scores = scores.masked_fill(keys >= keys[past:, None], -torch.inf)
        probabilities = F.pad(scores, (0, 1)).softmax(-1)[..., :-1].contiguous()
        mass = probabilities.sum(-1)
        cue = torch.zeros_like(mass) if plain or rule == 'soft_blind' else (probabilities * left).sum(-1)
    return probabilities, mass, cue


def recalled_values(attention, values, probabilities, *, successor):
    bank = merge_heads(values).float()
    if successor:
        bank = F.pad(bank[:, 1:], (0, 0, 0, 1))
    recalled = torch.bmm(probabilities, bank)
    return recalled.unflatten(-1, attention.shape[1:2] + attention.shape[-1:]).transpose(1, 2)


def separate_read(attention, values, normalized, gate, rule, match, *, training):
    probabilities, mass, cue = match
    with _disable_autocast(attention.device):
        read = attention.float()
        features = prior_gate_features(normalized)
        features = torch.cat((features, cue.detach().float().unsqueeze(-1) * math.sqrt(features.shape[-1])), dim=-1)
        logits = F.linear(features, gate.weight.float(), gate.bias.float())
        if rule != 'sep_scale':
            recalled = recalled_values(attention, values, probabilities, successor=True)
        if rule in SEPARATE_CONF_GATES:
            relation = math.sqrt(read.shape[-1]) * F.cosine_similarity(
                read.detach(), recalled.detach(), dim=-1, eps=1e-6)
            relation = relation.masked_fill(mass[:, None, :] == 0, 0.).transpose(1, 2)
            logits = logits + torch.cat((relation, relation), dim=-1) * gate.relation.float()
        strength = .5 if training or rule == 'sep_conf_full' else .25
        gains = (strength * logits.tanh()).transpose(1, 2).unsqueeze(-1)
        if rule == 'sep_add':
            correction = gains * recalled
        else:
            public = mass[:, None, :, None] * read
            if rule == 'sep_scale':
                correction = -gains * public
            else:
                alpha, beta = gains.chunk(2, dim=1)
                if rule == 'sep_tied':
                    correction = (.5 * (alpha + beta)) * (recalled - public)
                else:
                    correction = alpha * recalled - beta * public
        return (read + correction).to(attention.dtype)


def soft_read(attention, values, normalized, gate, rule, match, *, training):
    if rule in SEPARATE_GATES:
        return separate_read(attention, values, normalized, gate, rule, match, training=training)
    probabilities, mass, cue = match
    with _disable_autocast(attention.device):
        if rule in ('soft_no_bank', 'soft_forward'):
            values = values.detach()
        recalled = recalled_values(attention, values, probabilities, successor=rule != 'soft_align')
        if rule == 'soft_bias':
            features, cue = torch.zeros_like(normalized, dtype=torch.float32), torch.zeros_like(cue)
        else:
            features = prior_gate_features(normalized)
        weight = gate.weight.float()
        logits = F.linear(features, weight[:, :-1].contiguous(), gate.bias.float())
        logits = logits + (cue.unsqueeze(-1) * math.sqrt(features.shape[-1])) * weight[:, -1]
        strength = .5 if training or rule == 'soft_full' else .25
        alpha = (strength * logits.tanh()).transpose(1, 2).unsqueeze(-1)
        read = attention.float()
        correction_read = read.detach() if rule in ('soft_no_scale', 'soft_forward') else read
        return (read + alpha * (recalled - mass[:, None, :, None] * correction_read)).to(attention.dtype)
