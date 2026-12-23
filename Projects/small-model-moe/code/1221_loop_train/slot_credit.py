"""Matched interpolation and gate credit for the final routed slot."""

import torch


EPS = 1e-9


def sample_probes(scores):
    blocks = scores.shape[0] // 4
    tokens = torch.arange(0, 4 * blocks, 4, device=scores.device)
    tokens = tokens + torch.randint(0, 4, (blocks,), device=scores.device)
    return tokens, torch.rand(blocks, dtype=scores.dtype, device=scores.device)


def slot_weights(scores, selection, idx, weights, tokens, t, *, credit):
    """Replace the probed Top3 weights and return the extra assignment per probe."""
    chosen = idx.index_select(0, tokens)
    ranked = selection.index_select(0, tokens)
    rival = ranked.scatter(1, chosen, -torch.inf).argmax(dim=1, keepdim=True)
    probed_scores = scores.index_select(0, tokens)
    original = weights.index_select(0, tokens)
    alternative = torch.cat((probed_scores.gather(1, chosen[:, :2]), probed_scores.gather(1, rival)), dim=1)
    replacement = alternative / (alternative.sum(dim=1, keepdim=True) + EPS)

    t = t.unsqueeze(1)
    if credit:
        third = chosen[:, 2:3]
        gap = ranked.gather(1, third) - ranked.gather(1, rival)
        scale = (probed_scores.gather(1, third) + alternative[:, 2:3]).clamp_min(EPS).detach()
        p = (2 * gap / scale).sigmoid()
        t = t + (p - p.detach())

    replace = 1 - t
    mixed = t * original + torch.cat((replace * replacement[:, :2], torch.zeros_like(t)), dim=1)
    return weights.index_copy(0, tokens, mixed), rival.squeeze(1), (replace * replacement[:, 2:3]).squeeze(1)
