"""Head-local feature-frequency discount for the Top-1 expert score."""
import torch


def make_weights(frequency, strength, onset=0.0):
    if not 0.0 <= strength < 1.0:
        raise ValueError("The frequency discount must leave a positive feature weight.")
    excess = (frequency - onset).clamp_min(0.)
    return 1. - strength * excess / (excess + 1. / 128.)


def expert_scores(values, indices, count, groups, weights=None):
    group = indices // (count // groups)
    energy = values.square()
    if weights is not None:
        heads = torch.arange(indices.shape[0], device=indices.device)[:, None, None]
        energy = energy * weights[heads, indices]
    scores = values.new_zeros((*indices.shape[:-1], groups))
    return scores.scatter_add_(-1, group, energy)
