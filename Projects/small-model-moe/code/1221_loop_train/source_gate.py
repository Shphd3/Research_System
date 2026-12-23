"""Condition the selected experts' inputs on the original TokenMix signal."""

import torch
from torch import nn
from torch.nn import functional as F


def source_controls(response, weights, *, tied):
    mass = weights.sum(dim=-1, keepdim=True)
    # A zero-mass row has no routed contribution.
    mean = (weights * response).sum(dim=-1, keepdim=True) / torch.where(mass == 0, 1., mass)
    return mean.expand_as(response) if tied else response - mean


class SourceGate(nn.Module):
    def __init__(self, d, experts, mode):
        super().__init__()
        self.mode = mode
        self.A = nn.Parameter(torch.zeros(2, experts, dtype=torch.float32))
        self.B = None
        if mode != 'source_static':
            self.B = nn.Parameter(torch.zeros(2, experts, d, dtype=torch.float32))

    def forward(self, delta, idx, weights, step):
        layer = step - 8
        scores = self.A[layer][idx]
        if self.B is not None:
            dynamic = F.linear(delta, self.B[layer]).gather(1, idx).float()
            scores = scores + dynamic
        return source_controls(scores.float().tanh(), weights.float(), tied=self.mode == 'source_tied')
