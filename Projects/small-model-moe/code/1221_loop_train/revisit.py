"""Reweight the previous loop's individual routed contributions."""

import torch
from torch import nn
from torch.nn import functional as F


REVISIT_MODES = ('revisit_pool', 'revisit_old', 'revisit_gate', 'revisit_now')


def response(query, values):
    rms_inv = (values.square().mean(dim=-1) + 1e-6).rsqrt()
    dot = (query * values).sum(dim=-1)
    return (dot * rms_inv * values.shape[-1] ** -.5).tanh()


def centered_weights(p, a):
    mass = p.sum(dim=-1, keepdim=True)
    w = p / torch.where(mass == 0, 1., mass)
    return p * (a - (w * a).sum(dim=-1, keepdim=True))


class Revisit(nn.Module):
    def __init__(self, d, mode):
        super().__init__()
        self.mode = mode
        self.W = nn.Parameter(torch.zeros(2, d, d, dtype=torch.float32))

    def forward(self, previous, q, step):
        values, p, x_old = previous
        query_input = x_old if self.mode == 'revisit_old' else q
        query = F.linear(query_input, self.W[step - 8]).float()
        values, p = values.float(), p.float()
        if self.mode == 'revisit_pool':
            pooled = (p.unsqueeze(-1) * values).sum(dim=-2)
            return .5 * response(query, pooled).unsqueeze(-1) * pooled
        a = response(query.unsqueeze(-2), values)
        return .5 * (centered_weights(p, a).unsqueeze(-1) * values).sum(dim=-2)
