"""Function-preserving splits of the final shared FFN write."""

import torch
from torch import nn
from torch.nn import functional as F


SPLIT_MODES = ('split_full', 'split_fraction', 'split_constant', 'split_opposed')
FRACTION = 0.17583124757333185
CONSTANT = 0.17135391988854337


def opposed_scale(h9, h7):
    current, earlier = h9.float(), h7.float()
    energy = earlier.square().sum(dim=-1, keepdim=True)
    dot = (current * earlier).sum(dim=-1, keepdim=True)
    return (-dot / torch.where(energy == 0, 1., energy)).relu()


class SplitWrite(nn.Module):
    def __init__(self, base_weight, mode):
        super().__init__()
        self.mode = mode
        self.weight = nn.Parameter(base_weight.detach().float().clone())

    @property
    def needs_reference(self):
        return self.mode in ('split_constant', 'split_opposed')

    def forward(self, base_linear, h9, h7=None):
        if self.needs_reference != (h7 is not None):
            raise ValueError('Split reference is required exactly for split_constant and split_opposed')
        if h7 is not None and h7.shape != h9.shape:
            raise ValueError('Split reference must match the L9 shared activation shape')
        if self.mode == 'split_full':
            return F.linear(h9, self.weight)
        base_weight = base_linear.weight.float()
        contrast = self.weight.float() - base_weight
        if self.mode == 'split_fraction':
            return F.linear(h9, base_weight + FRACTION * contrast)
        base = base_linear(h9)
        scale = opposed_scale(h9, h7) if self.mode == 'split_opposed' else CONSTANT
        correction = F.linear(h7, contrast).float()
        return (base.float() - scale * correction).to(base.dtype)
