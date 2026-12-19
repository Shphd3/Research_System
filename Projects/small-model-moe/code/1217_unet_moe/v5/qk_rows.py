"""Pack visible V5 fields before the native PerLayer Transformer."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from per_layer import PerLayer
from qk_data import VOCAB, records

LAYOUT_SPANS = {'raw': 45, 'rows': 5, 'pair': 5, 'seven': 7}
BASE = VOCAB + 1
EMBED_STD = .04


def _pack_fields(*fields):
    packed = fields[-1]
    for field in reversed(fields[:-1]):
        packed = packed * BASE + field
    return packed


def pack_rows(x, layout):
    """Pack the selected IDs losslessly into one integer per model position."""
    rows = _pack_fields(*records(x))
    alias, item, a, b = (x[:, i:i + 1] for i in (40, 37, 42, 43))
    if layout == 'seven':
        return torch.cat((rows, a, b, _pack_fields(alias, item)), dim=1)
    return torch.cat((rows, _pack_fields(alias, item, a, b)), dim=1)


class RowEmbedding(nn.Module):
    def __init__(self, weight, layout):
        super().__init__()
        self.weight = weight
        self.layout = layout

    def _embed_fields(self, packed, count):
        ids = []
        for _ in range(count - 1):
            ids.append(packed.remainder(BASE))
            packed = packed // BASE
        ids.append(packed)
        return F.embedding(torch.stack(ids, dim=-1), self.weight).unbind(-2)

    def forward(self, packed):
        place, item, color = self._embed_fields(packed[:, :4], 3)
        rows = (place + item + color) / math.sqrt(3)
        if self.layout == 'seven':
            prompts = F.embedding(packed[:, 4:6], self.weight)
            alias, item = self._embed_fields(packed[:, -1:], 2)
            query = (alias + item) / math.sqrt(2)
            return torch.cat((rows, prompts, query), dim=1)
        alias, item, a, b = self._embed_fields(packed[:, -1:], 4)
        if self.layout == 'pair':
            query = (alias + item + a * b / EMBED_STD) / math.sqrt(3)
        else:
            query = (alias + item + a + b) / 2
        return torch.cat((rows, query), dim=1)


class RowsPerLayer(PerLayer):
    """Use the original embedding parameter and the native causal backbone."""

    def __init__(self, *, layout, **architecture):
        super().__init__(**architecture)
        self.layout = layout
        self.tok_emb = RowEmbedding(self.tok_emb.weight, layout)

    def forward(self, x, last=False, trace=False):
        return super().forward(pack_rows(x, self.layout), last=last, trace=trace)
