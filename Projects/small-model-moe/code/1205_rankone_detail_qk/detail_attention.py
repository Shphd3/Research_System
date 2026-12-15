"""Separate detail retrieval from common-key scores, with shared K/V projections."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from independent_qk import IndependentAttention
from rankone import span_basis


class SparseQueryRouter(nn.Module):
    def __init__(self, hidden, width, scale, cfg):
        super().__init__()
        groups = cfg["groups"]
        features = cfg["expansion"] * width
        self.encoder = nn.Linear(width, features, bias=False)
        self.decoder = nn.Linear(features, width, bias=False)
        self.experts = nn.ModuleList(nn.Linear(hidden, width, bias=False) for _ in range(groups))
        self.top = cfg["top_features"]
        self.features_per_group = features // groups
        for expert in self.experts:
            nn.init.normal_(expert.weight, std=scale)

    def forward(self, hidden, residual, valid=None):
        target = residual.detach()
        values, indices = self.encoder(target).relu().topk(self.top, dim=-1)
        groups = indices // self.features_per_group
        scores = values.float().new_zeros((*values.shape[:-1], len(self.experts)))
        scores.scatter_add_(-1, groups, values.float().square())
        probabilities = scores.softmax(dim=-1)
        gate, expert_ids = probabilities.max(dim=-1)

        flat = hidden.flatten(0, 1)
        selected = expert_ids.flatten()
        query = residual.new_zeros((flat.size(0), residual.size(-1)))
        for index, expert in enumerate(self.experts):
            rows = (selected == index).nonzero().flatten()
            delta = expert(flat.index_select(0, rows))
            query = query.index_add(0, rows, delta.to(query.dtype))

        diagnostics = None
        if valid is not None:
            code = values.new_zeros((*values.shape[:-1], self.encoder.out_features))
            code = code.scatter(-1, indices, values)
            dictionary = F.normalize(self.decoder.weight.float(), dim=0)
            reconstruction = F.linear(code, dictionary)
            target = target.float()
            error = (reconstruction.float() - target).square().mean(dim=-1)
            energy = target.square().mean(dim=-1).clamp_min(1e-6)
            reconstruction_sum = ((error / energy) * valid).sum()
            count = valid.sum().clamp_min(1)
            load = (F.one_hot(expert_ids, len(self.experts)) * valid.unsqueeze(-1)).sum(dim=(0, 1))
            soft_load = (probabilities * valid.unsqueeze(-1)).sum(dim=(0, 1))
            balance_sum = len(self.experts) * (load.detach() * soft_load).sum() / count
            diagnostics = (reconstruction_sum, balance_sum, load)
        return query.view_as(residual), gate, expert_ids, diagnostics


class DetailAttention(IndependentAttention):
    def __init__(self, native, options, cfg):
        # Use native projections and the original two-map attention kernel.
        nn.Module.__init__(self)
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = native.q, native.k, native.v, native.o
        self.q_norm, self.k_norm = native.qnorm, native.knorm
        self.nq = options.num_attention_heads
        self.nk = options.num_key_value_heads
        self.d = options.head_dim
        self.q_side = SparseQueryRouter(options.hidden_size, self.nq * self.d, options.initializer_range, cfg)
        self.mix_logit = nn.Parameter(torch.tensor(math.log(cfg["gamma_init"] / (1 - cfg["gamma_init"]))))

    def forward(self, x, cos, sin, *, valid=None, duplicate_shared=False):
        q_common, q_residual = self.q_proj.forward_split(x)
        k_common, k_residual = self.k_proj.forward_split(x)
        v = self.heads(self.v_proj(x), self.nk)
        shared_q = self.position(q_common + q_residual, self.q_norm, self.nq, cos, sin)
        shared_k = self.position(k_common + k_residual, self.k_norm, self.nk, cos, sin)
        shared = self.attention(shared_q, shared_k, v)
        if duplicate_shared:
            return self.o_proj(shared.transpose(1, 2).flatten(2)), None, None

        delta, gate, selected, diagnostics = self.q_side(x, q_residual, valid)
        if self.q_proj.rank:
            basis = span_basis(self.q_proj.u.detach()).to(delta.dtype)
            delta = delta - (delta @ basis) @ basis.T
        query = self.position(q_residual + delta, self.q_norm, self.nq, cos, sin)
        query = query * gate[:, None, :, None].to(query.dtype)
        key = self.position(k_residual, self.k_norm, self.nk, cos, sin)
        detail = self.attention(query, key, v)
        gamma = self.mix_logit.sigmoid().to(shared.dtype)
        merged = torch.lerp(shared, detail, gamma)
        return self.o_proj(merged.transpose(1, 2).flatten(2)), selected, diagnostics
