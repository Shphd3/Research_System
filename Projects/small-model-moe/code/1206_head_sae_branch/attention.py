"""A0 head fade and the parameter-matched fourteen-head attention."""

from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from moe_baseline.model import Attention, DenseAlignedMoE, rotary
from common_scoring import expert_scores
from rankone import RankOneLinear, normalize_columns, span_basis

LAYERS = (4, 5, 6, 7)
RETIRED = {4: (4, 10), 5: (4, 13), 6: (0, 8), 7: (2, 7)}
BASE_PARAMETERS = 507_988_992
SIDE_PARAMETERS = 14_680_064
HEADS, KV_HEADS, WIDTH = 14, 8, 128
FEATURES, ACTIVE_FEATURES, EXPERTS, RANK = 1024, 2, 8, 20


def head_indices(layer):
    return [index for index in range(16) if index not in RETIRED[layer]]


def channel_indices(layer, device):
    return (torch.tensor(head_indices(layer), device=device)[:, None] * WIDTH
            + torch.arange(WIDTH, device=device)).flatten()


def attend(q, k, v, mask):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=mask is None, dropout_p=0.0
    )


class FadeAttention(Attention):
    def __init__(self, old, layer):
        nn.Module.__init__(self)
        self.c = old.c
        for name in ("q", "k", "v", "o", "qnorm", "knorm"):
            setattr(self, name, getattr(old, name))
        self.alpha = 1.0
        retired = torch.zeros(16, dtype=torch.bool, device=old.o.weight.device)
        retired[list(RETIRED[layer])] = True
        self.register_buffer("retired", retired, persistent=False)

    def forward(self, x, positions, allowed):
        if self.alpha == 1.0:
            return super().forward(x, positions, allowed)
        q = self.qnorm(self.q(x).unflatten(-1, (16, WIDTH))).transpose(1, 2)
        k = self.knorm(self.k(x).unflatten(-1, (KV_HEADS, WIDTH))).transpose(1, 2)
        v = self.v(x).unflatten(-1, (KV_HEADS, WIDTH)).transpose(1, 2)
        q, k = rotary(q, positions, self.c.rope_theta), rotary(k, positions, self.c.rope_theta)
        z = attend(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), allowed)
        z = z * torch.where(self.retired, self.alpha, 1.0).to(z)[None, :, None, None]
        return self.o(z.transpose(1, 2).flatten(2))


class SlottedRankOne(RankOneLinear):
    """Keep DDP parameter identities and storage sizes fixed as rank grows."""

    def __init__(self, weight, capacity):
        nn.Module.__init__(self)
        self.out_features, self.in_features = weight.shape
        self.capacity = capacity
        self.residual = nn.Parameter(weight.detach().clone())
        self.left = nn.Parameter(weight.new_zeros(self.out_features, capacity))
        self.right = nn.Parameter(weight.new_zeros(self.in_features, capacity))
        self.register_buffer("expert_scales", weight.new_zeros(capacity))
        self.register_buffer("tau", weight.new_tensor(float("nan")))
        self.register_buffer("active_rank", torch.zeros((), dtype=torch.long, device=weight.device))
        self.expert_scale_mode = "fixed_at_extraction"
        self.expert_mutual_orthogonality = False
        self.forward_mode = "factorized"
        self.bias = None
        self.qr_repairs = 0
        self._rank = 0
        self.register_load_state_dict_post_hook(self._sync_rank)

    def _sync_rank(self, *_):
        self._rank = int(self.active_rank.item())
        if not 0 <= self._rank <= self.capacity:
            raise ValueError("RankOne checkpoint rank exceeds reserved capacity.")

    @property
    def rank(self):
        return self._rank

    @property
    def max_rank(self):
        return self.capacity

    @property
    def u(self):
        return self.left[:, :self.rank]

    @property
    def v(self):
        return self.right[:, :self.rank]

    def scales(self):
        return self.expert_scales[:self.rank]

    def forward_split(self, x):
        common, residual = super().forward_split(x)
        # Keep fixed DDP leaves connected before the first extraction.
        if not self.rank and self.training:
            residual = residual + (self.left[0, 0] + self.right[0, 0]).to(residual) * 0
        return common, residual

    @torch.no_grad()
    def append(self, left, right, scale=None):
        if self.rank >= self.capacity:
            raise ValueError("No RankOne slots remain.")
        if self.rank:
            u, v = span_basis(self.u), span_basis(self.v)
            left = left - u @ (u.T @ left)
            right = right - v @ (v.T @ right)
        left = normalize_columns(left[:, None]).flatten()
        right = normalize_columns(right[:, None]).flatten()
        singular = left @ self.residual.float() @ right
        if not torch.isfinite(singular) or singular <= 0:
            raise FloatingPointError("Nonpositive RankOne scale.")
        self.residual.sub_(singular * torch.outer(left, right))
        self.left[:, self.rank].copy_(left)
        self.right[:, self.rank].copy_(right)
        self.expert_scales[self.rank].copy_(singular)
        self._rank += 1
        self.active_rank.fill_(self.rank)
        return self.left, self.right


class HeadSAE(nn.Module):
    def __init__(self, chunk_tokens=1024):
        super().__init__()
        self.encoder = nn.Parameter(torch.empty(HEADS, FEATURES, WIDTH))
        self.decoder = nn.Parameter(torch.empty(HEADS, FEATURES, WIDTH))
        nn.init.normal_(self.encoder, std=0.02)
        nn.init.normal_(self.decoder, std=0.02)
        self.chunk_tokens = chunk_tokens
        self.register_buffer("score_feature_weights", None, persistent=False)

    def _sparse(self, x):
        # Find the two winners with a dense, bounded workspace. Retain only the
        # selected products in the backward graph, as in ReLU followed by Top-k.
        with torch.no_grad():
            raw = torch.bmm(x, self.encoder.transpose(1, 2))
            values, indices = raw.relu().topk(ACTIVE_FEATURES, dim=-1)
        if not torch.is_grad_enabled():
            return values.float(), indices
        head = torch.arange(HEADS, device=x.device)[:, None, None]
        picked = self.encoder[head, indices]
        derivative = (picked.float() * x.float().unsqueeze(-2)).sum(-1)
        derivative = derivative * (values > 0)
        return values.float() + (derivative - derivative.detach()), indices

    def chunk(self, x, valid, reconstruct):
        values, indices = self._sparse(x)
        scores = expert_scores(values, indices, FEATURES, EXPERTS)
        gate, route = scores.softmax(-1).max(-1)
        if self.score_feature_weights is not None:
            # The already trained confidence still controls attention
            # sharpness and receives exactly its existing surrogate gradient.
            with torch.no_grad():
                adjusted = expert_scores(values, indices, FEATURES, EXPERTS, self.score_feature_weights)
                route = adjusted.softmax(-1).argmax(-1)
        error = values.new_zeros(())
        if reconstruct:
            head = torch.arange(HEADS, device=x.device)[:, None, None]
            dictionaries = F.normalize(self.decoder[head, indices].float(), dim=-1)
            pred = (dictionaries * values[..., None]).sum(-2)
            residual = (pred - x.float()).square().sum(-1)
            energy = x.float().square().sum(-1).clamp_min(1e-6 * WIDTH)
            error = ((residual / energy) * valid[None, :]).sum()
        return gate, route, error

    def forward(self, residual, valid=None):
        target = residual.detach().flatten(0, 1).transpose(0, 1)
        reconstruct = valid is not None
        mask = (valid.flatten() if reconstruct else
                torch.empty(0, device=residual.device, dtype=torch.bool))
        gates, routes, errors = [], [], []
        for start in range(0, target.shape[1], self.chunk_tokens):
            stop = start + self.chunk_tokens
            x, eligible = target[:, start:stop], mask[start:stop]
            if reconstruct and torch.is_grad_enabled():
                gate, route, error = checkpoint(
                    self.chunk, x, eligible, True, use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                gate, route, error = self.chunk(x, eligible, reconstruct)
            gates.append(gate)
            routes.append(route)
            errors.append(error)
        return torch.cat(gates, dim=1), torch.cat(routes, dim=1), torch.stack(errors).sum()


class QueryExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = nn.Parameter(torch.empty(EXPERTS, RANK, 1024))
        self.outputs = nn.Parameter(torch.empty(EXPERTS, HEADS, WIDTH, RANK))
        nn.init.normal_(self.inputs, std=0.02)
        # Small nonzero outputs let both low-rank factors receive task gradient.
        nn.init.normal_(self.outputs, std=0.002)

    def forward(self, x, route, dtype):
        flat = x.flatten(0, 1)
        n = flat.shape[0]
        rows, values = [], []
        for expert in range(EXPERTS):
            head, token = torch.where(route == expert)
            if not token.numel():
                continue
            unique, reverse = token.unique(return_inverse=True)
            latent = F.linear(flat[unique], self.inputs[expert])
            counts = torch.bincount(head, minlength=HEADS).tolist()
            start = 0
            for h, count in enumerate(counts):
                if count:
                    stop = start + count
                    values.append(F.linear(latent[reverse[start:stop]], self.outputs[expert, h]))
                    rows.append(h * n + token[start:stop])
                    start = stop
        result = torch.zeros(HEADS * n, WIDTH, device=x.device, dtype=dtype)
        result = result.index_copy(0, torch.cat(rows), torch.cat(values).to(dtype))
        return result.view(HEADS, n, WIDTH).transpose(0, 1).unflatten(0, x.shape[:2])


class HeadDetailAttention(nn.Module):
    def __init__(self, old, layer, chunk_tokens, copy_weights):
        super().__init__()
        self.c = old.c
        self.layer = layer
        selection = channel_indices(layer, old.q.weight.device)
        self.q = SlottedRankOne(old.q.weight.index_select(0, selection), 16)
        self.k = SlottedRankOne(old.k.weight, 14)
        self.v, self.qnorm, self.knorm = old.v, old.qnorm, old.knorm
        self.o = nn.Linear(HEADS * WIDTH, 1024, bias=False, device=old.o.weight.device)
        if copy_weights:
            with torch.no_grad():
                self.o.weight.copy_(old.o.weight.index_select(1, selection))
        self.register_buffer("kv_index", torch.tensor(
            [head // 2 for head in head_indices(layer)], device=old.o.weight.device,
        ), persistent=False)
        self.sae = HeadSAE(chunk_tokens).to(old.o.weight.device)
        self.experts = QueryExperts().to(old.o.weight.device)
        self.gamma = 0.0

    def positions(self, x, heads, norm, positions):
        return rotary(norm(x.unflatten(-1, (heads, WIDTH))).transpose(1, 2),
                      positions, self.c.rope_theta)

    def remove_common(self, correction):
        if not self.q.rank:
            return correction
        with torch.autocast(correction.device.type, enabled=False):
            columns = self.q.u.detach().float().unflatten(0, (HEADS, WIDTH))
            u, singular, _ = torch.linalg.svd(columns, full_matrices=False)
            keep = singular > singular[:, :1].clamp_min(1e-20) * 1e-6
            basis = u * keep[:, None, :]
            value = correction.float().flatten(0, 1).transpose(0, 1)
            projected = value - (value @ basis) @ basis.transpose(-1, -2)
        return projected.transpose(0, 1).unflatten(0, correction.shape[:2]).to(correction)

    def maps(self, x, positions, allowed, valid=None):
        qc, qr = self.q.forward_split(x)
        kc, kr = self.k.forward_split(x)
        v = self.v(x).unflatten(-1, (KV_HEADS, WIDTH)).transpose(1, 2)
        v = v.index_select(1, self.kv_index)
        q = self.positions(qc + qr, HEADS, self.qnorm, positions)
        k = self.positions(kc + kr, KV_HEADS, self.knorm, positions).index_select(1, self.kv_index)
        full = attend(q, k, v, allowed)
        gate = route = None
        reconstruction = full.new_zeros(())
        if self.gamma > 0 or valid is not None:
            gate, route, reconstruction = self.sae(qr.unflatten(-1, (HEADS, WIDTH)), valid)
        if self.gamma > 0:
            delta = self.remove_common(self.experts(x, route, qr.dtype))
            dq = self.positions(qr + delta.flatten(-2), HEADS, self.qnorm, positions)
            dq = dq * gate.view(HEADS, *x.shape[:2]).permute(1, 0, 2)[..., None].to(dq)
            dk = self.positions(kr, KV_HEADS, self.knorm, positions).index_select(1, self.kv_index)
            detail = attend(dq, dk, v, allowed)
            full = torch.lerp(full, detail, self.gamma)
        return self.o(full.transpose(1, 2).flatten(2)), reconstruction, gate, route

    def forward(self, x, positions, allowed):
        return self.maps(x, positions, allowed)[0]


@dataclass
class BranchOutput:
    lm_loss_sum: torch.Tensor
    lm_tokens: torch.Tensor
    reconstruction_sum: torch.Tensor
    routes: list


class BranchA0(DenseAlignedMoE):
    def fade(self):
        for layer in LAYERS:
            self.blocks[layer].attn = FadeAttention(self.blocks[layer].attn, layer)

    def compact(self, chunk_tokens):
        for layer in LAYERS:
            self.blocks[layer].attn = HeadDetailAttention(
                self.blocks[layer].attn, layer, chunk_tokens, copy_weights=True,
            )
        self.parameters_contract()

    def parameters_contract(self):
        parameter_count = sum(p.numel() for p in self.parameters())
        side = sum(p.numel() for name, p in self.named_parameters() if ".sae." in name)
        assert (parameter_count - side, side) == (BASE_PARAMETERS, SIDE_PARAMETERS)
        for layer in LAYERS:
            count = sum(p.numel() for name, p in self.blocks[layer].attn.named_parameters()
                        if not name.startswith("sae."))
            assert count == 6_291_712
        return parameter_count

    def set_alpha(self, alpha):
        for layer in LAYERS:
            self.blocks[layer].attn.alpha = alpha

    def set_gamma(self, gamma):
        for layer in LAYERS:
            self.blocks[layer].attn.gamma = gamma

    def forward(self, input_ids, target_ids=None, *, auxiliary=False, **kwargs):
        if not auxiliary:
            return super().forward(input_ids, target_ids=target_ids, **kwargs)
        valid = target_ids.ne(-100)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        hidden = self.embed(input_ids)
        error = hidden.new_zeros(())
        routes = []
        for layer, block in enumerate(self.blocks):
            if layer in LAYERS:
                normalized = block.norm1(hidden)
                calculate = partial(block.attn.maps, positions=positions, allowed=None, valid=valid)
                attention, rec, gate, route = checkpoint(
                    calculate, normalized, use_reentrant=False, preserve_rng_state=False,
                )
                hidden = hidden + attention
                hidden = hidden + block.moe(block.norm2(hidden), valid)
                error = error + rec
                routes.append((gate.detach(), route.detach()))
            else:
                hidden = block(hidden, positions, None, valid)
        ce, count = self._ce(self.norm(hidden), target_ids, valid)
        return BranchOutput(ce, count, error, routes)
