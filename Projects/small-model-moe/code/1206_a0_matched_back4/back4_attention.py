"""A0-count-matched back-four dual attention prototype."""
import torch
from torch import nn
from torch.nn import functional as F

TARGET_LAYERS = (4, 5, 6, 7)
QUERY_HEADS = 14
KV_HEADS = 7
COMMON_SLOTS = 16
FEATURES = 2944
SAE_RANK = 112
FEATURE_TOP_K = 32
LEAVES = 4
LEAF_RANK = 16
DETAIL_MIX = 0.1
RECONSTRUCTION_WEIGHT = 0.01


class SlottedProjection(nn.Module):
    """Reserve trainable Common factors up front; activate without adding weights."""

    def __init__(self, weight):
        super().__init__()
        self.residual = nn.Parameter(weight.detach().clone())
        self.left = nn.Parameter(weight.new_zeros((weight.size(0), COMMON_SLOTS)))
        self.right = nn.Parameter(weight.new_zeros((weight.size(1), COMMON_SLOTS)))
        self.register_buffer("scales", weight.new_zeros(COMMON_SLOTS))
        self.register_buffer("active_slots", torch.zeros((), device=weight.device, dtype=torch.long))
        self.rank = 0
        self.register_load_state_dict_post_hook(self.sync_rank)

    def sync_rank(self, module, incompatible_keys):
        self.rank = int(self.active_slots)
        if not 0 <= self.rank <= COMMON_SLOTS:
            raise ValueError("Checkpoint contains an invalid number of Common slots.")

    def forward(self, x):
        residual = F.linear(x, self.residual)
        if not self.rank:
            return torch.zeros_like(residual), residual
        gain = self.scales[:self.rank]
        coefficients = F.linear(x, self.right[:, :self.rank].T) * gain.to(residual)
        common = F.linear(coefficients, self.left[:, :self.rank])
        return common, residual

    @torch.no_grad()
    def extract(self, left, right):
        if self.rank >= COMMON_SLOTS:
            raise ValueError("Common slot capacity exhausted.")
        if self.rank:
            u = torch.linalg.qr(self.left[:, :self.rank].float(), mode="reduced").Q
            v = torch.linalg.qr(self.right[:, :self.rank].float(), mode="reduced").Q
            left = left - u @ (u.T @ left)
            right = right - v @ (v.T @ right)
        if left.norm() < 1e-8 or right.norm() < 1e-8:
            raise ValueError("Extraction requires a direction outside the occupied Common span.")
        left = F.normalize(left, dim=0)
        right = F.normalize(right, dim=0)
        scale = left @ self.residual.float() @ right
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError("Extraction requires a positive finite scale.")
        self.residual.sub_(torch.outer(left, right) * scale)
        self.left[:, self.rank].copy_(left)
        self.right[:, self.rank].copy_(right)
        self.scales[self.rank].copy_(scale)
        self.rank += 1
        self.active_slots.fill_(self.rank)

    def orthogonal_correction(self, delta):
        if not self.rank:
            return delta
        with torch.autocast(device_type=delta.device.type, enabled=False):
            u = torch.linalg.qr(self.left[:, :self.rank].detach().float(), mode="reduced").Q
        u = u.to(delta)
        return delta - (delta @ u) @ u.T


class TiedQueryRouter(nn.Module):
    def __init__(self, hidden, q_width):
        super().__init__()
        self.reduce = nn.Linear(q_width, SAE_RANK, bias=False)
        self.expand = nn.Linear(SAE_RANK, FEATURES, bias=False)
        self.leaves = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, LEAF_RANK, bias=False),
                          nn.Linear(LEAF_RANK, q_width, bias=False))
            for _ in range(LEAVES)
        )

    def reconstruct(self, z):
        a, b = self.reduce.weight, self.expand.weight
        with torch.autocast(device_type=z.device.type, enabled=False):
            af, bf = a.float(), b.float()
            gram = af @ af.T
            norm = ((bf @ gram) * bf).sum(-1).clamp_min(1e-12).sqrt()
            return F.linear(F.linear(z.float() / norm, bf.T), af.T)

    def forward(self, hidden, residual, valid=None):
        target = residual.detach()
        values, indices = self.expand(self.reduce(target)).relu().topk(FEATURE_TOP_K, dim=-1)
        scores = values.new_zeros((*values.shape[:-1], LEAVES), dtype=torch.float32)
        scores.scatter_add_(-1, indices // (FEATURES // LEAVES), values.float().square())
        gate, route = scores.softmax(-1).max(-1)
        x = hidden.flatten(0, 1)
        delta = residual.new_zeros((x.size(0), residual.size(-1)))
        for expert_id, expert in enumerate(self.leaves):
            rows = (route.flatten() == expert_id).nonzero().flatten()
            delta.index_add_(0, rows, expert(x.index_select(0, rows)).to(delta))
        reconstruction = None
        if valid is not None:
            z = values.new_zeros((*values.shape[:-1], FEATURES)).scatter_(-1, indices, values)
            pred = self.reconstruct(z)
            err = (pred - target.float()).square().sum(-1)
            energy = target.float().square().sum(-1).clamp_min(1e-6)
            reconstruction = ((err / energy) * valid).sum() / valid.sum().clamp_min(1)
        return delta.view_as(residual), gate, route, reconstruction


class BackFourAttention(nn.Module):
    def __init__(self, old, rotary):
        super().__init__()
        c = old.c
        if (c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim) != (1024, 16, 8, 128):
            raise ValueError("The exact parameter contract requires A0 dimensions.")
        self.head_dim = c.head_dim
        self.theta = c.rope_theta
        self.rotary = rotary
        q_width, kv_width = QUERY_HEADS * self.head_dim, KV_HEADS * self.head_dim
        self.q = SlottedProjection(old.q.weight[:q_width])
        self.k = SlottedProjection(old.k.weight[:kv_width])
        self.v = nn.Linear(c.hidden_size, kv_width, bias=False, device=old.v.weight.device, dtype=old.v.weight.dtype)
        self.o = nn.Linear(q_width, c.hidden_size, bias=False, device=old.o.weight.device, dtype=old.o.weight.dtype)
        with torch.no_grad():
            self.v.weight.copy_(old.v.weight[:kv_width])
            self.o.weight.copy_(old.o.weight[:, :q_width])
        self.qnorm = old.qnorm
        self.knorm = old.knorm
        self.router = TiedQueryRouter(c.hidden_size, q_width).to(old.q.weight)
        self.heads = (QUERY_HEADS, KV_HEADS)

    def positional(self, x, norm, heads, positions):
        x = norm(x.unflatten(-1, (heads, self.head_dim))).transpose(1, 2)
        return self.rotary(x, positions, self.theta)

    def project(self, x, positions, allowed, valid=None):
        qc, qr = self.q(x)
        kc, kr = self.k(x)
        v = self.v(x).unflatten(-1, (KV_HEADS, self.head_dim)).transpose(1, 2).repeat_interleave(2, 1)
        q_full = self.positional(qc + qr, self.qnorm, QUERY_HEADS, positions)
        k_full = self.positional(kc + kr, self.knorm, KV_HEADS, positions).repeat_interleave(2, 1)
        delta, gate, route, reconstruction = self.router(x, qr, valid)
        q_detail = self.positional(qr + self.q.orthogonal_correction(delta), self.qnorm, QUERY_HEADS, positions)
        q_detail = q_detail * gate[:, None, :, None].to(q_detail)
        k_detail = self.positional(kr, self.knorm, KV_HEADS, positions).repeat_interleave(2, 1)
        full = F.scaled_dot_product_attention(q_full, k_full, v, attn_mask=allowed, is_causal=allowed is None)
        detail = F.scaled_dot_product_attention(q_detail, k_detail, v, attn_mask=allowed, is_causal=allowed is None)
        output = self.o(torch.lerp(full, detail, DETAIL_MIX).transpose(1, 2).flatten(2))
        return output, route, reconstruction

    def forward(self, x, positions, allowed):
        return self.project(x, positions, allowed)[0]


def install(model, rotary):
    if len(model.blocks) != 8:
        raise ValueError("Expected eight A0 blocks.")
    for layer in TARGET_LAYERS:
        block = model.blocks[layer]
        block.attn = BackFourAttention(block.attn, rotary)
    return model


def objective(next_token_loss, layer_reconstructions):
    return next_token_loss + RECONSTRUCTION_WEIGHT * torch.stack(layer_reconstructions).mean()
