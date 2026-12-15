"""A0-compatible, equal-weight spectral attention without attention experts."""

import torch
from torch.nn import functional as F
from moe_baseline.model import Attention, DenseAlignedMoE, rotary

LAYERS = (4, 5, 6, 7)
RANKS = {"q": 16, "k": 14}
PARAMETERS = 507_988_992


class SpectralAttention(Attention):
    def __init__(self, original, basis):
        torch.nn.Module.__init__(self)
        self.c = original.c
        for name in ("q", "k", "v", "o", "qnorm", "knorm"):
            setattr(self, name, getattr(original, name))
        for name in RANKS:
            self.register_buffer(name + "_basis", basis[name], persistent=False)

    @staticmethod
    def partition(x, basis):
        with torch.autocast(x.device.type, enabled=False):
            x_float = x.float()
            common = (x_float @ basis) @ basis.T
            residual = x_float - common
        return common.to(x.dtype), residual.to(x.dtype)

    def heads(self, x, norm, count, positions):
        x = norm(x.unflatten(-1, (count, self.c.head_dim))).transpose(1, 2)
        return rotary(x, positions, self.c.rope_theta)

    def branches(self, x, positions, allowed):
        q = self.partition(self.q(x), self.q_basis)
        k = self.partition(self.k(x), self.k_basis)
        heads, kv = self.c.num_attention_heads, self.c.num_key_value_heads
        repeat = heads // kv
        v = self.v(x).unflatten(-1, (kv, self.c.head_dim)).transpose(1, 2)
        v = v.repeat_interleave(repeat, dim=1)
        return tuple(F.scaled_dot_product_attention(
            self.heads(q_part, self.qnorm, heads, positions),
            self.heads(k_part, self.knorm, kv, positions).repeat_interleave(repeat, dim=1),
            v, attn_mask=allowed, is_causal=allowed is None, dropout_p=0.0,
        ) for q_part, k_part in zip(q, k))

    def forward(self, x, positions, allowed):
        common, tail = self.branches(x, positions, allowed)
        return self.o(torch.lerp(common, tail, 0.5).transpose(1, 2).flatten(2))


def install_split(model: DenseAlignedMoE, bases):
    signature = [(n, id(p), p.shape) for n, p in model.named_parameters()]
    for index in LAYERS:
        model.blocks[index].attn = SpectralAttention(model.blocks[index].attn, bases[index])
    assert signature == [(n, id(p), p.shape) for n, p in model.named_parameters()]
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS
    return model


def fit_bases(weights):
    bases = {}
    energy = {}
    for index in LAYERS:
        bases[index], energy[index] = {}, {}
        for name, rank in RANKS.items():
            w = weights[f"blocks.{index}.attn.{name}.weight"].float()
            u, values, _ = torch.linalg.svd(w, full_matrices=False)
            bases[index][name] = u[:, :rank].contiguous()
            energy[index][name] = float(values[:rank].square().sum() / values.square().sum())
    return bases, energy
