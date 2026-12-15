"""Minimal Qwen3-0.6B architecture for the four-way rank-one ablation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Qwen3Config:
    vocab_size: int = 151936
    max_seq_len: int = 2048
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    initializer_range: float = 0.02
    attention_dropout: float = 0.0
    head_type: str = "dot"
    cosine_eps: float = 1e-8
    alpha_init: float = 32.0

    def validate(self) -> None:
        if self.head_type not in {"dot", "cosine"}:
            raise ValueError("head_type must be dot or cosine")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(dtype)


def _rope(length: int, dim: int, theta: float, device: torch.device, dtype: torch.dtype):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    phase = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    phase = torch.cat((phase, phase), dim=-1)
    return phase.cos().to(dtype), phase.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.cfg = cfg
        q_width = cfg.num_attention_heads * cfg.head_dim
        kv_width = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, q_width, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.o_proj = nn.Linear(q_width, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.cfg.num_attention_heads, self.cfg.head_dim)
        k = self.k_proj(x).view(batch, length, self.cfg.num_key_value_heads, self.cfg.head_dim)
        v = self.v_proj(x).view(batch, length, self.cfg.num_key_value_heads, self.cfg.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos4, sin4 = cos[None, None], sin[None, None]
        q = q * cos4 + _rotate_half(q) * sin4
        k = k * cos4 + _rotate_half(k) * sin4
        dropout = self.cfg.attention_dropout if self.training else 0.0
        try:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True, enable_gqa=True)
        except TypeError:
            repeats = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
            y = F.scaled_dot_product_attention(
                q, k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1),
                dropout_p=dropout, is_causal=True,
            )
        y = y.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3LM(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.head_type == "cosine":
            self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg.alpha_init), dtype=torch.float32))
        else:
            self.register_parameter("log_alpha", None)
        self.apply(self._initialize)

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, self.cfg.initializer_range)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight

    def hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError("input exceeds max_seq_len")
        x = self.embed_tokens(input_ids)
        cos, sin = _rope(input_ids.shape[1], self.cfg.head_dim, self.cfg.rope_theta, x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)

    def output_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.cfg.head_type == "dot":
            return F.linear(hidden, self.lm_head_weight)
        h32 = hidden.float()
        e32 = self.lm_head_weight.float()
        h_unit = h32 * h32.norm(dim=-1, keepdim=True).clamp_min(self.cfg.cosine_eps).reciprocal()
        e_unit = e32 * e32.norm(dim=-1, keepdim=True).clamp_min(self.cfg.cosine_eps).reciprocal()
        # Keep norm gradients, then use the active autocast dtype for the vocabulary GEMM.
        compute_dtype = hidden.dtype
        similarity = F.linear(h_unit.to(compute_dtype), e_unit.to(compute_dtype))
        return similarity * self.log_alpha.float().exp().to(compute_dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.output_logits(self.hidden_states(input_ids))

