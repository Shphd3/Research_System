from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def _validate_int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _swiglu_hidden_dim(dim: int) -> int:
    """Intermediate FFN width: ceil(8 * dim / 3) rounded up to a multiple of 64."""
    raw = (8 * dim + 2) // 3
    return ((raw + 63) // 64) * 64


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, T, head_dim]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RMSNorm(nn.Module):
    """Pre-norm RMSNorm compatible with PyTorch 2.3/2.8 FP32 and BF16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms * self.weight.float()).to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):
    """Multi-head causal SDPA with RoPE and no dropout."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        c = cos.to(dtype=q.dtype)
        s = sin.to(dtype=q.dtype)
        q = _apply_rope(q, c, s)
        k = _apply_rope(k, c, s)

        if getattr(self, 'lookback', None) is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        else:
            lag = torch.arange(seq_len, device=x.device)
            lag = lag[:, None] - lag[None, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=(lag>=0)&(lag<=self.lookback), dropout_p=0.0)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.dim)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward layer with hidden dim round_up(8*dim/3, 64) and no dropout."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        hidden = _swiglu_hidden_dim(dim)
        self.hidden_dim = hidden
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_gate.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.w_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm causal attention + SwiGLU block."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, heads)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class LM(nn.Module):
    """Shared causal LM backbone with optional multi-head causal pointer experts.

    The entire shared backbone (tied embedding/output, Transformer blocks, final
    RMSNorm) is initialized first so models with different ``parts`` share
    identical initial backbone weights under the same RNG seed.
    """

    def __init__(
        self,
        vocab: int,
        dim: int = 256,
        layers: int = 4,
        heads: int = 4,
        span: int = 256,
        parts: int = 4,
        rank: int = 128,
    ) -> None:
        super().__init__()
        self.vocab = _validate_int("vocab", vocab, minimum=1)
        self.dim = _validate_int("dim", dim, minimum=1)
        self.layers = _validate_int("layers", layers, minimum=1)
        self.heads = _validate_int("heads", heads, minimum=1)
        self.span = _validate_int("span", span, minimum=1)
        self.parts = _validate_int("parts", parts, minimum=0)
        self.rank = _validate_int("rank", rank, minimum=1)

        if self.dim % self.heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by heads ({self.heads})")
        self.head_dim = self.dim // self.heads
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim (dim // heads = {self.head_dim}) must be even for RoPE"
            )
        if self.parts > 0 and self.rank % self.parts != 0:
            raise ValueError(f"rank ({self.rank}) must be divisible by parts ({self.parts})")

        # 1. Shared backbone and tied token embedding/output (constructed first for seed parity).
        self.tok_emb = nn.Embedding(self.vocab, self.dim)
        with torch.no_grad():
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(self.dim, self.heads) for _ in range(self.layers)]
        )
        self.norm = RMSNorm(self.dim)

        self.lm_head = nn.Linear(self.dim, self.vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Precomputed RoPE tables [1, 1, span, head_dim // 2].
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        pos = torch.arange(self.span, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

        # 2. Causal pointer experts and router (constructed last so parts=0/1/4 share backbone init).
        if self.parts > 0:
            self.part_dim = self.rank // self.parts
            self.mem_q = nn.Linear(self.dim, self.rank, bias=False)
            self.mem_k = nn.Linear(2 * self.dim, self.rank, bias=False)
            self.mem_slope = nn.Parameter(torch.zeros(self.parts))
            with torch.no_grad():
                nn.init.normal_(self.mem_q.weight, mean=0.0, std=0.02)
                nn.init.normal_(self.mem_k.weight, mean=0.0, std=0.02)
            # Allocate gate AFTER q,k init so changing the number of parts keeps q,k paired.
            self.route_head = nn.Linear(self.dim, self.parts + 1, bias=True)
            with torch.no_grad():
                nn.init.normal_(self.route_head.weight[:1], mean=0.0, std=0.02)
                nn.init.normal_(self.route_head.weight[1:], mean=0.0, std=0.02)
                self.route_head.bias.zero_()
                self.route_head.bias[0] = 2.0
        else:
            self.part_dim = 0

    def _validate_tokens(self, tokens: torch.Tensor, name: str) -> None:
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tokens).__name__}")
        if tokens.dtype != torch.long:
            raise TypeError(f"{name} must have dtype torch.long, got {tokens.dtype}")
        if tokens.ndim != 2:
            raise ValueError(f"{name} must be 2D [B, T], got shape {tuple(tokens.shape)}")
        if tokens.device != self.tok_emb.weight.device:
            raise ValueError(
                f"{name} device {tokens.device} does not match model device "
                f"{self.tok_emb.weight.device}"
            )
        if tokens.shape[1] > self.span:
            raise ValueError(
                f"{name} sequence length {tokens.shape[1]} exceeds span {self.span}"
            )
        if tokens.numel() > 0:
            min_v = int(tokens.min().item())
            max_v = int(tokens.max().item())
            if min_v < 0 or max_v >= self.vocab:
                raise ValueError(
                    f"{name} token IDs must be in [0, {self.vocab - 1}], got [{min_v}, {max_v}]"
                )

    def _validate_hidden(self, h: torch.Tensor) -> None:
        if not isinstance(h, torch.Tensor) or not h.is_floating_point():
            raise TypeError("h must be a floating-point torch.Tensor")
        if h.ndim != 3 or h.shape[2] != self.dim:
            raise ValueError(f"h must have shape [B, T, {self.dim}], got {tuple(h.shape)}")
        if h.device != self.tok_emb.weight.device:
            raise ValueError(
                f"h device {h.device} does not match model device {self.tok_emb.weight.device}"
            )
        if h.shape[1] > self.span:
            raise ValueError(f"h sequence length {h.shape[1]} exceeds span {self.span}")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode token IDs x [B, T] into final normalized hidden states h [B, T, D]."""
        self._validate_tokens(x, "x")
        bsz, seq_len = x.shape
        h = self.tok_emb(x)
        if bsz == 0 or seq_len == 0:
            return self.norm(h)
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        for block in self.blocks:
            h = block(h, cos, sin)
        return self.norm(h)

    def common(self, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Single tied-vocab projection returning float32 log p_common(y) [B, T]."""
        self._validate_hidden(h)
        self._validate_tokens(y, "y")
        if y.shape != h.shape[:2]:
            raise ValueError(
                f"y shape {tuple(y.shape)} must match h batch/time shape {tuple(h.shape[:2])}"
            )
        bsz, seq_len = y.shape
        logits = self.lm_head(h).float()
        if bsz == 0 or seq_len == 0:
            return logits[..., 0]
        nll = F.cross_entropy(
            logits.reshape(-1, self.vocab),
            y.reshape(-1),
            reduction="none",
        )
        return (-nll).reshape(bsz, seq_len)

    def memory(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute causal pointer scores [B, E, T, T] and raw route logits [B, T, E+1]."""
        if self.parts == 0:
            raise RuntimeError("memory() is unavailable when parts=0")
        self._validate_hidden(h)
        bsz, seq_len, _ = h.shape

        route = self.route_head(h)
        if bsz == 0 or seq_len == 0:
            empty_scores = torch.empty(
                (bsz, self.parts, seq_len, seq_len),
                dtype=torch.float32,
                device=h.device,
            )
            return empty_scores, route

        zero_pad = torch.zeros((bsz, 1, self.dim), dtype=h.dtype, device=h.device)
        h_prev = torch.cat([zero_pad, h[:, :-1, :]], dim=1)
        k_in = torch.cat([h, h_prev], dim=-1)  # [B, T, 2D]

        q = self.mem_q(h).reshape(bsz, seq_len, self.parts, self.part_dim).transpose(1, 2)
        k = self.mem_k(k_in).reshape(bsz, seq_len, self.parts, self.part_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.part_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale  # [B, E, T, T]

        pos = torch.arange(seq_len, device=h.device)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0).float()
        log_dist = torch.log1p(dist)
        scores = scores - self.mem_slope.float()[None, :, None, None] * log_dist[None, None, :, :]

        # Strict upper triangle (j > t) is masked to -inf; diagonal (j == t) remains visible.
        strict_upper = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=h.device),
            diagonal=1,
        )
        scores = scores.masked_fill(strict_upper[None, None, :, :], float("-inf"))
        return scores, route

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        h = self.encode(x)
        base_logp = self.common(h, y)
        if self.parts == 0:
            return h, base_logp, None, None
        scores, route = self.memory(h)
        return h, base_logp, scores, route


def pointer_logp(
    scores: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Aggregate causal pointer mass over all visible j <= t where x_j == y_t.

    Args:
        scores: Unnormalized pointer scores [B, E, T, T] with strict upper triangle -inf.
        x: Source token IDs [B, T] (long).
        y: Target token IDs [B, T] (long).

    Returns:
        Float32 log probabilities [B, T, E]; -inf when no visible position matches
        with NaN-free gradients when mixed with the common path.
    """
    if not isinstance(scores, torch.Tensor) or not scores.is_floating_point():
        raise TypeError("scores must be a floating-point torch.Tensor")
    if scores.ndim != 4 or scores.shape[2] != scores.shape[3]:
        raise ValueError(f"scores must have shape [B, E, T, T], got {tuple(scores.shape)}")
    bsz, parts, seq_len, _ = scores.shape

    for tensor, name in ((x, "x"), (y, "y")):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.long:
            raise TypeError(f"{name} must be a torch.long tensor")
        if tensor.shape != (bsz, seq_len):
            raise ValueError(
                f"{name} must have shape {(bsz, seq_len)}, got {tuple(tensor.shape)}"
            )
        if tensor.device != scores.device:
            raise ValueError(f"{name} device {tensor.device} does not match scores device")

    if bsz == 0 or seq_len == 0 or parts == 0:
        return torch.empty((bsz, seq_len, parts), dtype=torch.float32, device=scores.device)

    scores_f = scores.float()
    log_attn = F.log_softmax(scores_f, dim=-1)  # [B, E, T, T]

    # Visible match mask [B, E, T, T] without ever forming [B, T, T, vocab].
    tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=scores.device))
    match = ((x[:, None, :] == y[:, :, None]) & tril).unsqueeze(1) & torch.isfinite(log_attn)
    has_match = match.any(dim=-1)  # [B, E, T]

    # Insert a finite dummy 0.0 at j=0 for no-match rows so logsumexp backward never sees all -inf,
    # then swap no-match outputs to detached -inf via torch.where so zero upstream grad stays 0.
    neg_inf = torch.full_like(log_attn, float("-inf"))
    j0_dummy = torch.zeros_like(match)
    j0_dummy[..., 0] = ~has_match
    fallback = torch.where(j0_dummy, torch.zeros_like(log_attn), neg_inf)
    safe_log_attn = torch.where(match, log_attn, fallback)
    valid_logp = torch.logsumexp(safe_log_attn, dim=-1)  # [B, E, T], all finite

    out = torch.where(has_match, valid_logp, torch.full_like(valid_logp, float("-inf")))
    return out.transpose(1, 2).contiguous()  # [B, T, E] float32
