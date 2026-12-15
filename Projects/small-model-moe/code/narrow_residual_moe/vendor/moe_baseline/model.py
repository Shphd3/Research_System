"""Dense-aligned causal LM with independent top-2 SwiGLU experts.

Attention, RMSNorm, rotary positions and already-shifted chunked CE are adapted
from the frozen Dense source:
20261003_sharing_routing/vendor/models/dense_33b/dense_sae/model/modeling_qwen3_sae.py.
No pretrained checkpoint is read by this module. Load statistics are collected
only between explicit optimizer-boundary begin/end calls, never during backward
recomputation. There is no balancing loss or capacity truncation.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class MoeConfig:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 1536
    num_hidden_layers: int = 8
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 2048
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    num_experts: int = 8
    num_experts_per_tok: int = 2
    load_bias_update_rate: float = 0.001
    ce_chunk_tokens: int = 128
    checkpoint_ce: bool = True
    gradient_checkpointing: bool = False

    def __post_init__(self):
        for name in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "head_dim",
                     "max_position_embeddings", "num_experts", "num_experts_per_tok", "ce_chunk_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Query heads must be divisible by KV heads")
        if self.head_dim % 2 or self.num_experts_per_tok > self.num_experts:
            raise ValueError("Invalid head dimension or selected expert count")
        if self.rope_theta <= 0 or self.rms_norm_eps <= 0 or self.load_bias_update_rate < 0:
            raise ValueError("Invalid rotary/normalization/load-bias setting")

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(cls, obj):
        unknown = set(obj) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown model configuration keys: {sorted(unknown)}")
        return cls(**obj)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def rotary(x, position_ids, theta):
    dim = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
    phase = position_ids.float().unsqueeze(-1) * inv
    phase = torch.cat((phase, phase), dim=-1).unsqueeze(1)
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        qdim, kdim = c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim
        self.q = nn.Linear(c.hidden_size, qdim, bias=False)
        self.k = nn.Linear(c.hidden_size, kdim, bias=False)
        self.v = nn.Linear(c.hidden_size, kdim, bias=False)
        self.o = nn.Linear(qdim, c.hidden_size, bias=False)
        self.qnorm = RMSNorm(c.head_dim, c.rms_norm_eps)
        self.knorm = RMSNorm(c.head_dim, c.rms_norm_eps)

    def forward(self, x, positions, allowed):
        b, s, _ = x.shape
        c = self.c
        q = self.qnorm(self.q(x).view(b, s, c.num_attention_heads, c.head_dim)).transpose(1, 2)
        k = self.knorm(self.k(x).view(b, s, c.num_key_value_heads, c.head_dim)).transpose(1, 2)
        v = self.v(x).view(b, s, c.num_key_value_heads, c.head_dim).transpose(1, 2)
        q, k = rotary(q, positions, c.rope_theta), rotary(k, positions, c.rope_theta)
        repeat = c.num_attention_heads // c.num_key_value_heads
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                                         is_causal=allowed is None, dropout_p=0.0)
        return self.o(y.transpose(1, 2).contiguous().view(b, s, -1))


class Expert(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SparseMoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.num_experts = c.num_experts
        self.top_k = c.num_experts_per_tok
        self.router = nn.Linear(c.hidden_size, c.num_experts, bias=False)
        self.experts = nn.ModuleList(Expert(c) for _ in range(c.num_experts))
        self.register_buffer("load_bias", torch.zeros(c.num_experts, dtype=torch.float32))
        self.register_buffer("load_bias_updates", torch.zeros((), dtype=torch.long))
        # Runtime accumulators are intentionally absent from completed-boundary
        # checkpoints: they are empty at every legal save point.
        self.register_buffer("_counts", torch.zeros(c.num_experts, dtype=torch.long), persistent=False)
        self.register_buffer("_tokens", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_prob_sum", torch.zeros(c.num_experts, dtype=torch.float64), persistent=False)
        self.register_buffer("_entropy_sum", torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer("_topk_mass_sum", torch.zeros((), dtype=torch.float64), persistent=False)
        self._collect_load = False
        self._recomputing = False
        self._step_bias = None

    def begin_load_step(self):
        if not self.training or self._collect_load:
            raise RuntimeError("Load collection requires a fresh training optimizer step")
        self._counts.zero_()
        self._tokens.zero_()
        self._prob_sum.zero_()
        self._entropy_sum.zero_()
        self._topk_mass_sum.zero_()
        self._step_bias = self.load_bias.detach().clone()
        self._collect_load = True

    @contextmanager
    def recompute_context(self):
        previous = self._recomputing
        self._recomputing = True
        try:
            yield
        finally:
            self._recomputing = previous

    @torch.no_grad()
    def end_load_step(self, update_rate, process_group=None):
        if not self.training or not self._collect_load:
            raise RuntimeError("No active optimizer-step load collection")
        if not torch.equal(self.load_bias, self._step_bias):
            raise RuntimeError("Load bias changed within an optimizer step")
        # Each microbatch contributes exactly once on its rank. DP global
        # statistics are reduced once here, after the complete optimizer step.
        if dist.is_available() and dist.is_initialized():
            for value in (self._counts, self._tokens, self._prob_sum,
                          self._entropy_sum, self._topk_mass_sum):
                dist.all_reduce(value, group=process_group)
        tokens = int(self._tokens.item())
        counts = self._counts.detach().cpu()
        if tokens <= 0 or int(counts.sum()) != tokens * self.top_k:
            raise RuntimeError("Invalid load counts or missing/dropped token assignments")
        target = tokens * self.top_k / self.num_experts
        bias_used = self._step_bias.detach().cpu().tolist()
        self.load_bias.add_(float(update_rate) * torch.sign(target - self._counts.float()))
        self.load_bias_updates.add_(1)
        if not torch.isfinite(self.load_bias).all():
            raise FloatingPointError("Nonfinite load bias")
        metrics = dict(valid_tokens=tokens, assignments=int(counts.sum()),
                       expert_counts=counts.tolist(), target_assignments_per_expert=target,
                       load_fraction=(counts.double() / (tokens * self.top_k)).tolist(),
                       token_receipt_fraction=(counts.double() / tokens).tolist(),
                       raw_probability_mean=(self._prob_sum / tokens).cpu().tolist(),
                       routing_entropy=float((self._entropy_sum / tokens).item()),
                       selected_raw_probability_mass=float((self._topk_mass_sum / tokens).item()),
                       bias_used=bias_used, bias_next=self.load_bias.detach().cpu().tolist(),
                       bias_min=float(self.load_bias.min().item()),
                       bias_max=float(self.load_bias.max().item()),
                       bias_updates=int(self.load_bias_updates.item()), dropped_assignments=0)
        self._collect_load = False
        self._step_bias = None
        return metrics

    def route(self, flat_hidden):
        probabilities = F.softmax(self.router(flat_hidden).float(), dim=-1)
        selected = torch.topk(probabilities + self.load_bias, self.top_k, dim=-1).indices
        raw_selected = probabilities.gather(-1, selected)
        gates = raw_selected / raw_selected.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        return probabilities, selected, gates

    def forward(self, x, valid_mask):
        if valid_mask.shape != x.shape[:-1]:
            raise ValueError("Load mask must match token dimensions")
        flat = x.reshape(-1, x.shape[-1])
        probabilities, selected, gates = self.route(flat)
        output = torch.zeros_like(flat)
        # Execute every selected assignment, including padded positions. The
        # valid mask affects statistics/supervision only, not the architecture.
        anchor = None
        for e, expert in enumerate(self.experts):
            token_indices, slots = torch.where(selected == e)
            if token_indices.numel():
                value = expert(flat[token_indices])
                weighted = value * gates[token_indices, slots, None].to(value.dtype)
                output.index_add_(0, token_indices, weighted.to(output.dtype))
            else:
                # Keep all DDP parameter hooks defined for a locally unused
                # expert; its mathematical gradient is zero.
                zero = sum(p.reshape(-1)[0] * 0.0 for p in expert.parameters())
                anchor = zero if anchor is None else anchor + zero
        if anchor is not None:
            output = output + anchor.to(output.dtype)
        if self.training and self._collect_load and not self._recomputing:
            with torch.no_grad():
                mask = valid_mask.reshape(-1).bool()
                chosen = selected.detach()[mask]
                probs = probabilities.detach()[mask]
                self._counts.add_(torch.bincount(chosen.reshape(-1), minlength=self.num_experts))
                self._tokens.add_(mask.sum())
                self._prob_sum.add_(probs.double().sum(0))
                self._entropy_sum.add_(-(probs.double() * probs.double().clamp_min(1e-30).log()).sum())
                self._topk_mass_sum.add_(probs.gather(-1, chosen).double().sum())
        return output.reshape_as(x)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.norm2 = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.attn = Attention(c)
        self.moe = SparseMoE(c)

    def forward(self, x, positions, allowed, valid_mask):
        residual = x + self.attn(self.norm1(x), positions, allowed)
        return residual + self.moe(self.norm2(residual), valid_mask)


@dataclass
class ModelOutput:
    lm_loss_sum: torch.Tensor | None
    lm_tokens: torch.Tensor
    logits: torch.Tensor | None


class DenseAlignedMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config if isinstance(config, MoeConfig) else MoeConfig.from_dict(config)
        c = self.config
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = None if c.tie_word_embeddings else nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        self.apply(self._init)

    def _init(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0, std=self.config.initializer_range)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    @property
    def output_weight(self):
        return self.embed.weight if self.lm_head is None else self.lm_head.weight

    def parameter_counts(self):
        experts = sum(p.numel() for b in self.blocks for p in b.moe.experts.parameters())
        router = sum(p.numel() for b in self.blocks for p in b.moe.router.parameters())
        total = sum(p.numel() for p in self.parameters())
        return dict(shared=total - experts - router, experts=experts, router=router, total=total)

    def begin_load_step(self):
        for b in self.blocks:
            b.moe.begin_load_step()

    def end_load_step(self, update_rate=None, process_group=None):
        rate = self.config.load_bias_update_rate if update_rate is None else update_rate
        return {f"layer_{i}": b.moe.end_load_step(rate, process_group)
                for i, b in enumerate(self.blocks)}

    def forward_features(self, input_ids, attention_mask=None, segment_ids=None, load_mask=None):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be int64 [batch, sequence]")
        _, s = input_ids.shape
        if s > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds configured context")
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if valid.shape != input_ids.shape:
            raise ValueError("attention_mask has wrong shape")
        if load_mask is None:
            load_mask = valid
        if load_mask.shape != input_ids.shape:
            raise ValueError("load mask has wrong shape")
        positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
        allowed = None
        if attention_mask is not None or segment_ids is not None:
            allowed = torch.ones(s, s, device=input_ids.device, dtype=torch.bool).tril()[None, None]
            allowed = allowed & valid[:, None, None, :]
            if segment_ids is not None:
                if segment_ids.shape != input_ids.shape:
                    raise ValueError("segment_ids has wrong shape")
                allowed = allowed & (segment_ids[:, None, :, None] == segment_ids[:, None, None, :])
        x = self.embed(input_ids)
        for index, block in enumerate(self.blocks):
            # Retain Dense's last-block no-checkpoint convention. Recomputations
            # use the same frozen bias but cannot count assignments twice.
            if self.config.gradient_checkpointing and self.training and index < len(self.blocks) - 1:
                x = checkpoint(block, x, positions, allowed, load_mask, use_reentrant=False,
                               context_fn=lambda b=block: (nullcontext(), b.moe.recompute_context()))
            else:
                x = block(x, positions, allowed, load_mask)
        return x, self.norm(x)

    def _ce(self, h, target_ids, valid, target_mask=None):
        """BinaryTokenDataset targets are already shifted; do not shift again."""
        if target_ids.shape != valid.shape:
            raise ValueError("aligned target_ids must match input_ids")
        ok = valid & (target_ids != -100)
        if target_mask is not None:
            if target_mask.shape != valid.shape:
                raise ValueError("target_mask shape mismatch")
            ok = ok & target_mask.bool()
        x, y = h[ok], target_ids[ok]
        total = h.sum() * 0.0

        def chunk_loss(a, w, target):
            return F.cross_entropy(F.linear(a, w).float(), target, reduction="sum")

        for start in range(0, len(y), self.config.ce_chunk_tokens):
            a, t = x[start:start + self.config.ce_chunk_tokens], y[start:start + self.config.ce_chunk_tokens]
            if self.config.checkpoint_ce and self.training and torch.is_grad_enabled():
                loss = checkpoint(chunk_loss, a, self.output_weight, t, use_reentrant=False)
            else:
                loss = chunk_loss(a, self.output_weight, t)
            total = total + loss
        return total, ok.sum()

    def forward(self, input_ids, attention_mask=None, target_ids=None, target_mask=None,
                return_logits=False, segment_ids=None):
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        load_mask = valid if target_ids is None else valid & target_ids.ne(-100)
        if target_mask is not None:
            load_mask = load_mask & target_mask.bool()
        _, h = self.forward_features(input_ids, attention_mask, segment_ids, load_mask)
        zero = torch.zeros((), device=input_ids.device, dtype=torch.long)
        loss, count = (None, zero) if target_ids is None else self._ce(h, target_ids, valid, target_mask)
        logits = F.linear(h, self.output_weight) if return_logits else None
        return ModelOutput(loss, count, logits)
