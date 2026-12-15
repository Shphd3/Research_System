"""Minimal Qwen3-0.6B architecture for the four-way rank-one ablation."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from split_experts import HierQOExperts, cache_metrics, position_metrics, router_metrics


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
    split_attention: dict = field(default_factory=dict)
    shared_kv_pool: dict = field(default_factory=dict)
    hier_qo_experts: dict = field(default_factory=dict)
    a0_moe: dict = field(default_factory=dict)
    spectral_monitor: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.head_type not in {"dot", "cosine"}:
            raise ValueError("head_type must be dot or cosine")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even")
        for feature in (self.split_attention, self.hier_qo_experts):
            if feature.get("enabled"):
                targets = feature.get("target_layers", list(range(self.num_hidden_layers)))
                if not targets or len(set(targets)) != len(targets) or any(
                    not isinstance(i, int) or not 0 <= i < self.num_hidden_layers for i in targets
                ):
                    raise ValueError("target_layers must be unique, valid zero-based layer indices")
        if self.shared_kv_pool.get("enabled"):
            last = self.shared_kv_pool.get("producer_last_layer", self.num_hidden_layers // 2 - 1)
            if not isinstance(last, int) or not 0 <= last < self.num_hidden_layers - 1:
                raise ValueError("the shared pool needs a producer and at least one consumer")
        if self.hier_qo_experts.get("enabled") and self.hier_qo_experts.get("router_mode") == "readout_only":
            if self.split_attention.get("enabled") or self.shared_kv_pool.get("enabled"):
                raise ValueError("readout_only uses the fixed, original attention backbone")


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


def target_layers(feature, count):
    return set(feature.get("target_layers", range(count))) if feature.get("enabled") else set()


class Qwen3Attention(GroupedQueryAttention):
    """Opt-in paths around the source model's unchanged GQA implementation."""

    def configure(self, layer_id, producer, split_layers, expert_layers):
        self.layer_id = layer_id
        self.producer = producer
        self.consumer = producer is not None and layer_id > producer
        self.is_producer = layer_id == producer
        self.split = layer_id in split_layers
        self.produce_split = self.is_producer and any(i > layer_id for i in split_layers)
        self.produce_base = self.is_producer and any(
            i not in split_layers or self.cfg.split_attention.get("fusion", "direct") == "smooth_gate"
            for i in range(layer_id + 1, self.cfg.num_hidden_layers)
        )
        if self.consumer:
            del self.k_proj, self.v_proj, self.k_norm
        self.fusion = self.cfg.split_attention.get("fusion", "direct")
        if self.split and self.fusion not in {"direct", "smooth_gate"}:
            raise ValueError("split fusion must be direct or smooth_gate")
        if self.split and self.fusion == "smooth_gate":
            shape = (self.cfg.num_attention_heads,) if self.cfg.split_attention.get("per_head_gate") else ()
            self.gamma = nn.Parameter(torch.full(shape, float(self.cfg.split_attention.get("gamma_init", 0.0))))
        if self.split:
            alpha = float(self.cfg.split_attention.get("alpha_res", 1.0))
            if self.cfg.split_attention.get("learnable_alpha_res", False):
                self.alpha_res = nn.Parameter(torch.tensor(alpha))
            else:
                self.alpha_res = alpha
        if self.split or self.produce_split:
            scale = float(self.cfg.split_attention.get("residual_input_scale", 1.0))
            if scale <= 0:
                raise ValueError("residual_input_scale must be positive")
            self.input_scale = scale
            if self.cfg.split_attention.get("learnable_input_scale", False):
                self.log_input_scale = nn.Parameter(torch.tensor(math.log(scale)))
        self.experts = None
        if layer_id in expert_layers and self.cfg.hier_qo_experts.get("router_mode") != "readout_only":
            self.experts = HierQOExperts(self.cfg.hidden_size, self.cfg.num_attention_heads * self.cfg.head_dim,
                                         self.cfg.hier_qo_experts)

    def scale_input(self, x):
        if hasattr(self, "log_input_scale"):
            return x * self.log_input_scale.exp().to(x.dtype)
        return x if self.input_scale == 1.0 else x * self.input_scale

    def heads(self, x, count):
        return x.reshape(x.shape[0], x.shape[1], count, self.cfg.head_dim).transpose(1, 2)

    def positioned(self, x, norm, count, cos, sin):
        x = norm(self.heads(x, count))
        return x * cos[None, None] + _rotate_half(x) * sin[None, None]

    def make_kv(self, x, cos, sin):
        """Normalize and rotate at the owner layer. Consumers reuse these exact tensors."""
        n = self.cfg.num_key_value_heads
        def pair(k, v):
            return self.positioned(k, self.k_norm, n, cos, sin), self.heads(v, n)

        need_split = self.split or self.produce_split
        need_base = not self.split or self.fusion == "smooth_gate" or self.produce_base
        kv = {"source": self.layer_id, "has_rank": False, "common": None}
        if need_split:
            if not all(hasattr(p, "forward_split") for p in (self.k_proj, self.v_proj)):
                raise ValueError(f"split K/V require RankOneLinear at producer layer {self.layer_id}")
            kc, kr = self.k_proj.forward_split(x)
            vc, vr = self.v_proj.forward_split(x)
            kv["has_rank"] = bool(self.k_proj.rank or self.v_proj.rank)
            kv["residual"] = pair(self.scale_input(kr), self.scale_input(vr))
            if self.v_proj.rank:
                kv["common"] = pair(kc, vc)
            if need_base and not kv["has_rank"]:
                kv["base"] = (kv["residual"] if self.input_scale == 1.0 and not hasattr(self, "log_input_scale")
                              else pair(kr, vr))
        if need_base and "base" not in kv:
            # Preserve original floating-point operation order for zero-gate takeover.
            kv["base"] = pair(self.k_proj(x), self.v_proj(x))
        return kv

    def attend(self, q, kv, cos, sin, trace, branch):
        n = self.cfg.num_attention_heads
        q = self.positioned(q, self.q_norm, n, cos, sin)
        k, v = kv
        if trace is not None:
            trace[branch] = position_metrics(q, k)
        dropout = self.cfg.attention_dropout if self.training else 0.0
        try:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True, enable_gqa=True)
        except TypeError:
            repeats = n // self.cfg.num_key_value_heads
            return F.scaled_dot_product_attention(q, k.repeat_interleave(repeats, 1),
                v.repeat_interleave(repeats, 1), dropout_p=dropout, is_causal=True)

    @staticmethod
    def merge_heads(x):
        return x.transpose(1, 2).contiguous().flatten(2)

    def forward(self, x, cos, sin, ctx=None):
        if ctx is None:
            if not getattr(self, "split", False) and getattr(self, "experts", None) is None and not getattr(self, "consumer", False):
                return super().forward(x, cos, sin)
            if self.consumer:
                raise ValueError("a shared-KV consumer needs the producer context from Qwen3LM.forward")
            if self.experts is not None and self.experts.router.mode in {"oracle", "random_fixed"}:
                raise ValueError("external/token-ID routing needs the context from Qwen3LM.forward")
            ctx = Qwen3LM._context(None, 0, None, False, False)
        observe = ctx["monitor"] and (self.split or self.experts is not None or self.is_producer
                                     or self.consumer or self.layer_id == self.cfg.num_hidden_layers // 2)
        if not (self.split or self.experts is not None or self.is_producer or self.consumer or observe):
            return super().forward(x, cos, sin)
        kv = ctx["pool"] if self.consumer else self.make_kv(x, cos, sin)
        if self.is_producer:
            ctx["pool"] = kv
        trace = {} if observe else None
        routing = None
        if self.experts is not None:
            routing = route_experts(self.experts, x, ctx, trace)
        def query_delta(q):
            if routing is None:
                return q
            return q + self.experts.mix(x, self.experts.q_leaves, *routing)

        if self.split:
            if not hasattr(self.q_proj, "forward_split"):
                raise ValueError(f"split Q requires RankOneLinear at layer {self.layer_id}")
            qc, qr = self.q_proj.forward_split(x)
            no_rank = not (self.q_proj.rank or kv["has_rank"])
            native_scale = self.input_scale == 1.0 and not hasattr(self, "log_input_scale")
            unit_alpha = not isinstance(self.alpha_res, nn.Parameter) and self.alpha_res == 1.0
            same_paths = no_rank and routing is None and native_scale and unit_alpha
            if self.fusion == "smooth_gate" and not same_paths:
                original_q = qr if self.q_proj.rank == 0 else self.q_proj(x)
                original = self.attend(original_q, kv["base"], cos, sin, trace, "original")
            # With attention dropout, the extra paths must not advance the legacy
            # RNG stream beyond the original draw in a zero-gate smooth takeover.
            isolate_dropout = self.fusion == "smooth_gate" and not same_paths and self.training and self.cfg.attention_dropout > 0
            devices = [x.device.index] if x.device.type == "cuda" else []
            rng = torch.random.fork_rng(devices=devices) if isolate_dropout else nullcontext()
            with rng:
                zr = self.attend(query_delta(self.scale_input(qr)), kv["residual"], cos, sin, trace, "residual")
                zsplit = zr if unit_alpha else self.alpha_res * zr
                leaf_input = zsplit
                if kv["common"] is not None:
                    zc = self.attend(qc, kv["common"], cos, sin, trace, "common")
                    zsplit = zc + zsplit
            z = zsplit
            if self.fusion == "smooth_gate":
                gamma = self.gamma.reshape(1, -1, 1, 1).to(z.dtype)
                if same_paths:
                    # A defined zero derivative at rank zero also participates in DDP.
                    z = z + gamma * torch.zeros_like(z[:, :, :1, :1])
                else:
                    z = original + gamma * (zsplit - original)
                if routing is not None:
                    leaf_input = gamma * leaf_input
        else:
            z = self.attend(query_delta(self.q_proj(x)), kv["base"], cos, sin, trace, "original")
            leaf_input = z
        out = self.o_proj(self.merge_heads(z))
        if routing is not None:
            out = out + self.experts.mix(self.merge_heads(leaf_input), self.experts.o_leaves, *routing)
        if observe:
            trace["kv_source_layer"] = kv["source"]
            trace["common_active"] = self.split and kv["common"] is not None
            branch = "base" if "base" in kv else "residual"
            stats = kv.setdefault("sampled_key_stats", {})
            if branch not in stats:
                stats[branch] = cache_metrics(kv[branch][0])
            trace.update(stats[branch])
            trace["k_cache_branch"] = branch
            if self.split and kv["common"] is not None:
                if "common" not in stats:
                    stats["common"] = cache_metrics(kv["common"][0])
                trace["common_k"] = stats["common"]
            if hasattr(self, "gamma"):
                trace["gamma"] = float(self.gamma.detach().mean())
                trace["gamma_values"] = self.gamma.detach().reshape(-1).tolist()
            ctx["layers"][str(self.layer_id)] = trace
        return out


def route_experts(experts, x, ctx, trace):
    weights, selected, balance = experts.router(x, ctx["ids"], ctx["family_id"], ctx["step"])
    if ctx["details"]:
        ctx["balance"].append(balance)
    if trace is not None:
        trace.update(router_metrics(weights))
    if (ctx["details"] and experts.ortho_weight > 0) or trace is not None:
        with torch.set_grad_enabled(torch.is_grad_enabled() and ctx["details"] and experts.ortho_weight > 0):
            penalty, overlap = experts.geometry()
        if ctx["details"]:
            ctx["orthogonality"].append(penalty)
        if trace is not None and overlap is not None:
            trace["expert_overlap"] = float(overlap)
    return weights, selected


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
        self.self_attn = Qwen3Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.a0_moe.get("enabled"):
            from a0_moe import A0MoE
            self.mlp = A0MoE(cfg)
        else:
            self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ctx=None) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, ctx)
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
        # Install extensions after base initialization: a common random seed or
        # imported backbone carries the same dense weights into split takeover.
        splits = target_layers(cfg.split_attention, cfg.num_hidden_layers)
        experts = target_layers(cfg.hier_qo_experts, cfg.num_hidden_layers)
        producer = None
        if cfg.shared_kv_pool.get("enabled"):
            producer = cfg.shared_kv_pool.get("producer_last_layer", cfg.num_hidden_layers // 2 - 1)
        self.architecture_enabled = bool(splits or experts or producer is not None)
        for i, layer in enumerate(self.layers):
            layer.self_attn.configure(i, producer, splits, experts)
        self.readout = nn.ModuleDict()
        if experts and cfg.hier_qo_experts.get("router_mode") == "readout_only":
            q_width = cfg.num_attention_heads * cfg.head_dim
            for layer in self.layers:
                layer.self_attn.requires_grad_(False)
            for i in sorted(experts):
                self.readout[str(i)] = HierQOExperts(cfg.hidden_size, q_width, cfg.hier_qo_experts)
            # Fixed, parameter-free map h -> q_width and its transpose.
            # Each hidden coordinate is repeated with unit total column norm.
            indices = torch.arange(q_width) % cfg.hidden_size
            counts = (q_width + cfg.hidden_size - 1 - indices) // cfg.hidden_size
            self.register_buffer("readout_index", indices, persistent=False)
            self.register_buffer("readout_scale", counts.float().rsqrt(), persistent=False)

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, self.cfg.initializer_range)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight

    @staticmethod
    def _context(input_ids, step, family_id, details, monitor):
        return {"ids": input_ids, "step": step, "family_id": family_id,
                "details": details, "monitor": monitor, "pool": None,
                "balance": [], "orthogonality": [], "layers": {}}

    def adapt_readout(self, x, ctx):
        # Match each relocated Q/O bank's trainable shapes exactly, including
        # when num_heads * head_dim differs from hidden_size as in A0.
        extended = x.index_select(-1, self.readout_index) * self.readout_scale.to(x.dtype)
        contributions = []
        for key, experts in self.readout.items():
            trace = {} if ctx["monitor"] else None
            routing = route_experts(experts, x, ctx, trace)
            dq = experts.mix(x, experts.q_leaves, *routing)
            do = experts.mix(extended, experts.o_leaves, *routing)
            reduced = do.index_add(-1, self.readout_index, dq * self.readout_scale.to(dq.dtype))
            contributions.append(reduced)
            if trace is not None:
                ctx["layers"]["readout_" + key] = trace
        return x + sum(contributions) / len(contributions)

    def hidden_states(self, input_ids: torch.Tensor, *, step=0, family_id=None, ctx=None) -> torch.Tensor:
        if input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError("input exceeds max_seq_len")
        if ctx is None and self.architecture_enabled:
            ctx = self._context(input_ids, step, family_id, False, False)
        x = self.embed_tokens(input_ids)
        cos, sin = _rope(input_ids.shape[1], self.cfg.head_dim, self.cfg.rope_theta, x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, ctx)
        if self.readout:
            x = self.adapt_readout(x, ctx)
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

    def forward(self, input_ids: torch.Tensor, *, step=0, family_id=None, return_details=False, monitor=False):
        ctx = (self._context(input_ids, step, family_id, return_details, monitor)
               if self.architecture_enabled or return_details or monitor else None)
        logits = self.output_logits(self.hidden_states(input_ids, ctx=ctx))
        if not return_details:
            return logits
        zero = logits.new_zeros((), dtype=torch.float32)
        # Equal weight per participating layer/readout bank, before coefficients.
        aux = {"orthogonality": torch.stack(ctx["orthogonality"]).mean() if ctx["orthogonality"] else zero,
               "load_balance": torch.stack(ctx["balance"]).mean() if ctx["balance"] else zero}
        metrics = {}
        if monitor:
            traces = list(ctx["layers"].values())
            metrics["layers"] = ctx["layers"]
            for key in ("k_erank", "k_top1_energy", "expert_overlap", "router_entropy", "gamma"):
                vals = [trace[key] for trace in traces if key in trace]
                if vals:
                    metrics[key] = sum(vals) / len(vals)
            for key in ("attention_bos_mass", "attention_nonbos_mass"):
                vals = [trace[branch][key] for trace in traces for branch in ("residual", "common", "original")
                        if branch in trace and key in trace[branch]]
                if vals:
                    metrics[key] = sum(vals) / len(vals)
        return logits, aux, metrics

