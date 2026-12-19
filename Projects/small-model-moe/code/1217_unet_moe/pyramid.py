from __future__ import annotations

import contextlib
import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Pyramid"]

_BALANCE_MODES = frozenset({"raw", "aux", "bal"})
_ROUTE_MODES = frozenset({"flat", "coarse", "nested", "product", "self"})
_COND_MODES = frozenset({"base", "local", "coarse", "fine"})
_TRUNK_MODES = frozenset({"unet", "stack"})
_FEATURE_MODES = frozenset({"plain", "wide", "sparse", "fixed"})
_OVERRIDE_KEYS = frozenset({"coarse", "weights"})
_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)


def _check_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _check_choice(value: object, name: str, valid: frozenset) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if value not in valid:
        raise ValueError(f"Unknown {name} {value!r}; expected one of {sorted(valid)}")
    return value


def _disable_autocast(device: torch.device):
    device_type = device.type
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        if device_type in _AUTOCAST_DEVICE_TYPES:
            return torch.amp.autocast(device_type=device_type, enabled=False)
        return contextlib.nullcontext()
    if device_type == "cuda":
        return torch.cuda.amp.autocast(enabled=False)
    if device_type == "cpu":
        return torch.cpu.amp.autocast(enabled=False)
    return contextlib.nullcontext()


def _rms_norm_no_param(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    x_f = x.to(dtype=work_dtype)
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms).to(dtype=orig_dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_f = x.to(dtype=work_dtype)
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_f * inv_rms * self.weight.to(dtype=work_dtype)
        return out.to(dtype=orig_dtype)


class _DenseFFN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, 2 * dim, bias=False)
        self.w2 = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x)))


class _MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        qk_gate: Optional[torch.Tensor] = None,
        vo_gate: Optional[torch.Tensor] = None,
        return_value: bool = False,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H = self.heads
        d_h = self.head_dim

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        if qk_gate is not None:
            gq, gk = qk_gate.chunk(2, dim=-1)
            q = q * gq
            k = k * gk

        go: Optional[torch.Tensor] = None
        if vo_gate is not None:
            gv, go = vo_gate.chunk(2, dim=-1)
            v = v * gv

        qh = q.reshape(B, T, H, d_h).transpose(1, 2)
        kh = k.reshape(B, T, H, d_h).transpose(1, 2)
        vh = v.reshape(B, T, H, d_h).transpose(1, 2)

        if attn_mask is None:
            y = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=attn_mask, is_causal=False
            )

        y = y.transpose(1, 2).reshape(B, T, D)
        if go is not None:
            y = y * go
        out=self.o_proj(y)
        return (out,v) if return_value else out


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = _RMSNorm(dim)
        self.attn = _MultiHeadAttention(dim, heads)
        self.norm2 = _RMSNorm(dim)
        self.ffn = _DenseFFN(dim)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, return_value: bool = False
    ) -> torch.Tensor:
        result=self.attn(self.norm1(x), attn_mask=attn_mask, return_value=return_value)
        x=x+(result[0] if return_value else result)
        x = x + self.ffn(self.norm2(x))
        return (x,result[1]) if return_value else x


class Pyramid(nn.Module):
    """Two-scale causal U-Net Transformer with conditioned decoder Attention and MoE."""

    def __init__(
        self,
        vocab: int = 71,
        dim: int = 96,
        heads: int = 4,
        span: int = 45,
        stride: int = 4,
        window: int = 8,
        experts: int = 4,
        hidden: int = 96,
        balance: str = "raw",
        route: str = "flat",
        qk: str = "base",
        vo: str = "base",
        trunk: str = "unet",
        depth: int = 1,
        feature: str = "plain",
        topk: int = 2,
        front: str = "attention",
        kernel: int = 12,
        phase: int = 0,
    ):
        super().__init__()

        self.vocab = _check_pos_int(vocab, "vocab")
        self.dim = _check_pos_int(dim, "dim")
        self.heads = _check_pos_int(heads, "heads")
        if self.dim % self.heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by heads ({self.heads})"
            )
        self.head_dim = self.dim // self.heads
        self.span = _check_pos_int(span, "span")
        self.stride = _check_pos_int(stride, "stride")
        assert type(phase)==int and 0 <= phase < self.stride
        assert not phase or trunk=="unet"
        self.phase = phase
        self.window = _check_pos_int(window, "window")
        self.experts = _check_pos_int(experts, "experts")
        self.hidden = _check_pos_int(hidden, "hidden")
        self.depth = _check_pos_int(depth, "depth")
        self.topk = _check_pos_int(topk, "topk")
        if self.topk > self.experts:
            raise ValueError(
                f"topk ({self.topk}) must be <= experts ({self.experts})"
            )

        self.balance = _check_choice(balance, "balance", _BALANCE_MODES)
        self.route = _check_choice(route, "route", _ROUTE_MODES)
        self.qk = _check_choice(qk, "qk", _COND_MODES)
        self.vo = _check_choice(vo, "vo", _COND_MODES)
        self.trunk = _check_choice(trunk, "trunk", _TRUNK_MODES)
        self.feature = _check_choice(feature, "feature", _FEATURE_MODES)

        # ---- 1. Shared core parameters (always initialized first in fixed order) ----
        self.tok_emb = nn.Embedding(self.vocab, self.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.04)

        self.pos_emb = nn.Parameter(torch.empty(self.span, self.dim))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.04)

        self.fine_block = _TransformerBlock(self.dim, self.heads)
        self.coarse_blocks = nn.ModuleList(
            [_TransformerBlock(self.dim, self.heads) for _ in range(self.depth)]
        )

        self.dec_attn_norm = _RMSNorm(self.dim)
        self.dec_attn = _MultiHeadAttention(self.dim, self.heads)

        self.dec_moe_norm = _RMSNorm(self.dim)
        self.expert_w1 = nn.Parameter(
            torch.empty(self.experts, self.dim, self.hidden)
        )
        self.expert_w2 = nn.Parameter(
            torch.empty(self.experts, self.hidden, self.dim)
        )
        bound1 = 1.0 / math.sqrt(self.dim)
        bound2 = 1.0 / math.sqrt(self.hidden)
        nn.init.uniform_(self.expert_w1, -bound1, bound1)
        nn.init.uniform_(self.expert_w2, -bound2, bound2)

        self.final_norm = _RMSNorm(self.dim)
        self.lm_head = nn.Linear(self.dim, self.vocab, bias=False)

        # ---- 2. Trunk-specific pooling & static causal buffers ----
        if self.trunk == "unet":
            self.pool = nn.Linear(self.dim, self.heads, bias=False)
            idx = torch.arange(self.span)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            win_mask = (diff >= 0) & (diff < self.window)
            self.register_buffer("_window_mask", win_mask, persistent=False)
            up_idx = (idx + 1 + self.phase) // self.stride
            self.register_buffer("_up_idx", up_idx, persistent=False)

        # ---- 3. Optional decoder QK / VO conditioning ----
        if self.qk != "base":
            self.qk_cond = nn.Linear(self.dim, 2 * self.dim, bias=False)
        if self.vo != "base":
            self.vo_cond = nn.Linear(self.dim, 2 * self.dim, bias=False)

        # ---- 4. Router / feature module (initialized LAST after all shared params) ----
        if self.feature == "plain":
            self.router_out = nn.Linear(self.dim, self.experts, bias=False)
        else:
            wide_dim = 4 * self.dim
            self.router_in = nn.Linear(self.dim, wide_dim, bias=False)
            if self.feature == "fixed":
                self.router_in.weight.requires_grad_(False)
            self.router_out = nn.Linear(wide_dim, self.experts, bias=False)

        # ---- 5. Persistent load-balancing bias buffer (no RNG consumption) ----
        if self.balance == "bal":
            self.register_buffer("balance_bias", torch.zeros(self.experts))

        # Construct all shared tensors first to keep their draws unchanged in
        # an ablation. Only the selected input map belongs to the model.
        self.front = front
        if front != "attention":
            from front import Front
            with torch.random.fork_rng(devices=[]):
                self.fine_block=Front(self.dim,front,kernel)
        self.kernel=kernel

    def _cond_signal(
        self,
        kind: str,
        M: torch.Tensor,
        C: torch.Tensor,
        F_seq: torch.Tensor,
    ) -> torch.Tensor:
        if kind == "local":
            return _rms_norm_no_param(M)
        if kind == "coarse":
            return _rms_norm_no_param(C)
        return _rms_norm_no_param(F_seq)

    def _route_input(self, X: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        if self.route == "flat":
            return X
        if self.route == "coarse":
            return _rms_norm_no_param(C)
        if self.route == "nested":
            return (X + _rms_norm_no_param(C)) * (1.0 / math.sqrt(2.0))
        if self.route == "product":
            return X * (1.0 + torch.tanh(_rms_norm_no_param(C)))
        # self.route == "self"
        return X * (1.0 + torch.tanh(X))

    def _pool_blocks(self, F_seq: torch.Tensor) -> torch.Tensor:
        B, T, D = F_seq.shape
        s = self.stride
        if self.phase:
            F_seq=F.pad(F_seq,(0,0,self.phase,0))
            T+=self.phase
        n_blocks = (T + s - 1) // s
        pad = n_blocks * s - T
        if pad > 0:
            F_pad = F.pad(F_seq, (0, 0, 0, pad))
        else:
            F_pad = F_seq

        scores = self.pool(F_pad).reshape(B, n_blocks, s, self.heads)
        if self.phase:
            valid=torch.arange(n_blocks*s,device=scores.device)>=self.phase
            scores=scores.masked_fill(~valid.reshape(1,n_blocks,s,1),-torch.inf)
        work_dtype = (
            torch.float64 if scores.dtype == torch.float64 else torch.float32
        )
        pool_w = F.softmax(scores.to(dtype=work_dtype), dim=2).to(dtype=F_pad.dtype)
        F_blocks = F_pad.reshape(B, n_blocks, s, self.heads, self.head_dim)
        pooled = (F_blocks * pool_w.unsqueeze(-1)).sum(dim=2)
        return pooled.reshape(B, n_blocks, D)

    def _compute_router(
        self, X: torch.Tensor, C: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = X.shape
        device = X.device
        r_in_raw = self._route_input(X, C)
        router_dtype = (
            torch.float64 if r_in_raw.dtype == torch.float64 else torch.float32
        )

        with _disable_autocast(device):
            r_in = r_in_raw.to(dtype=router_dtype)
            if self.feature == "plain":
                logits = F.linear(r_in, self.router_out.weight.to(dtype=router_dtype))
            else:
                w_in = self.router_in.weight.to(dtype=router_dtype)
                if self.feature == "fixed":
                    w_in = w_in.detach()
                feat = F.relu(F.linear(r_in, w_in))
                if self.feature in ("sparse", "fixed"):
                    k_feat = min(32, feat.shape[-1])
                    with torch.no_grad():
                        idx_f = torch.topk(
                            feat, k=k_feat, dim=-1, largest=True, sorted=False
                        ).indices
                        mask_f = torch.zeros(
                            feat.shape, dtype=torch.bool, device=device
                        )
                        mask_f.scatter_(-1, idx_f, True)
                    feat = torch.where(mask_f, feat, feat.new_zeros(()))
                logits = F.linear(
                    feat, self.router_out.weight.to(dtype=router_dtype)
                )

            probs = F.softmax(logits, dim=-1)
            p = probs.mean(dim=(0, 1))

            if self.balance == "bal":
                select_logits = logits + self.balance_bias.to(dtype=router_dtype)
            else:
                select_logits = logits

            top_idx = torch.topk(
                select_logits, k=self.topk, dim=-1, largest=True, sorted=False
            ).indices

            # Post-selection weights always use unbiased logits
            top_logits = torch.gather(logits, dim=-1, index=top_idx)
            top_weights = F.softmax(top_logits, dim=-1)
            weights = torch.zeros_like(logits).scatter(
                dim=-1, index=top_idx, src=top_weights
            )

            with torch.no_grad():
                selected = torch.zeros_like(logits)
                selected.scatter_(-1, top_idx, 1.0)
                loads = selected.sum(dim=(0, 1)) / float(B * T * self.topk)

            aux = float(self.experts) * (loads.detach() * p).sum()
            return weights, aux, loads

    @torch.no_grad()
    def update_balance(self, loads: torch.Tensor) -> None:
        if not isinstance(loads, torch.Tensor):
            raise TypeError(
                f"loads must be a torch.Tensor, got {type(loads).__name__}"
            )
        if not loads.is_floating_point():
            raise TypeError(
                f"loads must be a floating-point tensor, got dtype {loads.dtype}"
            )
        if loads.shape != (self.experts,):
            raise ValueError(
                f"loads must have shape ({self.experts},), got {tuple(loads.shape)}"
            )
        if self.balance != "bal":
            return
        target = 1.0 / float(self.experts)
        loads_b = loads.to(
            device=self.balance_bias.device, dtype=self.balance_bias.dtype
        )
        self.balance_bias.add_(0.001 * torch.sign(target - loads_b))
        self.balance_bias.sub_(self.balance_bias.mean())

    def groups(self) -> Dict[str, List[nn.Parameter]]:
        qk_params: List[nn.Parameter] = []
        vo_params: List[nn.Parameter] = []
        router_params: List[nn.Parameter] = []
        expert_params: List[nn.Parameter] = [self.expert_w1, self.expert_w2]
        rest_params: List[nn.Parameter] = [self.tok_emb.weight, self.pos_emb]

        blocks=list(self.coarse_blocks)
        if self.front=="attention":
            blocks.insert(0,self.fine_block)
        else:
            rest_params.extend(self.fine_block.parameters())
        for block in blocks:
            qk_params.extend([block.attn.q_proj.weight, block.attn.k_proj.weight])
            vo_params.extend([block.attn.v_proj.weight, block.attn.o_proj.weight])
            rest_params.extend(
                [
                    block.norm1.weight,
                    block.norm2.weight,
                    block.ffn.w1.weight,
                    block.ffn.w2.weight,
                ]
            )

        qk_params.extend(self.dec_attn.q_proj.parameters())
        qk_params.extend(self.dec_attn.k_proj.parameters())
        vo_params.extend(
            [self.dec_attn.v_proj.weight, self.dec_attn.o_proj.weight]
        )

        if self.qk != "base":
            qk_params.append(self.qk_cond.weight)
        if self.vo != "base":
            vo_params.append(self.vo_cond.weight)

        if self.feature != "plain":
            router_params.append(self.router_in.weight)
        router_params.append(self.router_out.weight)

        rest_params.extend(
            [
                self.dec_attn_norm.weight,
                self.dec_moe_norm.weight,
                self.final_norm.weight,
                self.lm_head.weight,
            ]
        )
        if self.trunk == "unet":
            rest_params.append(self.pool.weight)

        return {
            "qk": qk_params,
            "vo": vo_params,
            "router": router_params,
            "experts": expert_params,
            "rest": rest_params,
        }

    def forward(
        self,
        x: torch.Tensor,
        last: bool = False,
        trace: bool = False,
        override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dtype not in (torch.int64, torch.int32):
            raise TypeError(
                f"x must be an int64/int32 token tensor, got dtype {x.dtype}"
            )
        if x.ndim != 2:
            raise ValueError(f"x must be 2D [B, T], got shape {tuple(x.shape)}")
        if not isinstance(last, bool):
            raise TypeError(f"last must be a bool, got {type(last).__name__}")
        if not isinstance(trace, bool):
            raise TypeError(f"trace must be a bool, got {type(trace).__name__}")

        B, T = x.shape
        if B < 1 or T < 1 or T > self.span:
            raise ValueError(
                f"Expected B >= 1 and 1 <= T <= {self.span}, got shape {tuple(x.shape)}"
            )
        device = self.tok_emb.weight.device
        if x.device != device:
            raise ValueError(
                f"x device ({x.device}) must match model device ({device})"
            )

        coarse_ov: Optional[torch.Tensor] = None
        weights_ov: Optional[torch.Tensor] = None
        if override is not None:
            if not isinstance(override, dict):
                raise TypeError(
                    f"override must be a dict or None, got {type(override).__name__}"
                )
            unknown = set(override.keys()) - _OVERRIDE_KEYS
            if unknown:
                raise ValueError(
                    f"Unknown override keys {sorted(unknown)}; expected subset of {sorted(_OVERRIDE_KEYS)}"
                )
            if "coarse" in override:
                c_in = override["coarse"]
                if not isinstance(c_in, torch.Tensor) or not c_in.is_floating_point():
                    raise TypeError("override['coarse'] must be a floating-point Tensor")
                if c_in.device != device:
                    raise ValueError(
                        f"override['coarse'] device ({c_in.device}) must match model device ({device})"
                    )
                if c_in.shape != (B, T, self.dim):
                    raise ValueError(
                        f"override['coarse'] shape {tuple(c_in.shape)} must match {(B, T, self.dim)}"
                    )
                coarse_ov = c_in
            if "weights" in override:
                w_in = override["weights"]
                if not isinstance(w_in, torch.Tensor) or not w_in.is_floating_point():
                    raise TypeError("override['weights'] must be a floating-point Tensor")
                if w_in.device != device:
                    raise ValueError(
                        f"override['weights'] device ({w_in.device}) must match model device ({device})"
                    )
                if w_in.shape != (B, T, self.experts):
                    raise ValueError(
                        f"override['weights'] shape {tuple(w_in.shape)} must match {(B, T, self.experts)}"
                    )
                weights_ov = w_in

        # 1. Token + absolute learned positional embedding
        h0 = self.tok_emb(x) + self.pos_emb[:T].unsqueeze(0)

        # 2. Fine + Coarse scales
        if self.trunk == "unet":
            win_mask = self._window_mask[:T, :T]
            F_seq = self.fine_block(h0, attn_mask=win_mask)
            G = self._pool_blocks(F_seq)
            for block in self.coarse_blocks:
                G = block(G, attn_mask=None)
            G_ext = torch.cat((G.new_zeros((B, 1, self.dim)), G), dim=1)
            C = G_ext[:, self._up_idx[:T], :]
            if coarse_ov is not None:
                C = coarse_ov.to(dtype=F_seq.dtype)
            M = (F_seq + C) * (1.0 / math.sqrt(2.0))
        else:  # self.trunk == "stack"
            F_seq = self.fine_block(h0, attn_mask=None)
            G = F_seq
            for block in self.coarse_blocks:
                G = block(G, attn_mask=None)
            C = G if coarse_ov is None else coarse_ov.to(dtype=G.dtype)
            M = C

        # 3. Decoder conditioned global causal SDPA
        qk_gate: Optional[torch.Tensor] = None
        if self.qk != "base":
            s_qk = self._cond_signal(self.qk, M, C, F_seq)
            qk_gate = 1.0 + torch.tanh(self.qk_cond(s_qk))

        vo_gate: Optional[torch.Tensor] = None
        if self.vo != "base":
            s_vo = self._cond_signal(self.vo, M, C, F_seq)
            vo_gate = 1.0 + torch.tanh(self.vo_cond(s_vo))

        h_attn = M + self.dec_attn(
            self.dec_attn_norm(M),
            attn_mask=None,
            qk_gate=qk_gate,
            vo_gate=vo_gate,
        )

        # 4. Decoder MoE (all experts batched, no loop over experts)
        X = self.dec_moe_norm(h_attn)
        weights, aux, loads = self._compute_router(X, C)
        if weights_ov is not None:
            weights = weights_ov.to(dtype=weights.dtype)

        n_tokens = B * T
        x_exp = X.reshape(n_tokens, self.dim).unsqueeze(0).expand(
            self.experts, n_tokens, self.dim
        )
        h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
        y_exp = torch.bmm(h_exp, self.expert_w2).transpose(0, 1).reshape(
            B, T, self.experts, self.dim
        )
        moe_out = (y_exp * weights.to(dtype=y_exp.dtype).unsqueeze(-1)).sum(dim=-2)
        h_out = h_attn + moe_out

        # 5. Final RMSNorm & untied LM head
        if last:
            logits = self.lm_head(self.final_norm(h_out[:, -1, :]))
        else:
            logits = self.lm_head(self.final_norm(h_out))

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "aux": aux,
            "loads": loads,
        }
        if trace:
            out["fine"] = F_seq
            out["coarse"] = C
            out["merged"] = M
            out["attention"] = h_attn
            out["weights"] = weights
        return out
