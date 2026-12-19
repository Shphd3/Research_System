"""Per-layer global causal Top-2 MoE Transformer with optional last-layer lexical V."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pyramid import _MultiHeadAttention, _RMSNorm, _disable_autocast

__all__ = ["PerLayer"]

_BALANCE_MODES = frozenset({"raw", "aux", "bal"})
_MATCH_SOURCES = frozenset({"f", "g", "m", "c"})


def _completed_chunk_mean(g: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    B, T, D = g.shape
    n_full = T // chunk
    if n_full == 0:
        return torch.zeros_like(g)
    means = g[:, : n_full * chunk, :].reshape(B, n_full, chunk, D).mean(dim=2).to(dtype=g.dtype)
    table = torch.cat((torch.zeros_like(means[:, :1, :]), means), dim=1)
    idx = (torch.arange(T, device=g.device) + 1) // chunk
    return table[:, idx, :]


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with _disable_autocast(x.device):
        xw = x.to(dtype=work_dtype)
        if cos.ndim == 2:
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        c = cos.to(dtype=work_dtype).unsqueeze(0)
        s = sin.to(dtype=work_dtype).unsqueeze(0)
        x_even = xw[..., 0::2]
        x_odd = xw[..., 1::2]
        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c
        out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.to(dtype=orig_dtype)


class _MoELayer(nn.Module):
    def __init__(self, dim: int, heads: int, experts: int, hidden: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.experts = experts

        self.norm1 = _RMSNorm(dim)
        self.attn = _MultiHeadAttention(dim, heads)
        self.norm2 = _RMSNorm(dim)
        self.content_path = "native"
        self.router = nn.Linear(dim, experts, bias=False)
        self.expert_w1 = nn.Parameter(torch.empty(experts, dim, hidden))
        self.expert_w2 = nn.Parameter(torch.empty(experts, hidden, dim))
        bound1 = 1.0 / math.sqrt(dim)
        bound2 = 1.0 / math.sqrt(hidden)
        nn.init.uniform_(self.expert_w1, -bound1, bound1)
        nn.init.uniform_(self.expert_w2, -bound2, bound2)

    def forward(
        self,
        h: torch.Tensor,
        topk: int,
        balance_bias: Optional[torch.Tensor],
        v_source: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
        q_source: Optional[torch.Tensor] = None,
        k_source: Optional[torch.Tensor] = None,
        q_condition: Optional[torch.Tensor] = None,
        rotary: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        route_need: Optional[torch.Tensor] = None,
        scales: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = h.shape
        H = self.heads
        d_h = self.head_dim
        E = self.experts

        q_src = h if q_source is None else q_source
        k_src = h if k_source is None else k_source
        v_src = h if v_source is None else v_source

        h_norm: Optional[torch.Tensor] = None
        if q_src is h or k_src is h or v_src is h:
            h_norm = self.norm1(h)

        q_in = h_norm if q_src is h else self.norm1(q_src)
        if k_src is q_src:
            k_in = q_in
        elif k_src is h:
            k_in = h_norm
        else:
            k_in = self.norm1(k_src)

        if v_src is h:
            v_in = h_norm
        elif v_src is q_src:
            v_in = q_in
        elif v_src is k_src:
            v_in = k_in
        else:
            v_in = self.norm1(v_src)

        if q_condition is None:
            q = self.attn.q_proj(q_in)
        else:
            if q_condition is q_src:
                c_in = q_in
            elif q_condition is k_src:
                c_in = k_in
            elif q_condition is h and h_norm is not None:
                c_in = h_norm
            else:
                c_in = self.norm1(q_condition)
            q = self.attn.q_proj(q_in, c_in)
        k = self.attn.k_proj(k_in)
        v = self.attn.v_proj(v_in)

        qh = q.reshape(B, T, H, d_h).transpose(1, 2)
        kh = k.reshape(B, T, H, d_h).transpose(1, 2)
        vh = v.reshape(B, T, H, d_h).transpose(1, 2)

        if scales is not None:
            if local_mask is not None:
                raise ValueError("coarsening only supported on the global middle layer")
            from scale_heads import scale_read
            cos, sin = (None, None) if rotary is None else rotary
            y = scale_read(qh, kh, vh, cos, sin, **scales)
        else:
            if rotary is not None:
                cos, sin = rotary
                qh = _apply_rotary(qh, cos, sin)
                kh = _apply_rotary(kh, cos, sin)
            y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=local_mask, is_causal=local_mask is None)
        readback = self.attn.o_proj(y.transpose(1, 2).reshape(B, T, D))
        prior = h
        h = h + readback

        X = self.norm2(h)
        router_dtype = torch.float64 if X.dtype == torch.float64 else torch.float32
        with _disable_autocast(X.device):
            scores = F.linear(
                X.to(dtype=router_dtype),
                self.router.weight.to(dtype=router_dtype),
            )
            if route_need is not None:
                scores = scores + self.relation(route_need, readback)
            probs = F.softmax(scores, dim=-1)
            p = probs.mean(dim=(0, 1))

            select_logits = (
                scores + balance_bias.to(dtype=router_dtype)
                if balance_bias is not None
                else scores
            )
            top_idx = torch.topk(
                select_logits, k=topk, dim=-1, largest=True, sorted=False
            ).indices

            # Post-selection weights always use raw unbiased logits
            z = torch.gather(scores, dim=-1, index=top_idx)
            top_weights = F.softmax(z, dim=-1)
            weights = torch.zeros_like(scores).scatter(
                dim=-1, index=top_idx, src=top_weights
            )

            with torch.no_grad():
                selected = torch.zeros_like(scores)
                selected.scatter_(-1, top_idx, 1.0)
                loads = selected.sum(dim=(0, 1)) / float(B * T * topk)

            aux = float(E) * (loads.detach() * p).sum()

        if self.content_path == "native":
            n_tokens = B * T
            x_exp = X.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
            h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
        else:
            from read_condition import conditional_hidden
            # Keep the gate's input and the hidden channel budget fixed across conditions.
            if self.content_path == "self":
                context, evidence = X, X
            else:
                context = self.norm2(prior)
                evidence = self.norm2(readback.to(dtype=prior.dtype))
            h_exp = conditional_hidden(X, context, evidence, self.expert_w1, self.content_path)
        y_exp = torch.bmm(h_exp, self.expert_w2).transpose(0, 1).reshape(B, T, E, D)
        moe_out = (y_exp * weights.to(dtype=y_exp.dtype).unsqueeze(-1)).sum(dim=-2)
        h = h + moe_out

        return h, aux, loads, weights, scores, v


class PerLayer(nn.Module):
    """Depth-L global causal Transformer with per-layer Top-2 MoE FFN and optional last-layer lexical V."""

    def __init__(
        self,
        vocab: int,
        dim: int,
        heads: int,
        span: int,
        experts: int,
        hidden: int,
        depth: int,
        balance: str,
        route: str = "flat",
        topk: int = 2,
        lexical: bool = False,
        window: int = 16,
        first_window: Optional[int] = None,
        match: str = "gg",
        rotary: bool = False,
        rotary_layers: Optional[str] = None,
        coupling: Optional[str] = None,
        condition: Optional[str] = None,
        relation: Optional[dict] = None,
        last_phase: Optional[str] = None,
        scales: Optional[dict] = None,
        content_path: str = "native",
    ):
        super().__init__()
        if content_path not in ("native", "self", "split", "condition"):
            raise ValueError("unknown last expert feature source")
        if content_path != "native" and hidden % 4:
            raise ValueError("conditional expert width must be divisible by four")
        if depth < 2:
            raise ValueError(f"depth must be >= 2, got {depth}")
        if route != "flat":
            raise ValueError(f"PerLayer only supports route='flat', got {route!r}")
        if topk != 2:
            raise ValueError(f"PerLayer only supports topk=2, got {topk}")
        if experts <= 2:
            raise ValueError(f"PerLayer requires experts > 2, got {experts}")
        if balance not in _BALANCE_MODES:
            raise ValueError(f"balance must be one of {sorted(_BALANCE_MODES)}, got {balance!r}")
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        if (
            not isinstance(match, str)
            or len(match) != 2
            or match[0] not in _MATCH_SOURCES
            or match[1] not in _MATCH_SOURCES
        ):
            raise ValueError(f"match must be a 2-char string from 'f','g','m','c', got {match!r}")
        if not isinstance(rotary, bool):
            raise ValueError(f"rotary must be bool, got {rotary!r}")
        if rotary and (dim // heads) % 2 != 0:
            raise ValueError(f"rotary requires even head_dim, got {dim // heads}")

        self.vocab = vocab
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.span = span
        self.experts = experts
        self.hidden = hidden
        self.depth = depth
        self.balance = balance
        self.route = route
        self.topk = topk
        self.lexical = lexical
        self.window = window
        self.first_window = first_window
        self.match = match
        self.rotary = rotary
        if rotary_layers is not None:
            if not rotary or not isinstance(rotary_layers,str) or len(rotary_layers)!=depth or set(rotary_layers)-{'r','n'}:
                raise ValueError("rotary_layers needs rotary=True and exactly one r or n per layer")
        self.rotary_layers = rotary_layers if rotary_layers is not None else ('r' if rotary else 'n')*depth
        if first_window is not None:
            if type(first_window) is not int or not 1 <= first_window <= span:
                raise ValueError("invalid first window")
            idx = torch.arange(span)
            diff = idx[:, None] - idx[None, :]
            self.register_buffer("_local", (diff >= 0) & (diff < first_window), persistent=False)

        if self.rotary:
            pos = torch.arange(span, dtype=torch.float64)
            j = torch.arange(0, self.head_dim, 2, dtype=torch.float64)
            inv_freq = torch.pow(10000.0, -j / float(self.head_dim))
            angles = pos[:, None] * inv_freq[None, :]
            self.register_buffer("_rope_cos", torch.cos(angles), persistent=False)
            self.register_buffer("_rope_sin", torch.sin(angles), persistent=False)

        self.scales = None
        if scales is not None:
            if depth != 3 or not isinstance(scales, dict) or set(scales) != {"count","step","pool"}:
                raise ValueError("scales requires three layers and count, step, pool")
            if type(scales['count']) != int or not 0 <= scales['count'] <= heads:
                raise ValueError("invalid number of coarse heads")
            if type(scales['step']) != int or not 0 < scales['step'] <= span or scales['pool'] not in ('mean','last'):
                raise ValueError("invalid coarse pooling")
            self.scales = scales.copy()
        self.last_phase = last_phase
        if last_phase is not None:
            if not rotary or self.rotary_layers[-1]!='r':
                raise ValueError("last_phase requires a rotary final layer")
            from phase_layout import partition
            rc, rs = partition(self._rope_cos, self._rope_sin, heads, last_phase)
            self.register_buffer("_phase_cos", rc, persistent=False)
            self.register_buffer("_phase_sin", rs, persistent=False)

        # Fixed parameter construction order independent of lexical, balance, match, rotary
        self.tok_emb = nn.Embedding(vocab, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.04)

        pos_init = torch.empty(span, dim)
        nn.init.normal_(pos_init, mean=0.0, std=0.04)
        if self.rotary:
            self.register_buffer("pos_emb", torch.zeros(span, dim), persistent=False)
        else:
            self.pos_emb = nn.Parameter(pos_init)

        self.layers = nn.ModuleList(
            [_MoELayer(dim, heads, experts, hidden) for _ in range(depth)]
        )

        self.layers[-1].content_path = content_path
        self.relation = None
        if relation is not None:
            from relation_route import RelationRoute
            if not isinstance(relation, dict) or set(relation) != {'source', 'feature', 'k'}:
                raise ValueError("relation needs source, feature and k")
            if relation['source'] not in ('f', 'g', 'c'):
                raise ValueError("invalid relation source")
            self.relation = relation.copy()
            self.layers[-1].relation = RelationRoute(dim, experts, relation['k'], relation['feature'])
        self.coupling = coupling
        self.condition = condition
        if coupling is not None:
            from joint_query import BoundQuery
            if condition not in _MATCH_SOURCES:
                raise ValueError("specify a context for the conditional query")
            last = self.layers[-1].attn
            last.q_proj = BoundQuery(last.q_proj, heads, coupling)
        elif condition is not None:
            raise ValueError("unused query condition")
        self.final_norm = _RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

        if self.balance == "bal":
            self.register_buffer("balance_bias", torch.zeros(depth, experts))

    @torch.no_grad()
    def update_balance(self, loads: torch.Tensor) -> None:
        if loads.shape != (self.depth, self.experts):
            raise ValueError(
                f"loads must have shape ({self.depth}, {self.experts}), got {tuple(loads.shape)}"
            )
        if self.balance != "bal":
            return
        target = 1.0 / float(self.experts)
        loads_b = loads.to(device=self.balance_bias.device, dtype=self.balance_bias.dtype)
        self.balance_bias.add_(0.001 * torch.sign(target - loads_b))
        self.balance_bias.sub_(self.balance_bias.mean(dim=-1, keepdim=True))

    def groups(self) -> Dict[str, List[nn.Parameter]]:
        qk: List[nn.Parameter] = []
        vo: List[nn.Parameter] = []
        experts: List[nn.Parameter] = []
        router: List[nn.Parameter] = []
        rest: List[nn.Parameter] = [self.tok_emb.weight]
        if not self.rotary:
            rest.append(self.pos_emb)

        for layer in self.layers:
            qk.extend(layer.attn.q_proj.parameters())
            qk.append(layer.attn.k_proj.weight)
            vo.extend([layer.attn.v_proj.weight, layer.attn.o_proj.weight])
            experts.extend([layer.expert_w1, layer.expert_w2])
            router.append(layer.router.weight)
            if hasattr(layer, 'relation'):
                router.append(layer.relation.weight)
            rest.extend([layer.norm1.weight, layer.norm2.weight])

        rest.extend([self.final_norm.weight, self.lm_head.weight])
        return {
            "qk": qk,
            "vo": vo,
            "experts": experts,
            "router": router,
            "rest": rest,
        }

    def forward(
        self,
        x: torch.Tensor,
        last: bool = False,
        trace: bool = False,
    ) -> Dict[str, torch.Tensor]:
        _, T = x.shape
        h0 = self.tok_emb(x) if self.rotary else self.tok_emb(x) + self.pos_emb[:T].unsqueeze(0)
        h = h0

        layer_aux: List[torch.Tensor] = []
        layer_loads: List[torch.Tensor] = []
        layer_weights: List[torch.Tensor] = []
        layer_scores: List[torch.Tensor] = []
        layer_values: List[torch.Tensor] = []

        last_idx = self.depth - 1
        use_bal = self.balance == "bal"
        rotary_slice = (self._rope_cos[:T], self._rope_sin[:T]) if self.rotary else None

        fine: Optional[torch.Tensor] = None
        context: Optional[torch.Tensor] = None
        q_input: Optional[torch.Tensor] = None
        k_input: Optional[torch.Tensor] = None

        for idx, layer in enumerate(self.layers):
            bias_l = self.balance_bias[idx] if use_bal else None
            v_src = h0 if (self.lexical and idx == last_idx) else None
            q_src: Optional[torch.Tensor] = None
            k_src: Optional[torch.Tensor] = None
            cond = route_need = None
            if idx == last_idx:
                source = self.relation['source'] if self.relation else ""
                need = self.match + (self.condition or "") + source
                context = h
                sources: Dict[str, torch.Tensor] = {"g": context}
                if "f" in need or "m" in need:
                    sources["f"] = fine
                if "m" in need:
                    sources["m"] = (fine + context) / math.sqrt(2.0)
                if "c" in need:
                    sources["c"] = _completed_chunk_mean(context, chunk=4)
                if source:
                    route_need = sources[source]
                q_input = sources[self.match[0]]
                k_input = sources[self.match[1]]
                if self.condition:
                    cond = sources[self.condition]
                if self.match[0] != "g":
                    q_src = q_input
                if self.match[1] != "g":
                    k_src = k_input

            phase = rotary_slice if self.rotary_layers[idx]=='r' else None
            if idx == last_idx and self.last_phase is not None:
                phase = (self._phase_cos[:, :T], self._phase_sin[:, :T])
            h, aux_l, loads_l, weights_l, scores_l, v_l = layer(
                h,
                self.topk,
                bias_l,
                v_source=v_src,
                local_mask=self._local[:T, :T] if idx == 0 and self.first_window else None,
                q_source=q_src,
                k_source=k_src,
                q_condition=cond,
                route_need=route_need,
                scales=self.scales if idx==1 else None,
                rotary=phase,
            )
            if idx == 0:
                fine = h
            layer_aux.append(aux_l)
            layer_loads.append(loads_l)
            if trace:
                layer_weights.append(weights_l)
                layer_scores.append(scores_l)
                layer_values.append(v_l)

        logits = self.lm_head(self.final_norm(h[:, -1, :] if last else h))
        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "aux": torch.stack(layer_aux).mean(),
            "loads": torch.stack(layer_loads, dim=0),
        }
        if trace:
            out["weights"] = torch.stack(layer_weights, dim=2)
            out["scores"] = torch.stack(layer_scores, dim=2)
            out["values"] = torch.stack(layer_values, dim=2)
            out["fine"] = fine
            out["context"] = context
            out["q_input"] = q_input
            out["k_input"] = k_input
            if self.condition:
                out["q_condition"] = cond
        return out
