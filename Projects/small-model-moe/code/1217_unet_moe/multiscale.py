"""Multi-scale per-head QKV and split-input MoE decoder inside the U-Net architecture."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .cross import Cross
    from .split_match import SplitProjection, attend, MODES
else:
    from cross import Cross
    from split_match import SplitProjection, attend, MODES

__all__ = ["MultiScale"]

_QKV_CODES = frozenset({"c", "f", "m", "l"})
_ESRC_CODES = frozenset({"r", "x", "c", "f"})
_FORBIDDEN_PARENT_KWARGS = ("site", "address", "match_init", "source", "carrier", "use")
_OVERRIDE_KEYS = frozenset({"coarse", "weights", "route_coarse", "query_coarse"})


def _check_src(value: object, name: str, valid: frozenset) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if len(value) != 2 or value[0] not in valid or value[1] not in valid:
        raise ValueError(
            f"{name} must be a 2-char string in {sorted(valid)}, got {value!r}"
        )
    return value


class MultiScale(Cross):
    allow_stack=False
    """Cross variant splitting each head's Q/K/V and expert W1 across two resolution sources at fixed MACs."""

    def __init__(
        self,
        *args,
        qsrc: str = "cf",
        ksrc: str = "ff",
        vsrc: str = "ll",
        esrc: str = "rr",
        parts: Sequence[int] = (2, 2, 2),
        competition: Optional[str] = None,
        match_floor: float = 0.125,
        **kwargs,
    ):
        for key in _FORBIDDEN_PARENT_KWARGS:
            if key in kwargs:
                raise TypeError(f"MultiScale does not accept keyword argument {key!r}")

        qsrc_v = _check_src(qsrc, "qsrc", _QKV_CODES)
        ksrc_v = _check_src(ksrc, "ksrc", _QKV_CODES)
        vsrc_v = _check_src(vsrc, "vsrc", _QKV_CODES)
        esrc_v = _check_src(esrc, "esrc", _ESRC_CODES)

        if not isinstance(parts, (tuple, list)) or len(parts) != 3:
            raise ValueError(f"parts must be a list/tuple of 3 ints in 0..4, got {parts!r}")
        parts_t = []
        for idx, p in enumerate(parts):
            if isinstance(p, bool) or not isinstance(p, int):
                raise TypeError(
                    f"parts[{idx}] must be an int (not bool), got {type(p).__name__}"
                )
            if p < 0 or p > 4:
                raise ValueError(f"parts[{idx}] must be in 0..4, got {p}")
            parts_t.append(p)
        p_qk, p_v, p_e = parts_t

        super().__init__(
            *args,
            site="after",
            address="none",
            match_init="free",
            **kwargs,
        )

        if (self.match_head_dim * p_qk) % 4 != 0:
            raise ValueError(
                f"match_head_dim ({self.match_head_dim}) * parts[0] ({p_qk}) must be divisible by 4"
            )
        if (self.value_head_dim * p_v) % 4 != 0:
            raise ValueError(
                f"value_head_dim ({self.value_head_dim}) * parts[1] ({p_v}) must be divisible by 4"
            )
        if (self.hidden * p_e) % 4 != 0:
            raise ValueError(
                f"hidden ({self.hidden}) * parts[2] ({p_e}) must be divisible by 4"
            )

        self.qsrc = qsrc_v
        self.ksrc = ksrc_v
        self.vsrc = vsrc_v
        self.esrc = esrc_v
        self.parts: Tuple[int, int, int] = (p_qk, p_v, p_e)
        self.qk_split = (self.match_head_dim * p_qk) // 4
        self.v_split = (self.value_head_dim * p_v) // 4
        self.expert_split = (self.hidden * p_e) // 4
        self.competition = competition
        self.match_floor = match_floor
        if competition is not None:
            if competition not in MODES or not 0.0 < match_floor <= 1.0:
                raise ValueError((competition, match_floor))
            for name in ("q_proj", "k_proj"):
                proj = getattr(self.dec_attn, name)
                setattr(self.dec_attn, name, SplitProjection(proj, self.read_heads, self.qk_split))

    def _project_split_heads(
        self,
        proj: nn.Linear,
        src0: torch.Tensor,
        src1: torch.Tensor,
        head_dim: int,
        split: int,
    ) -> torch.Tensor:
        if isinstance(proj, SplitProjection):
            return proj(src0, src1)
        if split == head_dim or src0 is src1:
            return proj(src0)
        if split == 0:
            return proj(src1)

        B, T, D = src0.shape
        H_r = self.read_heads
        w = proj.weight.view(H_r, head_dim, D)
        w0 = w[:, :split, :].reshape(H_r * split, D)
        w1 = w[:, split:, :].reshape(H_r * (head_dim - split), D)
        y0 = F.linear(src0, w0).view(B, T, H_r, split)
        y1 = F.linear(src1, w1).view(B, T, H_r, head_dim - split)
        return torch.cat((y0, y1), dim=-1).reshape(B, T, H_r * head_dim)

    def _run_multiscale_moe(
        self,
        X: torch.Tensor,
        C_route: torch.Tensor,
        expert_left: Optional[torch.Tensor],
        expert_right: Optional[torch.Tensor],
        weights_ov: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weights, scores, aux, loads = self._compute_inside_router(X, C_route)
        if weights_ov is not None:
            weights = weights_ov.to(dtype=weights.dtype)

        B, T, D = X.shape
        E = self.experts
        n_tokens = B * T
        s_e = self.expert_split

        if s_e == self.hidden or (s_e > 0 and expert_left is expert_right):
            assert expert_left is not None
            x_exp = expert_left.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
            h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
        elif s_e == 0:
            assert expert_right is not None
            x_exp = expert_right.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
            h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
        else:
            assert expert_left is not None and expert_right is not None
            xl_exp = expert_left.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
            xr_exp = expert_right.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
            h_left = torch.bmm(xl_exp, self.expert_w1[:, :, :s_e])
            h_right = torch.bmm(xr_exp, self.expert_w1[:, :, s_e:])
            h_exp = F.gelu(torch.cat((h_left, h_right), dim=-1))

        y_exp = torch.bmm(h_exp, self.expert_w2).transpose(0, 1).reshape(B, T, E, D)
        delta = (y_exp * weights.to(dtype=y_exp.dtype).unsqueeze(-1)).sum(dim=-2)
        return delta, weights, scores, aux, loads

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
        route_coarse_ov: Optional[torch.Tensor] = None
        query_coarse_ov: Optional[torch.Tensor] = None
        if override is not None:
            if not isinstance(override, dict):
                raise TypeError(
                    f"override must be a dict or None, got {type(override).__name__}"
                )
            unknown = set(override.keys()) - _OVERRIDE_KEYS
            if unknown:
                raise ValueError(
                    f"Unknown override keys {sorted(unknown)}; "
                    f"expected subset of {sorted(_OVERRIDE_KEYS)}"
                )
            for key_name, expected_shape in (
                ("coarse", (B, T, self.dim)),
                ("weights", (B, T, self.experts)),
                ("route_coarse", (B, T, self.dim)),
                ("query_coarse", (B, T, self.dim)),
            ):
                if key_name in override:
                    t_in = override[key_name]
                    if not isinstance(t_in, torch.Tensor) or not t_in.is_floating_point():
                        raise TypeError(
                            f"override[{key_name!r}] must be a floating-point Tensor"
                        )
                    if t_in.device != device:
                        raise ValueError(
                            f"override[{key_name!r}] device ({t_in.device}) must match model device ({device})"
                        )
                    if t_in.shape != expected_shape:
                        raise ValueError(
                            f"override[{key_name!r}] shape {tuple(t_in.shape)} must match {expected_shape}"
                        )
                    if key_name == "coarse":
                        coarse_ov = t_in
                    elif key_name == "weights":
                        weights_ov = t_in
                    elif key_name == "route_coarse":
                        route_coarse_ov = t_in
                    else:
                        query_coarse_ov = t_in

        # 1. Token & positional embeddings
        tok = self.tok_emb(x)
        if self.refine is not None and hasattr(self.refine,'phrase'):
            tok = self.refine.adapt(tok,x)
        h0 = tok + self.pos_emb[:T].unsqueeze(0)

        # 2. Fine + Coarse U-Net trunk (identical to Cross)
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
        C_route = C if route_coarse_ov is None else route_coarse_ov.to(dtype=C.dtype)

        if self.refine is not None and self.refine.combination is not None:
            assert query_coarse_ov is None and self.qsrc[0]=='c'
            M,query_coarse_ov=self.refine.shifted(M,C,tok)

        # 3. Multi-scale Q, K, V projections and single causal SDPA
        raw_qkv = {"c": C, "f": F_seq, "m": M, "l": h0}
        normed_qkv: Dict[str, torch.Tensor] = {}

        def _qkv_src(code: str, *, is_q: bool = False) -> torch.Tensor:
            if is_q and code == "c" and query_coarse_ov is not None:
                if "qc" not in normed_qkv:
                    normed_qkv["qc"] = self.dec_attn_norm(
                        query_coarse_ov.to(dtype=C.dtype)
                    )
                return normed_qkv["qc"]
            if code not in normed_qkv:
                normed_qkv[code] = self.dec_attn_norm(raw_qkv[code])
            return normed_qkv[code]

        q_s0 = _qkv_src(self.qsrc[0], is_q=True)
        q_s1 = _qkv_src(self.qsrc[1], is_q=True)
        k_s0 = _qkv_src(self.ksrc[0])
        k_s1 = _qkv_src(self.ksrc[1])
        v_s0 = _qkv_src(self.vsrc[0])
        v_s1 = _qkv_src(self.vsrc[1])

        q = self._project_split_heads(
            self.dec_attn.q_proj, q_s0, q_s1, self.match_head_dim, self.qk_split
        )
        if self.sharp != 1.0:
            q = q * self.sharp
        k = self._project_split_heads(
            self.dec_attn.k_proj, k_s0, k_s1, self.match_head_dim, self.qk_split
        )
        v = self._project_split_heads(
            self.dec_attn.v_proj, v_s0, v_s1, self.value_head_dim, self.v_split
        )

        H_r = self.read_heads
        qh = q.reshape(B, T, H_r, self.match_head_dim).transpose(1, 2)
        kh = k.reshape(B, T, H_r, self.match_head_dim).transpose(1, 2)
        vh = v.reshape(B, T, H_r, self.value_head_dim).transpose(1, 2)

        if self.competition is None:
            read = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        else:
            read, alignment = attend(qh, kh, vh, self.qk_split, self.competition, self.match_floor, trace)
        read = read.transpose(1, 2).reshape(B, T, self.value_width)
        attn_delta = self.dec_attn.o_proj(read)
        h_attn = M + attn_delta
        if self.refine is not None:
            assert self.esrc=='rr' and self.separate and self.destination=='full' and self.choice is None
            original_read=attn_delta
            dr=self.refine(original_read,F_seq,C,self.dec_moe_norm(h_attn),tok)
            from flow import split_update
            h_attn,attn_delta,X=split_update(self,h_attn,original_read,dr)
            C_route=C_route.detach()
        else:
            X = self.dec_moe_norm(h_attn)
        # 4. Split-input MoE
        raw_e = {"r": attn_delta, "c": C, "f": F_seq}
        normed_e: Dict[str, torch.Tensor] = {"x": X}

        def _e_src(code: str) -> torch.Tensor:
            if code not in normed_e:
                normed_e[code] = self.dec_moe_norm(raw_e[code])
            return normed_e[code]

        need_left = self.expert_split > 0 or trace
        need_right = self.expert_split < self.hidden or trace
        expert_left = _e_src(self.esrc[0]) if need_left else None
        expert_right = _e_src(self.esrc[1]) if need_right else None

        delta, weights, scores, aux, loads = self._run_multiscale_moe(
            X, C_route, expert_left, expert_right, weights_ov
        )
        h_out = h_attn + delta
        if self.refine is not None:
            from flow import merge_update
            h_out=merge_update(self,h_out,dr)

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
            assert expert_left is not None and expert_right is not None
            out["fine"] = F_seq
            out["coarse"] = C
            out["merged"] = M
            out["attention"] = h_attn
            out["weights"] = weights
            out["delta"] = delta
            out["scores"] = scores
            out["q"] = q
            out["k"] = k
            out["v"] = v
            out["read"] = read
            if self.competition is not None:
                out["alignment"] = alignment
            out["route_input"] = self._route_input(X, C_route)
            if self.refine is not None:
                out["refinement"]=dr
                out["original_read"]=original_read
            out["expert_left"] = expert_left
            out["expert_right"] = expert_right
        return out
