from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .pyramid import _check_choice, _rms_norm_no_param
    from .ranked import Ranked
except ImportError:
    from pyramid import _check_choice, _rms_norm_no_param
    from ranked import Ranked

__all__ = ["Cross"]

_SOURCE_CHARS = frozenset({"m", "f", "c"})
_USE_MODES = frozenset({"state", "read", "skip", "parent"})
_CROSS_OVERRIDE_KEYS = frozenset({"coarse", "weights", "route_coarse"})


def _check_source(source: object) -> str:
    if not isinstance(source, str):
        raise TypeError(f"source must be a str, got {type(source).__name__}")
    if len(source) != 2 or source[0] not in _SOURCE_CHARS or source[1] not in _SOURCE_CHARS:
        raise ValueError(
            f"source must be a 2-char string with chars in {sorted(_SOURCE_CHARS)}, got {source!r}"
        )
    return source


class Cross(Ranked):
    """Ranked variant decoupling Q/K source scales and MoE routing vs expert inputs."""

    allow_stack=True

    def __init__(
        self,
        *args,
        source: str = "mm",
        use: str = "state",
        cue: Optional[dict] = None,
        guide: Optional[dict] = None,
        bias_blocks: Optional[dict] = None,
        age: Optional[dict] = None,
        shared_v: bool = False,
        query_paths: Optional[str] = None,
        **kwargs,
    ):
        source_v = _check_source(source)
        use_v = _check_choice(use, "use", _USE_MODES)

        super().__init__(*args, **kwargs)

        if use_v == "read" and self.site != "after":
            raise ValueError(
                f"use='read' is only allowed with site='after', got site={self.site!r}"
            )
        if use_v in ("skip", "parent") and self.site == "after":
            raise ValueError(
                f"use={use_v!r} is only allowed with pre-attention sites (not 'after')"
            )

        self.refine = None
        self.role_gain = None
        self.choice = None
        self.cue = None
        if cue is not None:
            from cue import Cue
            assert self.site == "after" and self.route == "flat"
            self.cue = Cue(self.dim, self.span, **cue)
        if guide is not None:
            assert set(guide)=={'query','key','value','mode'}
            assert guide['mode'] in ('scale','add','fscale','candidate')
            assert self.site=='after'
        self.shared_v=shared_v
        if shared_v:
            assert self.front=='attention' and self.site=='after' and self.value_width==self.dim
        self.age_mix=None
        if age is not None:
            assert self.site=='after' and self.address=='none' and bias_blocks is None
            from age_mix import AgeMix
            self.age_mix=AgeMix(self.dim,self.read_heads,**age)
        self.guide=guide
        self.bias_blocks = bias_blocks
        if self.trunk=="stack":
            assert self.route=='flat' and not self.phase and bias_blocks is None
        if bias_blocks is not None:
            assert self.site=='after' and self.trunk=='unet' and not self.phase
            assert bias_blocks['source'] in {'coarse','fine','last','word','merged','mix'}
            assert self.match_width==self.value_width
        self.query_paths = query_paths
        if query_paths is not None:
            from joint_query import BoundQuery
            _check_source(query_paths)
            if not (source_v == "mf" and self.match_width == self.dim and self.trunk == "unet"
                    and self.site == "after" and self.address == "none" and guide is None and bias_blocks is None):
                raise ValueError("query_paths uses a full-width U-Net with fine keys")
            self.dec_attn.q_proj = BoundQuery(self.dec_attn.q_proj, self.read_heads, "stack")
        self.source = source_v
        self.use = use_v

    def groups(self):
        bundles = super().groups()
        if self.age_mix is not None:
            bundles['router'].extend(self.age_mix.parameters())
        if self.refine is not None:
            bundles["vo"].extend(self.refine.parameters())
        if self.choice is not None:
            bundles["router"].extend(self.choice.parameters())
        if self.cue is not None:
            bundles["router"].extend(self.cue.parameters())
        if self.role_gain is not None:
            bundles["router"].extend(self.role_gain.parameters())
        return bundles

    def _select_source(
        self, code: str, M: torch.Tensor, F_seq: torch.Tensor, C: torch.Tensor
    ) -> torch.Tensor:
        if code == "m":
            return M
        if code == "f":
            return F_seq
        return C

    def _run_cross_moe(
        self,
        X: torch.Tensor,
        C_route: torch.Tensor,
        expert_in: torch.Tensor,
        weights_ov: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = expert_in.shape
        weights, scores, aux, loads = self._compute_inside_router(X, C_route)
        if weights_ov is not None:
            weights = weights_ov.to(dtype=weights.dtype)

        n_tokens = B * T
        x_exp = expert_in.reshape(n_tokens, self.dim).unsqueeze(0).expand(
            self.experts, n_tokens, self.dim
        )
        h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
        y_exp = torch.bmm(h_exp, self.expert_w2).transpose(0, 1).reshape(
            B, T, self.experts, self.dim
        )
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
        if override is not None:
            if not isinstance(override, dict):
                raise TypeError(
                    f"override must be a dict or None, got {type(override).__name__}"
                )
            unknown = set(override.keys()) - _CROSS_OVERRIDE_KEYS
            if unknown:
                raise ValueError(
                    f"Unknown override keys {sorted(unknown)}; "
                    f"expected subset of {sorted(_CROSS_OVERRIDE_KEYS)}"
                )
            for key_name, expected_shape in (
                ("coarse", (B, T, self.dim)),
                ("weights", (B, T, self.experts)),
                ("route_coarse", (B, T, self.dim)),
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
                    else:
                        route_coarse_ov = t_in

        # 1. Token & positional embeddings
        tok = self.tok_emb(x)
        value_revision=None
        gated_tok=None
        v_now=None
        bridge=0.
        if self.refine is not None and hasattr(self.refine,'delivery_net'):
            assert self.site=='after' and self.carrier=='lexical'
            assert self.guide is None and self.bias_blocks is None
            net=self.refine.delivery_net
            now,older,valid_edit=net(tok)
            bridge=net.bridge
            if net.gate:gated_tok=tok+valid_edit
            v_now=now+self.pos_emb[:T].unsqueeze(0)
            value_revision=(self.dec_attn_norm(older+self.pos_emb[:T].unsqueeze(0)),1)
        if self.refine is not None and hasattr(self.refine,'phrase'):
            bridge=self.refine.bridge
            if self.refine.delivery=="input":
                if self.refine.lag!="current" and not last:
                    raise ValueError("lagged remap only supports a single terminal prediction on a full input prefix")
                tok = self.refine.adapt(tok,x)
            else:
                assert self.site=="after" and self.carrier=="lexical"
                assert self.guide is None and self.bias_blocks is None
                age={"current":0,"previous":1,"earlier":2}[self.refine.lag]
                late=self.refine.adapt(tok,x)
                # Only delayed attention receives the unaligned alternative.
                # The context at i may use an edit for i-age, never for a newer token.
                value_revision=(self.dec_attn_norm(late+self.pos_emb[:T].unsqueeze(0)),age)
                valid_edit=F.pad(late-tok,(0,0,age,0))[:,:T]
                if self.refine.delivery=="value_gate":gated_tok=tok+valid_edit
        h0 = tok + self.pos_emb[:T].unsqueeze(0)

        # 2. Fine + Coarse U-Net trunk
        win_mask = self._window_mask[:T, :T] if self.trunk=="unet" else None
        first_value=None
        if self.shared_v:
            F_seq,first_value=self.fine_block(h0,attn_mask=win_mask,return_value=True)
        else:
            F_seq = self.fine_block(h0, attn_mask=win_mask)
        G = self._pool_blocks(F_seq) if self.trunk=="unet" else F_seq
        raw_blocks = G
        for block in self.coarse_blocks:
            G = block(G, attn_mask=None)
        if self.trunk=="unet":
            G_ext = torch.cat((G.new_zeros((B, 1, self.dim)), G), dim=1)
            C = G_ext[:, self._up_idx[:T], :]
        else:
            C=G
        if coarse_ov is not None:
            C = coarse_ov.to(dtype=F_seq.dtype)
        M = (F_seq + C) * (1.0 / math.sqrt(2.0)) if self.trunk=="unet" else C
        C_route = C if route_coarse_ov is None else route_coarse_ov.to(dtype=C.dtype)

        # Causal local address vectors (U, W)
        uq: Optional[torch.Tensor] = None
        uk: Optional[torch.Tensor] = None
        if self.address == "token":
            uq, uk = self.address_net(_rms_norm_no_param(tok))
        elif self.address == "fine":
            uq, uk = self.address_net(_rms_norm_no_param(F_seq))

        # Source base vectors: P (Q), S (K), R (V)
        P = self._select_source(self.source[0], M, F_seq, C)
        S = self._select_source(self.source[1], M, F_seq, C)
        if self.carrier == "merged":
            R = M
        elif self.carrier == "fine":
            R = F_seq
        else:  # self.carrier == "lexical"
            R = h0 if v_now is None else v_now

        if self.guide is not None:
            g=self.guide
            signal=_rms_norm_no_param(F_seq if g['mode']=='fscale' else C)
            def mod(t,alpha):
                if not alpha:return t
                f=_rms_norm_no_param(t)
                if g['mode']=='add':return f+alpha*signal
                if g['mode']=='candidate':
                    return f+alpha*signal*torch.sigmoid(f*signal)
                return f*(1.+alpha*torch.tanh(signal))
            P=mod(P,g['query']);S=mod(S,g['key']);R=mod(R,g['value'])
        if value_revision is not None and bridge:
            base=M.detach().float().square().mean(-1,keepdim=True).sqrt()
            size=tok.detach().float().square().mean(-1,keepdim=True).clamp_min(1.e-6).sqrt()
            M=M+bridge*base/size*valid_edit
        if self.refine is not None and self.refine.combination is not None:
            M,P=self.refine.shifted(M,P,tok)
        # 3 & 4. Decoder attention and MoE by site & use
        if self.site == "after":
            q_in = self.dec_attn_norm(P)
            k_in = q_in if S is P else self.dec_attn_norm(S)
            if R is P:
                v_in = q_in
            elif R is S:
                v_in = k_in
            else:
                v_in = self.dec_attn_norm(R)

            query_condition = None
            if self.query_paths is not None:
                choices = {"m": q_in, "f": k_in}
                if "c" in self.query_paths:
                    choices["c"] = self.dec_attn_norm(C)
                q_in, query_condition = (choices[x] for x in self.query_paths)
            mask=None
            if self.bias_blocks is not None:
                # A completed block can only be used as a key once its last
                # token is in the prefix. C at its first token is too early.
                from block_bias import prior
                cfg=self.bias_blocks
                src=cfg['source']
                if src=='coarse':
                    z=G
                elif src=='fine':
                    z=raw_blocks
                elif src=='mix':
                    z=G+raw_blocks
                else:
                    h={'word':h0,'last':F_seq,'merged':M}[src]
                    z=F.pad(h,(0,0,0,(-T)%self.stride))[:,self.stride-1::self.stride]
                z=self.dec_attn_norm(z)
                def heads(v):
                    return v.reshape(B,-1,self.read_heads,self.match_head_dim).transpose(1,2)
                cq,ck=heads(self.dec_attn.q_proj(z)),heads(self.dec_attn.k_proj(z))
                mask=prior(cq,ck,T,self.stride,gain=cfg['gain'],mode=cfg['mode'])
            channel_gain=None
            if self.role_gain is not None:
                channel_gain,code=self.role_gain(C,F_seq,M,trace=trace)
            q, k, v, read, attn_delta = self._run_bound_decoder_attn(
                q_in, k_in, v_in, uq, uk, mask, value_revision,
                (F_seq,C) if self.age_mix is not None else None, first_value,
                channel_gain, query_condition
            )
            original_read = attn_delta
            if self.choice is not None:
                z0 = self.dec_moe_norm(M + attn_delta)
                u = self.refine.gate_input(F_seq, C, z0, attn_delta, tok)
                mixed, selector, _, strength = self.choice(M, u.detach() if self.selector_stop else u, trace=True)
                if self.selector_stop:
                    mixed = M + (mixed-M).detach()
                M = mixed
            h_attn = M + attn_delta
            X = self.dec_moe_norm(h_attn)
            if self.refine is not None:
                dr = self.refine(attn_delta, F_seq, C, X, tok if gated_tok is None else gated_tok)
                if getattr(self,"separate",False):
                    C_route = C_route.detach()
                    from flow import split_update
                    h_attn,attn_delta,X=split_update(self,h_attn,attn_delta,dr)
                elif self.destination in ("full","read"):
                    attn_delta = attn_delta + dr
                    h_attn = M + attn_delta
                if not getattr(self,'separate',False) and self.destination in ("full","router"):
                    X = self.dec_moe_norm(h_attn if self.destination == "full" else h_attn + dr)
            expert_in = X if self.use == "state" else self.dec_moe_norm(attn_delta)
            if self.cue is not None:
                X, cue_weights = self.cue(F_seq, C_route, X, tok, trace=True)
            if hasattr(self, "channel_moe"):
                delta, weights, scores, aux, loads = self.channel_moe(
                    X, C_route, expert_in, F_seq, M, h0, weights_ov
                )
            else:
                delta, weights, scores, aux, loads = self._run_cross_moe(
                    X, C_route, expert_in, weights_ov
                )
            h_out = h_attn + delta
            if getattr(self,'separate',False):
                from flow import merge_update
                h_out=merge_update(self,h_out,dr)
        else:
            X = self.dec_moe_norm(M)
            if self.use == "state":
                expert_in = X
            elif self.use == "skip":
                expert_in = self.dec_moe_norm(F_seq)
            else:  # self.use == "parent"
                expert_in = self.dec_moe_norm(C)

            delta, weights, scores, aux, loads = self._run_cross_moe(
                X, C_route, expert_in, weights_ov
            )

            add_q = self.site in ("qk", "both", "q")
            add_k = self.site in ("qk", "both", "k")
            add_v = self.site in ("vo", "both")

            q_in = self.dec_attn_norm(P + delta if add_q else P)
            if (S is P) and (add_k == add_q):
                k_in = q_in
            else:
                k_in = self.dec_attn_norm(S + delta if add_k else S)

            if (R is P) and (add_v == add_q):
                v_in = q_in
            elif (R is S) and (add_v == add_k):
                v_in = k_in
            else:
                v_in = self.dec_attn_norm(R + delta if add_v else R)

            q, k, v, read, attn_delta = self._run_bound_decoder_attn(
                q_in, k_in, v_in, uq, uk
            )
            h_attn = M + attn_delta
            h_out = M + delta + attn_delta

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
            if self.cue is not None:
                out["cue_weights"] = cue_weights
            if self.refine is not None:
                out["refinement"] = dr
                out["original_read"] = original_read
                if self.choice is not None:
                    out["selector"] = selector
                    out["strength"] = strength
            if self.role_gain is not None:
                out["gain"] = channel_gain
                out["code"] = code
            out["fine"] = F_seq
            out["coarse"] = C
            out["merged"] = M
            out["attention"] = h_attn
            out["weights"] = weights
            out["delta"] = delta
            out["scores"] = scores
            if self.bias_blocks is not None:out['block_mask']=mask
            out["q"] = q
            out["k"] = k
            out["v"] = v
            out["read"] = read
            if self.address != "none":
                out["uq"] = uq
                out["uk"] = uk
            out["expert_input"] = expert_in
            out["route_input"] = self._route_input(X, C_route)
        return out
