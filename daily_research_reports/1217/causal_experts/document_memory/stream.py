from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from expert import Predictor
from model import _apply_rope

_PREDICTOR_ARMS = frozenset({"dense", "one", "grid1", "gridpast1", "gridpast"})
_HYBRID_SPACES = frozenset({"p60", "p67", "p0", "w4"})
_HYBRID_MODES = frozenset({"learn", "always", "prob"})
_STUDY_KINDS = frozenset({"static", "count", "center", "post", "surprise", "signal", "select"})
_STUDY_SUBS = frozenset({"dense", "gridpast1", "gridpast"})
_STUDY_RMS_EPS = 1e-5


def _get_hybrid_cls():
    """Lazily import Hybrid so Predictor-only bundles without hybrid.py stay usable."""
    try:
        from hybrid import Hybrid
    except ImportError:
        return None
    return Hybrid


def _get_study_cls():
    """Lazily import Study so Predictor-only bundles without study.py stay usable."""
    try:
        from study import Study
    except ImportError:
        return None
    return Study


class Decoder:
    """Incremental O(T)-per-step KV-cached online decoder for eval-mode Predictor, Hybrid, and Study.

    Supports:
    - Exact ``Predictor`` with arm in ``('dense', 'one', 'grid1', 'gridpast1', 'gridpast')``.
    - Exact ``Hybrid`` with ``sub='gridpast1'``, window in ``('p60', 'p67', 'p0', 'w4')``,
      strength mode in ``('learn', 'always', 'prob')``, and ``editors >= 0``.
    - Exact ``Study`` with kind in ``('static', 'count', 'center', 'post', 'surprise', 'signal', 'select')``,
      ``sub`` in ``('dense', 'gridpast1', 'gridpast')``, and any valid ``E`` dividing ``K``.

    Caches rotated per-layer K/V, projected memory keys ``mem_k([h_t, h_{t-1}])``,
    previous-step unedited public log-probs and pre-feedback attention, plus
    lightweight per-step state for Hybrid or Study without materializing any
    ``T x T`` or ``V x T`` matrix.
    """

    def __init__(
        self,
        model: Predictor,
        batch_size: int,
        bias: float = 0.0,
        edit: bool = True,
    ) -> None:
        is_predictor = type(model) is Predictor
        hybrid_cls = None if is_predictor else _get_hybrid_cls()
        is_hybrid = hybrid_cls is not None and type(model) is hybrid_cls
        study_cls = None if (is_predictor or is_hybrid) else _get_study_cls()
        is_study = study_cls is not None and type(model) is study_cls
        if not (is_predictor or is_hybrid or is_study):
            raise TypeError(
                f"Decoder requires an exact Predictor, Hybrid, or Study instance, got {type(model).__name__}"
            )
        if model.training:
            raise RuntimeError("Decoder requires model in eval mode")
        if hasattr(model, "compatibility"):
            raise ValueError("Decoder does not support custom compatibility hooks")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(float(bias)):
            raise ValueError(f"bias must be a finite real number, got {bias!r}")
        if not isinstance(edit, bool):
            raise TypeError(f"edit must be a bool, got {type(edit).__name__}")

        if is_predictor:
            if model.arm not in _PREDICTOR_ARMS:
                raise ValueError(
                    f"unsupported Predictor arm {model.arm!r}; expected one of {sorted(_PREDICTOR_ARMS)}"
                )
            if any(getattr(b.attn, "lookback", None) is not None for b in model.blocks):
                raise ValueError("Decoder does not support sliding-window lookback on Predictor")
            kv_starts = tuple(0 for _ in range(model.span))
        elif is_hybrid:
            arm_parts = model.arm.split("_")
            if len(arm_parts) != 6 or arm_parts[0] != "hybrid":
                raise ValueError(f"unsupported Hybrid arm {model.arm!r}")
            _, _, _, space, mode, sub = arm_parts
            if sub != "gridpast1":
                raise ValueError(f"Decoder supports Hybrid sub='gridpast1' only, got {sub!r}")
            if space not in _HYBRID_SPACES:
                raise ValueError(
                    f"unsupported Hybrid window {space!r}; expected one of {sorted(_HYBRID_SPACES)}"
                )
            if mode not in _HYBRID_MODES:
                raise ValueError(
                    f"unsupported Hybrid mode {mode!r}; expected one of {sorted(_HYBRID_MODES)}"
                )
            if model.limited:
                span_at = model.span_at.detach().cpu().tolist()
                kv_starts = tuple(t - int(span_at[t]) for t in range(model.span))
            else:
                kv_starts = tuple(0 for _ in range(model.span))
        else:
            arm_parts = model.arm.split("_")
            if len(arm_parts) != 5 or arm_parts[0] != "study":
                raise ValueError(f"unsupported Study arm {model.arm!r}")
            _, kind, e_str, k_str, sub = arm_parts
            if kind not in _STUDY_KINDS:
                raise ValueError(
                    f"unsupported Study kind {kind!r}; expected one of {sorted(_STUDY_KINDS)}"
                )
            if sub not in _STUDY_SUBS:
                raise ValueError(
                    f"unsupported Study sub {sub!r}; expected one of {sorted(_STUDY_SUBS)}"
                )
            if (
                not e_str.isdigit()
                or e_str.startswith("0")
                or not k_str.isdigit()
                or k_str.startswith("0")
                or int(k_str) % int(e_str) != 0
            ):
                raise ValueError(f"invalid Study E/K configuration in arm {model.arm!r}")
            if any(getattr(b.attn, "lookback", None) is not None for b in model.blocks):
                raise ValueError("Decoder does not support sliding-window lookback on Study")
            kv_starts = tuple(0 for _ in range(model.span))

        self.model = model
        self.batch_size = batch_size
        self.bias = float(bias)
        self.edit_enabled = edit
        self._is_hybrid = is_hybrid
        self._has_editor = is_hybrid and int(model.editors) > 0
        self._is_study = is_study
        self._study_kind: Optional[str] = model.study_kind if is_study else None
        self._study_needs_prev_base = is_study and self._study_kind in (
            "center",
            "post",
            "surprise",
            "signal",
            "select",
        )
        self._study_needs_prev_mem = (
            is_study
            and model.parts > 0
            and self._study_kind in ("post", "surprise", "signal", "select")
        )
        self._kv_starts: tuple[int, ...] = kv_starts
        self._pos = 0

        # Exposed diagnostics for Hybrid and Study (updated every step; cleared on reset()).
        self.edit_gate: Optional[torch.Tensor] = None
        self.edit_amount: Optional[torch.Tensor] = None
        self.study_gate: Optional[torch.Tensor] = None
        self.study_strength: Optional[torch.Tensor] = None

        self._device = model.tok_emb.weight.device
        self._weight_dtype = model.tok_emb.weight.dtype
        bsz = self.batch_size
        span = model.span

        # Pre-allocate Transformer KV cache: [layers, B, heads, span, head_dim].
        self._k_cache = torch.zeros(
            (model.layers, bsz, model.heads, span, model.head_dim),
            dtype=self._weight_dtype,
            device=self._device,
        )
        self._v_cache = torch.zeros(
            (model.layers, bsz, model.heads, span, model.head_dim),
            dtype=self._weight_dtype,
            device=self._device,
        )
        self._caches: list[torch.Tensor] = [self._k_cache, self._v_cache]

        has_prev_base = False
        if model.parts > 0:
            self._tokens = torch.zeros((bsz, span), dtype=torch.long, device=self._device)
            self._h_prev = torch.zeros(
                (bsz, model.dim),
                dtype=self._weight_dtype,
                device=self._device,
            )
            self._mem_k_cache = torch.zeros(
                (bsz, model.parts, span, model.part_dim),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.extend([self._tokens, self._h_prev, self._mem_k_cache])

            if model.feedback:
                self._prev_base = torch.zeros(
                    (bsz, model.vocab),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._prev_a = torch.zeros(
                    (bsz, model.parts, span),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.extend([self._prev_base, self._prev_a])
                has_prev_base = True

        if self._has_editor:
            self._sel_cache = torch.zeros(
                (bsz, span, int(model.editors) + 1),
                dtype=torch.float32,
                device=self._device,
            )
            self._caches.append(self._sel_cache)

        if self._is_study:
            if self._study_kind != "static":
                self._study_s = torch.zeros(
                    (bsz, int(model.study_dim)),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.append(self._study_s)
            if self._study_needs_prev_base and not has_prev_base:
                self._prev_base = torch.zeros(
                    (bsz, model.vocab),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.append(self._prev_base)
            if self._study_needs_prev_mem:
                self._study_prev_gate = torch.zeros(
                    (bsz, model.parts + 1),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._study_prev_a = torch.zeros(
                    (bsz, model.parts, span),
                    dtype=torch.float32,
                    device=self._device,
                )
                self._caches.extend([self._study_prev_gate, self._study_prev_a])

    @property
    def pos(self) -> int:
        """Number of tokens decoded so far."""
        return self._pos

    def reset(self) -> None:
        """Reset decode position, zero all pre-allocated caches, and clear diagnostics."""
        self._pos = 0
        self.edit_gate = None
        self.edit_amount = None
        self.study_gate = None
        self.study_strength = None
        for buf in self._caches:
            buf.zero_()

    def cache_bytes(self) -> int:
        """Total size in bytes of decoder cache tensors only."""
        return sum(buf.numel() * buf.element_size() for buf in self._caches)

    def _validate_step_token(self, token: torch.Tensor) -> None:
        if self.model.training:
            raise RuntimeError("Decoder.step() requires model in eval mode")
        if self._pos >= self.model.span:
            raise ValueError(f"sequence length exceeds model span ({self.model.span})")
        if not isinstance(token, torch.Tensor) or token.dtype != torch.long:
            raise TypeError("token must be a torch.long tensor")
        if token.shape != (self.batch_size,):
            raise ValueError(
                f"token must have shape {(self.batch_size,)}, got {tuple(token.shape)}"
            )
        if token.device != self._device:
            raise ValueError(
                f"token device {token.device} does not match model device {self._device}"
            )
        if not self.model.trusted_inputs:
            min_v = int(token.min().item())
            max_v = int(token.max().item())
            if min_v < 0 or max_v >= self.model.vocab:
                raise ValueError(
                    f"token IDs must be in [0, {self.model.vocab - 1}], got [{min_v}, {max_v}]"
                )

    def _grid_last_row(self, t: int) -> torch.Tensor:
        """Compute row t of the causal 9x9 repeat-event convolution in O(T) time/memory."""
        seq_len = t + 1
        toks = self._tokens[:, :seq_len]  # [B, L]
        r_start = max(0, t - 8)
        n_valid = t - r_start + 1
        pad_top = 9 - n_valid

        r_idx = torch.arange(r_start, seq_len, device=self._device)
        c_idx = torch.arange(seq_len, device=self._device)
        strict_lower = c_idx[None, :] < r_idx[:, None]  # [n_valid, L]
        strip = (toks[:, r_start:seq_len, None] == toks[:, None, :]) & strict_lower[None, :, :]
        if pad_top > 0:
            strip = F.pad(strip, (0, 0, pad_top, 0), value=False)  # [B, 9, L]

        with torch.autocast(device_type=self._device.type, enabled=False):
            return F.conv2d(
                strip[:, None].float(),
                16.0 * self.model.offsets.float(),
                padding=(0, 4),
            ).squeeze(2)  # [B, E, L]

    def _apply_editor_step(
        self,
        t: int,
        h_t: torch.Tensor,
        raw_t: torch.Tensor,
        base_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute single-step low-rank vocabulary revision using row t of coverage."""
        seq_len = t + 1
        editor = self.model.editor
        s_vis = self._sel_cache[:, :seq_len, :]  # [B, L, n+1] FP32
        w_t = self.model.coverage[t, :seq_len].float()  # [L] FP32

        odds = torch.logsumexp(s_vis + w_t[None, :, None], dim=1)  # [B, n+1]
        edit_gate = odds.softmax(dim=-1)  # [B, n+1]

        if editor.mode == "learn":
            amount = editor.fraction(h_t).float().sigmoid()  # [B, 1]
        elif editor.mode == "prob":
            amount = base_t.amax(dim=-1, keepdim=True).exp()  # [B, 1]
        else:  # "always"
            amount = torch.ones_like(edit_gate[:, :1])

        with torch.autocast(device_type=self._device.type, enabled=False):
            q_ed = base_t.exp() @ editor.left.float()  # [B, k]
            w_ed = (q_ed[:, None, :] * edit_gate[:, 1:, None]).flatten(-2)  # [B, n*k]
            delta = 16.0 * (w_ed @ editor.right.float().flatten(0, 1))  # [B, V]
            adjusted = raw_t + amount * (delta + editor.cap * edit_gate[:, :1] * raw_t)
            revised_public = adjusted.log_softmax(dim=-1).exp()

        return revised_public, edit_gate, amount

    def _apply_study_step(
        self,
        t: int,
        token: torch.Tensor,
        h_t: torch.Tensor,
        raw_t: torch.Tensor,
        base_t: torch.Tensor,
    ) -> torch.Tensor:
        """Advance Study causal state for step t and return public probs (revised if edit_enabled)."""
        m = self.model
        bsz = self.batch_size
        kind = self._study_kind
        strength_t: Optional[torch.Tensor] = None

        if kind == "static":
            s_t = m.study_static(h_t).float()  # [B, K]
        else:
            u_x = F.embedding(token, m.study_u).float()  # [B, K]
            if kind == "count" or t == 0:
                d_t = u_x
            else:
                prev = self._prev_base  # [B, V] unedited base_{t-1}
                p_prev = prev.exp()
                err = u_x
                if kind != "signal":
                    expected = torch.matmul(
                        p_prev.to(dtype=m.study_u.dtype), m.study_u
                    ).float()
                    err = err - expected

                if kind in ("surprise", "signal", "select"):
                    observed = prev.gather(-1, token[:, None])  # [B, 1]
                    excess = (p_prev * prev).sum(dim=-1, keepdim=True) - observed  # [B, 1]
                    if kind == "select":
                        strength_t = (
                            m.write_slope.float() * (excess - m.write_threshold.float())
                        ).sigmoid()  # [B, E]
                    else:
                        strength_t = (
                            (2.0 * (excess - 1.5))
                            .sigmoid()
                            .expand(-1, m.study_experts)
                        )  # [B, E]
                    err = (
                        err.unflatten(-1, (m.study_experts, m.study_group_dim))
                        * strength_t.unsqueeze(-1)
                    ).flatten(-2)

                if self._study_needs_prev_mem:
                    # Previous-step public posterior from unedited base, post-feedback addr,
                    # and unbiased gate (never polluted by Study revision or Decoder.bias).
                    b_prev = prev.gather(-1, token[:, None]).squeeze(-1)  # [B]
                    match = self._tokens[:, None, :t].eq(token[:, None, None])  # [B, 1, t]
                    prob = (self._study_prev_a[:, :, :t] * match).sum(dim=-1)  # [B, parts]
                    mem = prob.clamp_min(1e-35).log().masked_fill(prob <= 0, -torch.inf)
                    indiv = torch.cat((b_prev[:, None], mem), dim=-1)  # [B, 1 + parts]
                    weighted = self._study_prev_gate.clamp_min(1e-35).log() + indiv
                    gamma_t = weighted.softmax(dim=-1)[:, 0].float()  # [B]
                    err = gamma_t.unsqueeze(-1) * err

                d_t = err

            self._study_s.add_(d_t)
            s_t = self._study_s

        if not self.edit_enabled:
            self.study_gate = None
            self.study_strength = None
            return base_t.exp()

        u_t = s_t * torch.rsqrt(s_t.pow(2).mean(dim=-1, keepdim=True) + _STUDY_RMS_EPS)  # [B, K]
        r_t = 2.0 * torch.sigmoid(m.study_w(h_t).float())  # [B, E]
        gated = (
            u_t.reshape(bsz, m.study_experts, m.study_group_dim) * r_t.unsqueeze(-1)
        ).reshape(bsz, m.study_dim)
        delta = torch.matmul(gated.to(dtype=m.study_u.dtype), m.study_u.T).float()  # [B, V]

        self.study_gate = r_t
        self.study_strength = strength_t
        return (raw_t + delta).log_softmax(dim=-1).exp()

    @torch.no_grad()
    def step(
        self,
        token: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one token [B] and return (p [B,V], gate [B,1+E], address [B,E,L], public [B,V])."""
        self._validate_step_token(token)
        m = self.model
        bsz = self.batch_size
        t = self._pos
        seq_len = t + 1
        kv_start = self._kv_starts[t]

        # 1. Incremental single-token Transformer forward with rotated KV cache and active window.
        h = m.tok_emb(token).unsqueeze(1)  # [B, 1, D]
        cos = m.rope_cos[:, :, t : t + 1, :]
        sin = m.rope_sin[:, :, t : t + 1, :]

        for layer_idx, block in enumerate(m.blocks):
            x_a = block.norm1(h)
            qkv = block.attn.qkv(x_a).reshape(bsz, 1, 3, m.heads, m.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)  # [B, H, 1, Dh]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            c = cos.to(dtype=q.dtype)
            s = sin.to(dtype=q.dtype)
            q = _apply_rope(q, c, s)
            k = _apply_rope(k, c, s)

            self._k_cache[layer_idx, :, :, t : t + 1, :] = k
            self._v_cache[layer_idx, :, :, t : t + 1, :] = v

            k_vis = self._k_cache[layer_idx, :, :, kv_start:seq_len, :].to(dtype=q.dtype)
            v_vis = self._v_cache[layer_idx, :, :, kv_start:seq_len, :].to(dtype=q.dtype)

            # All keys in [kv_start, t] are visible to query t -> is_causal=False for Lq=1.
            attn_out = F.scaled_dot_product_attention(
                q, k_vis, v_vis, attn_mask=None, dropout_p=0.0, is_causal=False
            )
            attn_out = attn_out.transpose(1, 2).reshape(bsz, 1, m.dim)
            h = h + block.attn.out_proj(attn_out)
            h = h + block.ffn(block.norm2(h))

        h_t = m.norm(h)[:, 0, :]  # [B, D]
        raw_t = m.lm_head(h_t).float()  # [B, V] unedited vocab logits
        base_t = raw_t.log_softmax(dim=-1)  # [B, V] unedited public logp
        public = base_t.exp()  # [B, V]

        if self._has_editor:
            self._sel_cache[:, t, :] = 16.0 * m.editor.selector(token).float()

        if self._is_study:
            public = self._apply_study_step(t, token, h_t, raw_t, base_t)

        if m.parts == 0:
            if self._study_needs_prev_base:
                self._prev_base.copy_(base_t)
            gate = torch.ones((bsz, 1), dtype=torch.float32, device=self._device)
            address = torch.empty((bsz, 0, seq_len), dtype=torch.float32, device=self._device)
            self._pos = seq_len
            return public, gate, address, public

        # 2. Incremental O(T) memory readout, grid conv, feedback (on unedited base_t), and total gate.
        self._tokens[:, t] = token
        k_in = torch.cat([h_t, self._h_prev.to(dtype=h_t.dtype)], dim=-1)  # [B, 2D]
        q_mem = m.mem_q(h_t).reshape(bsz, m.parts, m.part_dim)
        k_mem = m.mem_k(k_in).reshape(bsz, m.parts, m.part_dim)

        self._mem_k_cache[:, :, t, :] = k_mem
        self._h_prev.copy_(h_t)

        k_mem_all = self._mem_k_cache[:, :, :seq_len, :].to(dtype=q_mem.dtype)  # [B, E, L, Pd]
        scale = 1.0 / math.sqrt(m.part_dim)
        score = (
            torch.matmul(q_mem.unsqueeze(2), k_mem_all.transpose(-2, -1)).squeeze(2).float()
            * scale
        )  # [B, E, L]

        dist = torch.arange(t, -1, -1, device=self._device, dtype=torch.float32)
        score = score - m.mem_slope.float()[None, :, None] * torch.log1p(dist)[None, None, :]

        if m.grid:
            score = score + self._grid_last_row(t)

        a = score.softmax(dim=-1)  # [B, E, L]
        a_pre = a

        add = torch.zeros((bsz, m.parts), dtype=torch.float32, device=self._device)
        if m.feedback:
            if t > 0:
                revealed = self._prev_base.gather(-1, token[:, None]).squeeze(-1)  # [B]
                prior = self._prev_a[:, :, :t].clamp_min(1e-30).log()  # [B, E, t]
                hit = token[:, None, None].eq(self._tokens[:, None, :t])  # [B, 1, t]
                ev_tail = F.softplus(prior - revealed[:, None, None]).masked_fill(~hit, 0.0)
                evidence = F.pad(ev_tail, (1, 0), value=0.0)  # [B, E, L]
                raw = a * (m.gain.float()[None, :, None] * evidence).clamp(-20.0, 20.0).exp()
                z = raw.sum(dim=-1, keepdim=True)
                a = raw / z.clamp_min(1e-20)
                add = add + m.trust.float()[None, :] * z.squeeze(-1).clamp_min(1e-20).log()
            # Feedback cache always stores unedited public logp (base_t).
            self._prev_base.copy_(base_t)
            self._prev_a[:, :, :seq_len] = a_pre

        if m.sharp:
            peak = (a.square().sum(dim=-1) * float(seq_len)).clamp_min(1.0).log()
            add = add + m.reliability.float()[None, :] * peak

        router = m.route_head(h_t).float()  # [B, 1+E]
        if self._study_needs_prev_mem:
            unbiased_logits = torch.cat((router[:, :1], router[:, 1:] + add), dim=-1)
            gate_unbiased = unbiased_logits.softmax(dim=-1)
            self._study_prev_gate.copy_(gate_unbiased)
            self._study_prev_a[:, :, :seq_len] = a
            if self.bias == 0.0:
                gate = gate_unbiased
            else:
                gate_logits = torch.cat((router[:, :1], router[:, 1:] + add + self.bias), dim=-1)
                gate = gate_logits.softmax(dim=-1)
        else:
            gate_logits = torch.cat((router[:, :1], router[:, 1:] + add + self.bias), dim=-1)
            gate = gate_logits.softmax(dim=-1)  # [B, 1+E]

        # 3. Optional low-rank vocabulary revision for Hybrid after address & total gate.
        if self._has_editor and self.edit_enabled:
            public, self.edit_gate, self.edit_amount = self._apply_editor_step(
                t, h_t, raw_t, base_t
            )
        else:
            self.edit_gate = None
            self.edit_amount = None

        weight = (a * gate[:, 1:].unsqueeze(-1)).sum(dim=1)  # [B, L]
        p = (gate[:, :1] * public).scatter_add(-1, self._tokens[:, :seq_len], weight)

        self._pos = seq_len
        return p, gate, a, public
