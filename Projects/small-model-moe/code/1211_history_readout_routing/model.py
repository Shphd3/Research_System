"""History-readout FFN routing with a pinned upstream K1 attention body."""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model_upstream import COMMIT, configure_attention, upstream


_modules = upstream()
_original = _modules["loop_k1_master"]
K1MasterLoopLM = _original.K1MasterLoopLM
sdpa_joint_slots = _original.sdpa_joint_slots
sdpa_softcap_fast = _original.sdpa_softcap_fast
build_opt = _original.build_opt
BASELINE_NAME = "K1_moe_v3_lateAllKV_lishangK4"


def upstream_config():
    return copy.deepcopy(next(cfg for cfg in _original.get_round("k1")
                              if cfg["name"] == BASELINE_NAME))


class HistoryReadoutLoopLM(K1MasterLoopLM):
    """K1 with a detached context projection at the four joint main passes.

    observer(event, loop, **values) receives native intermediates.
    blocked_slot selects one (loop, zero-based semantic slot) for an ablation.
    route_context_transform(loop, h, c) can supply a replacement context.
    route_topk_transform(loop, h, probs, idx, weights) can replace the expert
    indices and weights while leaving the expert input untouched.
    """

    def __init__(self, cfg, arm, backend):
        super().__init__(cfg)
        self.arm = arm
        self.ffn.backend = backend
        self.context_gates = nn.ParameterList([
            nn.Parameter(torch.zeros(self.ffn.E, self.d)) for _ in range(4)
        ])
        self.observer = None
        self.blocked_slot = None
        self.route_context_transform = None
        self.route_topk_transform = None
        self.route_permutation = None
        self.checkpoint_joint = cfg.get("checkpoint_joint", False)

    def _route_context(self, t, h, c):
        if self.route_context_transform is not None:
            return self.route_context_transform(t, h, c).detach()
        if self.arm == "A0":
            return torch.zeros_like(c)
        if self.arm == "A2":
            if self.route_permutation is not None:
                return c.index_select(0, self.route_permutation).detach()
            if c.shape[0] < 2:
                raise ValueError("A2 needs at least two independent sequences")
            return c.roll(1, dims=0).detach()
        return c.detach()

    def _ffn_step(self, x, t, c=None):
        h = self.n2[min(t, len(self.n2) - 1)](x)
        ctx_logits = None
        context = None
        if 6 <= t < 10:
            if c is None:
                raise ValueError("Missing native context at a routed joint pass")
            c = c.transpose(1, 2).reshape_as(h)
            context = self._route_context(t, h, c)
            ctx_logits = F.linear(context.reshape(-1, self.d), self.context_gates[t - 6])

        observer = None
        if self.observer is not None:
            def observer(**details):
                self.observer("route", t, h=h, c=context, history_context=c, **details)

        return self.ffn(h, step_idx=t, context_logits=ctx_logits,
                        route_transform=self.route_topk_transform, observe=observer)

    # Keep this body aligned with the pinned K1 source. The delta is limited
    # to context routing, observers, controlled ablations and optional remat.
    def forward_body(self, ids, attn_mask=None):
        B, T = ids.shape
        L = self.n_loops
        x = self.emb(ids)
        cos, sin = self.cos[:, :, :T], self.sin[:, :, :T]
        is_c = (attn_mask is None)
        aux = x.new_zeros(())
        observe = self.observer
        before = x

        xn0 = self.n1[0](x)
        q0 = self._proj_q(xn0, cos, sin, self.attn0.wq, loop_t=0, role="l0")
        k0 = self._proj_k(xn0, cos, sin, self.attn0.wk, role="l0")
        v0 = self._proj_v(xn0, self.attn0.wv)
        y0 = sdpa_softcap_fast(q0, k0, v0, softcap=self.l0_softcap, attn_mask=attn_mask)
        y0_flat = y0.transpose(1, 2).reshape(B, T, self.d) * torch.sigmoid(self.og_l0(xn0)).to(y0.dtype)
        x = x + self.attn0.o(y0_flat)
        after_attn = x
        f0, fa0 = self._ffn_step(x, 0)
        x = x + f0
        aux = aux + fa0
        if observe is not None:
            observe("state", 0, before_attn=before, after_attn=after_attn, after_ffn=x)
            observe("kv", 0, query=q0, keys=[k0], values=[v0], bias=None,
                    slot_mass=None, mask=attn_mask, source_v0=None, query_v0=None,
                    focal_scale=self.qk_log_scale_loops[0].clamp(-2, self.l0_scale_max).exp(),
                    semantic_gate=None, v0=v0, bank_keys=[], bank_values=[], slot_ids=[-1])

        k_sem_bank, v_sem_bank = [], []
        v_raw_bank = [v0]
        k_cur, v_fused = k0, v0
        slot_idx = -1
        source_v0 = None

        for t in range(1, L):
            before = x
            xn = self.n1[t](x)
            st_i = self.qo_stage_map[min(t - 1, len(self.qo_stage_map) - 1)]
            wq_t = self.attn_body.wq if st_i == 0 else self.extra_wq[st_i - 1]
            wo_t = self.attn_body.o if st_i == 0 else self.extra_wo[st_i - 1]
            oraw_t = self.o_raw_read if t >= self.o_raw_split_loop else self.o_raw
            role_q = "read" if st_i > 0 else "body"

            q = self._proj_q(xn, cos, sin, wq_t, loop_t=t, role=role_q)
            if t in self.ref_set:
                slot_idx += 1
                k_new = self._proj_k(xn, cos, sin, self.attn_body.wk, role="body")
                v_new = self._proj_v(xn, self.attn_body.wv)
                k_cur = k_new
                v_raw_bank.append(v_new)
                n_av = len(v_raw_bank)
                w = self.slot_gates[slot_idx](xn).view(B, T, self.h, n_av).permute(0, 2, 1, 3).softmax(-1).to(v0.dtype)
                if observe is not None:
                    source_v0 = w[..., 0]
                v_fused = sum(w[..., j:j + 1] * v_raw_bank[j] for j in range(n_av))
                k_sem_bank.append(k_new)
                v_sem_bank.append(v_fused)

            y_raw = self.yn_raw(F.scaled_dot_product_attention(q, k_cur, v0, is_causal=is_c, attn_mask=attn_mask))
            slot_mass, sb = None, None
            slot_ids = [slot_idx]
            ks_use, vs_use = [k_cur], [v_fused]
            if t >= self.joint_start_loop and len(k_sem_bank) > 1:
                j_idx = t - max(1, self.joint_start_loop)
                M = len(k_sem_bank)
                sb = self.joint_bias_projs[j_idx](xn).view(B, T, self.h, -1)[..., :M].permute(0, 2, 1, 3)
                ks_use = [k_sem_bank[s] + self.slot_k_emb[s].view(1, self.h, 1, self.dh).to(k_cur.dtype) for s in range(M)] if self.use_slot_kemb else k_sem_bank
                vs_use = v_sem_bank
                slot_ids = list(range(M))
                if self.blocked_slot is not None and self.blocked_slot[0] == t:
                    removed = self.blocked_slot[1]
                    if removed not in slot_ids:
                        raise ValueError((t, removed))
                    slot_ids.remove(removed)
                    ks_use = [ks_use[s] for s in slot_ids]
                    vs_use = [vs_use[s] for s in slot_ids]
                    sb = sb[..., slot_ids]

                if self.checkpoint_joint and self.training and torch.is_grad_enabled():
                    y_src_raw, slot_mass = checkpoint(
                        sdpa_joint_slots, q, ks_use, vs_use, sb, attn_mask,
                        use_reentrant=False,
                    )
                else:
                    y_src_raw, slot_mass = sdpa_joint_slots(q, ks_use, vs_use, sb, attn_mask)
                y_src = self.yn_src(y_src_raw)
            else:
                y_src = self.yn_src(F.scaled_dot_product_attention(q, k_cur, v_fused, is_causal=is_c, attn_mask=attn_mask))

            gq = torch.sigmoid(self.q_gates[t - 1](xn)).view(B, T, self.h, 1).permute(0, 2, 1, 3).to(v0.dtype)
            y_raw_flat = (gq * y_raw).transpose(1, 2).reshape(B, T, self.d)
            y_src_flat = ((1.0 - gq) * y_src).transpose(1, 2).reshape(B, T, self.d)
            semantic_gate = torch.sigmoid((self.og_read if st_i > 0 else self.og_body)(xn)).to(v0.dtype)
            y_src_flat = y_src_flat * semantic_gate

            x = x + oraw_t(y_raw_flat) + wo_t(y_src_flat)
            after_attn = x
            ft, fat = self._ffn_step(x, t, c=y_src if 6 <= t < 10 else None)
            x = x + ft
            aux = aux + fat
            if observe is not None:
                observe("state", t, before_attn=before, after_attn=after_attn, after_ffn=x)
                observe("kv", t, query=q, keys=ks_use, values=vs_use, bias=sb,
                        slot_mass=slot_mass, mask=attn_mask, source_v0=source_v0,
                        query_v0=gq.squeeze(-1), v0=v0, semantic_gate=semantic_gate,
                        focal_scale=self.qk_log_scale_loops[t].clamp(-2, self.body_scale_max).exp(),
                        bank_keys=tuple(k_sem_bank), bank_values=tuple(v_sem_bank), slot_ids=slot_ids)

        return x, aux / L, {"v0": v0, "last_k": k_cur, "last_v": v_fused, "cos": cos, "sin": sin}


def build_model(cfg, arm, *, backend="auto"):
    if arm == "native":
        model = K1MasterLoopLM(cfg)
        model.ffn.backend = backend
        return model
    if arm not in ("A0", "A1", "A2"):
        raise ValueError(arm)
    if cfg.get("n_loops") != 10 or cfg.get("joint_start_loop") != 6 or not cfg.get("is_moe"):
        raise ValueError("The registered routing treatment requires the ten-pass K1 Looped MoE")
    return HistoryReadoutLoopLM(cfg, arm, backend)
