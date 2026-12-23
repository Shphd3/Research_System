"""Fast Grouped SwiGLU MoE module (restored for K1/V3 compatibility + V4 upgrades).

Supports:
  - Fast vectorized / torch._grouped_mm execution on Blackwell GPUs
  - Optional always-active Shared Expert(s) (n_shared > 0)
  - Optional Auxiliary-Loss-Free Load Balancing (DeepSeek-V3 bias update, aux_free=True)
  - Optional Sigmoid routing (route_act="sigmoid" vs "softmax")
  - Optional Cross-Loop Anti-Repeat penalty (anti_repeat > 0.0)
"""

import math
import torch
import torch.nn.functional as F
from torch import nn

from need_write import hook_need_write
from slot_credit import sample_probes, slot_weights


@torch.no_grad()
def routed_write_scale(idx, weights, counts, batch, length, policy):
    """Compute mean-one write factors from the native routing decisions."""
    inclusion = counts.float() / (batch * length)
    affinity = (weights.float() * inclusion[idx]).sum(dim=-1, keepdim=True)
    scale = 1. + .75 * (affinity.mean() - affinity)
    if policy == 'shift':
        scale = scale.reshape(batch, length, 1).roll(batch // 2, dims=0).reshape(-1, 1)
    return scale


class FastGroupedSwiGLUMoE(nn.Module):
    def __init__(
        self,
        d,
        n_routed=32,
        d_expert=352,
        top_k=4,
        aux_coef=0.01,
        max_loops=16,
        n_shared=0,
        d_shared=None,
        aux_free=False,
        bias_lr=1e-3,
        route_act="softmax",
        anti_repeat=0.0,
        per_loop_bias=False,
        shared_gate=False,
        route_norm=True,
        n_shared_stages=1,
    ):
        super().__init__()
        self.d = d
        self.E = n_routed
        self.de = d_expert
        self.k = top_k
        self.aux_coef = aux_coef
        self.aux_free = aux_free
        self.bias_lr = bias_lr
        self.route_act = route_act
        self.anti_repeat = anti_repeat
        self.per_loop_bias = per_loop_bias
        self.shared_gate = shared_gate
        self.route_norm = route_norm
        self.n_shared_stages = n_shared_stages

        # 3D expert tensors compatible with FastMuonUpdater (batched NS5 across dim 0)
        self.w1 = nn.Parameter(torch.empty(n_routed, d, d_expert))
        self.w3 = nn.Parameter(torch.empty(n_routed, d, d_expert))
        self.w2 = nn.Parameter(torch.empty(n_routed, d_expert, d))
        nn.init.normal_(self.w1, std=d ** -0.5)
        nn.init.normal_(self.w3, std=d ** -0.5)
        nn.init.normal_(self.w2, std=d_expert ** -0.5)

        self.gates = nn.ModuleList([nn.Linear(d, n_routed, bias=False) for _ in range(max_loops)])
        for g in self.gates:
            nn.init.normal_(g.weight, std=0.02)

        if not route_norm:
            # Learnable per-loop scaling for unnormalized sigmoid routing (init 2/k so initial sum ~ 1.0)
            self.route_scale = nn.Parameter(torch.full((max_loops,), 2.0 / max(top_k, 1)))
        else:
            self.route_scale = None

        self.register_buffer("usage_ema", torch.full((n_routed,), 1.0 / n_routed))
        if aux_free:
            if per_loop_bias:
                self.register_buffer("expert_bias", torch.zeros(max_loops, n_routed))
            else:
                self.register_buffer("expert_bias", torch.zeros(n_routed))
        else:
            self.expert_bias = None

        self.n_shared = n_shared
        if n_shared > 0:
            ds = d_shared if d_shared is not None else d_expert * n_shared
            if n_shared_stages == 1:
                self.sh_w1 = nn.Linear(d, ds, bias=False)
                self.sh_w3 = nn.Linear(d, ds, bias=False)
                self.sh_w2 = nn.Linear(ds, d, bias=False)
                nn.init.normal_(self.sh_w1.weight, std=d ** -0.5)
                nn.init.normal_(self.sh_w3.weight, std=d ** -0.5)
                nn.init.normal_(self.sh_w2.weight, std=ds ** -0.5)
            else:
                self.sh_w1_list = nn.ModuleList([nn.Linear(d, ds, bias=False) for _ in range(n_shared_stages)])
                self.sh_w3_list = nn.ModuleList([nn.Linear(d, ds, bias=False) for _ in range(n_shared_stages)])
                self.sh_w2_list = nn.ModuleList([nn.Linear(ds, d, bias=False) for _ in range(n_shared_stages)])
                for m1, m3, m2 in zip(self.sh_w1_list, self.sh_w3_list, self.sh_w2_list):
                    nn.init.normal_(m1.weight, std=d ** -0.5)
                    nn.init.normal_(m3.weight, std=d ** -0.5)
                    nn.init.normal_(m2.weight, std=ds ** -0.5)
            if shared_gate:
                self.sh_gate = nn.ModuleList([nn.Linear(d, 1, bias=True) for _ in range(max_loops)])
                for sg in self.sh_gate:
                    nn.init.zeros_(sg.weight)
                    nn.init.constant_(sg.bias, 1.0)  # sigmoid(1.0) ~ 0.73 initial pass-through

        self._use_grouped_mm = hasattr(torch, "_grouped_mm")

    @torch.no_grad()
    def snapshot_bias(self):
        base = self.expert_bias.detach().clone()
        reads = base + self.bias_phase if self.bias_policy == 'phase' else base.expand(10, -1)
        return base, reads

    def forward(self, x, step_idx=0, prev_mask=None, return_mask=False, shared_stage_idx=0,
                *, carry=None, return_carry=False, delta=None, bias_snapshot=None, bank=None, source_delta=None,
                split_reference=None, return_split_hidden=False, revisit_gate_input=None,
                return_revisit=False, need_reference=None, return_need_shared=False):
        split = getattr(self, 'split_write', None)
        use_split = split is not None and step_idx == 9
        needs_reference = split is not None and split.needs_reference
        if (split_reference is not None) != (use_split and needs_reference):
            raise ValueError('Split reference must be supplied exactly at active L9 reference reads')
        if return_split_hidden and not (needs_reference and step_idx == 7):
            raise ValueError('Split hidden can only be returned from L7 for a reference split')
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        N = xf.shape[0]
        s_idx = min(step_idx, len(self.gates) - 1)
        gate = self.gates[s_idx]
        policy = getattr(self, 'write_policy', None)
        adjust_write = (policy in ('tilt', 'shift') and step_idx in (8, 9)
                        and self.training and torch.is_grad_enabled() and xf.requires_grad)
        need_mode = getattr(self, 'need_write_policy', None)
        need_training = need_mode is not None and self.training and torch.is_grad_enabled()
        apply_need = need_training and step_idx == 9
        read_previous = need_mode not in ('need_here', 'need_error')
        if (need_reference is not None) != (apply_need and read_previous):
            raise ValueError('A need reference is required exactly for active L9 previous-shared reads')
        if return_need_shared and not (need_training and read_previous and step_idx == 8):
            raise ValueError('Need shared carry is returned only at active L8 previous-shared writes')
        routed_xf = xf.view_as(xf) if adjust_write or apply_need else xf
        revisit = getattr(self, 'revisit', None)
        gate_only = revisit is not None and revisit.mode == 'revisit_gate' and step_idx in (8, 9)
        if gate_only != (revisit_gate_input is not None):
            raise ValueError('Revisit gate input is required exactly at active gate-only steps')
        if return_revisit and not (revisit is not None and step_idx in (7, 8)):
            raise ValueError('Revisit contributions can only be returned at L7 and L8 in revisit modes')
        if gate_only and revisit_gate_input.shape != x.shape:
            raise ValueError('Revisit gate input must match the FFN input shape')
        logit_xf = revisit_gate_input.reshape(N, D) if gate_only else routed_xf
        if apply_need and need_mode in ('need_gate', 'need_expert'):
            logit_xf = xf.view_as(xf)
        logits = gate(logit_xf).float()
        if return_carry and s_idx:
            logits = logits + self.extra_gates(xf, carry, s_idx)

        delta_view = getattr(self, 'delta_view', None)
        use_delta = delta_view is not None and step_idx in (8, 9)
        if use_delta != (delta is not None):
            raise ValueError('A delta input is required exactly at active delta-view steps')
        view_coeff = None
        if use_delta:
            coeff = delta_view.A[step_idx - 8]
            delta_flat = delta.reshape(-1, D)
            if delta_view.mode != 'view':
                logits = logits + F.linear(delta_flat, gate.weight * coeff).float()
            if delta_view.mode != 'pick':
                view_coeff = coeff

        if self.anti_repeat > 0.0 and prev_mask is not None:
            logits = logits - self.anti_repeat * prev_mask

        eb = None
        if bias_snapshot is not None:
            bias_base, bias_reads = bias_snapshot
            eb = bias_reads[step_idx]
        elif hasattr(self, 'bias_policy'):
            raise ValueError('Bias read policy requires a forward-entry snapshot')
        elif self.aux_free:
            eb = self.expert_bias[s_idx] if self.per_loop_bias else self.expert_bias

        if self.route_act == "sigmoid":
            scores = torch.sigmoid(logits)
            sel_scores = scores + eb if eb is not None else scores
            _, idx = sel_scores.topk(self.k, dim=-1)
            w = scores.gather(-1, idx)
            if self.route_norm:
                w = w / (w.sum(-1, keepdim=True) + 1e-9)
            else:
                w = w * self.route_scale[s_idx].float()
            probs = scores / (scores.sum(-1, keepdim=True) + 1e-9)
        else:
            probs = logits.softmax(-1)
            sel_scores = probs + eb if eb is not None else probs
            _, idx = sel_scores.topk(self.k, dim=-1)
            w = probs.gather(-1, idx)
            if self.route_norm:
                w = w / (w.sum(-1, keepdim=True) + 1e-9)
            else:
                w = w * self.route_scale[s_idx].float()

        source = getattr(self, 'source_gate', None)
        use_source = source is not None and step_idx in (8, 9)
        if use_source != (source_delta is not None):
            raise ValueError('Source delta is required exactly at active source-gate steps')
        if use_source:
            if source_delta.shape != x.shape:
                raise ValueError('Source delta must match the FFN input shape')
            source_flat = source_delta.reshape(N, D)
            source_q = source(source_flat, idx, w, step_idx)

        tok = torch.arange(N, device=x.device).unsqueeze(1).expand(-1, self.k).reshape(-1)
        native_idx = idx.reshape(-1)
        idx_f = native_idx
        w_f = w.reshape(-1)
        rivals = None
        if step_idx == 9 and self.training and torch.is_grad_enabled():
            slot = getattr(self, 'slot_policy', None)
            if slot is not None:
                if bank is None:
                    raise RuntimeError('Slot competition requires the compact expert bank')
                tokens, t = sample_probes(scores)
                mixed, rivals, extra_w = slot_weights(scores, sel_scores, idx, w, tokens, t,
                                                       credit=slot == 'defer_credit')
                tok = torch.cat((tok, tokens))
                idx_f = torch.cat((idx_f, rivals))
                w_f = torch.cat((mixed.reshape(-1), extra_w))
        w_f = w_f.to(xf.dtype)

        order = torch.argsort(idx_f, stable=False)
        tok_s = tok[order]
        w_s = w_f[order]
        if use_source:
            source_q_sorted = source_q.reshape(-1)[order].unsqueeze(-1)
        native_counts = torch.bincount(native_idx, minlength=self.E)
        # Only grouped execution sees the extra assignments. Load balance sees native Top3.
        counts_t = native_counts if rivals is None else native_counts.scatter_add(0, rivals, torch.ones_like(rivals))

        use_gmm = self._use_grouped_mm and xf.is_cuda and (
            xf.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled("cuda")
        )
        if bank is not None and not use_gmm:
            raise RuntimeError('Expert bank requires the grouped GEMM path')
        if use_gmm:
            # Blackwell/Hopper hardware-accelerated grouped GEMM (20x faster than Python loop!)
            mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else xf.dtype
            if mm_dtype not in (torch.bfloat16, torch.float16):
                mm_dtype = torch.bfloat16
            x_sorted = routed_xf.index_select(0, tok_s)
            if view_coeff is not None:
                x_sorted = x_sorted + view_coeff.index_select(0, idx_f[order]) * delta_flat.index_select(0, tok_s)
            if use_source:
                x_sorted = torch.addcmul(x_sorted, source_q_sorted, source_flat.index_select(0, tok_s))
            x_sorted = x_sorted.to(mm_dtype).contiguous()
            if bank is None:
                offs = counts_t.cumsum(0, dtype=torch.int32)
                h1 = torch._grouped_mm(x_sorted, self.w1.to(mm_dtype), offs=offs)
                h3 = torch._grouped_mm(x_sorted, self.w3.to(mm_dtype), offs=offs)
                h = F.silu(h1) * h3
                y_sorted = torch._grouped_mm(h, self.w2.to(mm_dtype), offs=offs)
            else:
                offs, (w1, w3, w2) = bank.for_loop(step_idx, counts_t)
                h1 = torch._grouped_mm(x_sorted, w1, offs=offs)
                h3 = torch._grouped_mm(x_sorted, w3, offs=offs)
                h = F.silu(h1) * h3
                y_sorted = torch._grouped_mm(h, w2, offs=offs)
            if return_revisit:
                unweighted = y_sorted
            y_sorted = y_sorted * w_s.to(mm_dtype).unsqueeze(-1)
            out = torch.zeros(N, D, device=xf.device, dtype=mm_dtype)
            out.index_add_(0, tok_s, y_sorted)
            out = out.to(xf.dtype)
        else:
            counts = counts_t.tolist()
            out = torch.zeros_like(xf)
            if return_revisit:
                expert_outputs = []
            pos = 0
            for e, c in enumerate(counts):
                if c == 0:
                    continue
                t_idx = tok_s[pos:pos + c]
                xe = routed_xf[t_idx]
                if view_coeff is not None:
                    xe = (xe + view_coeff[e] * delta_flat[t_idx]).to(xe.dtype)
                if use_source:
                    xe = torch.addcmul(xe, source_q_sorted[pos:pos + c], source_flat[t_idx]).to(xe.dtype)
                value = (F.silu(xe @ self.w1[e]) * (xe @ self.w3[e])) @ self.w2[e]
                if return_revisit:
                    expert_outputs.append(value)
                ye = value * w_s[pos:pos + c, None]
                out.index_add_(0, t_idx, ye.to(out.dtype))
                pos += c
            if return_revisit:
                unweighted = torch.cat(expert_outputs, dim=0)

        if adjust_write:
            scale = routed_write_scale(idx, w, counts_t, B, T, policy)
            # Scale this call's routed parameter contributions and cancel at its input view.
            out.register_hook(lambda grad: (grad.float() * scale).to(grad.dtype))
            routed_xf.register_hook(lambda grad: (grad.float() / scale).to(grad.dtype))

        if self.n_shared > 0:
            if self.n_shared_stages == 1:
                sh = self.sh_w2(F.silu(self.sh_w1(xf)) * self.sh_w3(xf))
            else:
                st_i = min(shared_stage_idx, self.n_shared_stages - 1)
                shared_hidden = F.silu(self.sh_w1_list[st_i](xf)) * self.sh_w3_list[st_i](xf)
                base_linear = self.sh_w2_list[st_i]
                sh = split(base_linear, shared_hidden, split_reference) if use_split else base_linear(shared_hidden)
            if self.shared_gate:
                sg = torch.sigmoid(self.sh_gate[s_idx](xf)).to(sh.dtype)
                sh = sh * sg
            if apply_need:
                reference = sh.detach() if need_mode == 'need_here' else need_reference
                hook_need_write(out, logits, routed_xf, logit_xf, reference, B, T, need_mode)
            out = out + sh

        f_cnt = native_counts.float() / max(N * self.k, 1)
        if self.training:
            with torch.no_grad():
                self.usage_ema.mul_(0.98).add_(f_cnt, alpha=0.02)
                if self.aux_free:
                    target = 1.0 / self.E
                    err = target - f_cnt
                    if self.per_loop_bias:
                        self.expert_bias[s_idx].add_(self.bias_lr * err.sign())
                        self.expert_bias[s_idx].sub_(self.expert_bias[s_idx].mean())
                    else:
                        if bias_snapshot is not None and self.bias_policy == 'phase':
                            self.bias_phase[step_idx].lerp_(self.expert_bias - bias_base, 0.02)
                        self.expert_bias.add_(self.bias_lr * err.sign())
                        self.expert_bias.sub_(self.expert_bias.mean())

        if self.aux_free:
            aux = x.new_zeros(())
        else:
            aux = self.aux_coef * self.E * (probs.mean(0) * f_cnt).sum()

        result = (out.view(B, T, D), aux)
        if return_mask:
            cur_mask = torch.zeros((N, self.E), device=x.device, dtype=torch.float32)
            cur_mask.scatter_(1, idx, 1.0)
            result += (cur_mask,)
        if return_carry:
            next_carry = sh if self.extra_gates.mode == "common" else xf
            result += (next_carry,)
        if return_split_hidden:
            result += (shared_hidden,)
        if return_need_shared:
            result += (sh.detach(),)
        if return_revisit:
            # Invert the expert sort to recover original token and Top3 slot order.
            sorted_rows = torch.arange(order.numel(), device=order.device)
            inverse_order = torch.zeros_like(order).scatter_(0, order, sorted_rows)
            triplets = unweighted.index_select(0, inverse_order).reshape(B, T, self.k, D)
            result += ((triplets, w.reshape(B, T, self.k), x),)
        return result
