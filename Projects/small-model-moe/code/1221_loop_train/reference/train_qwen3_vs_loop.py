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

    def forward(self, x, step_idx=0, prev_mask=None, return_mask=False, shared_stage_idx=0):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        N = xf.shape[0]
        s_idx = min(step_idx, len(self.gates) - 1)
        gate = self.gates[s_idx]
        logits = gate(xf).float()

        if self.anti_repeat > 0.0 and prev_mask is not None:
            logits = logits - self.anti_repeat * prev_mask

        eb = None
        if self.aux_free:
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

        tok = torch.arange(N, device=x.device).unsqueeze(1).expand(-1, self.k).reshape(-1)
        idx_f = idx.reshape(-1)
        w_f = w.reshape(-1).to(xf.dtype)

        order = torch.argsort(idx_f, stable=False)
        tok_s = tok[order]
        w_s = w_f[order]
        counts_t = torch.bincount(idx_f, minlength=self.E)

        use_gmm = self._use_grouped_mm and xf.is_cuda and (
            xf.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled("cuda")
        )
        if use_gmm:
            # Blackwell/Hopper hardware-accelerated grouped GEMM (20x faster than Python loop!)
            mm_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else xf.dtype
            if mm_dtype not in (torch.bfloat16, torch.float16):
                mm_dtype = torch.bfloat16
            offs = counts_t.cumsum(0, dtype=torch.int32)
            x_sorted = xf.index_select(0, tok_s).to(mm_dtype).contiguous()
            h1 = torch._grouped_mm(x_sorted, self.w1.to(mm_dtype), offs=offs)
            h3 = torch._grouped_mm(x_sorted, self.w3.to(mm_dtype), offs=offs)
            h = F.silu(h1) * h3
            y_sorted = torch._grouped_mm(h, self.w2.to(mm_dtype), offs=offs)
            y_sorted = y_sorted * w_s.to(mm_dtype).unsqueeze(-1)
            out = torch.zeros(N, D, device=xf.device, dtype=mm_dtype)
            out.index_add_(0, tok_s, y_sorted)
            out = out.to(xf.dtype)
        else:
            counts = counts_t.tolist()
            out = torch.zeros_like(xf)
            pos = 0
            for e, c in enumerate(counts):
                if c == 0:
                    continue
                t_idx = tok_s[pos:pos + c]
                xe = xf[t_idx]
                ye = ((F.silu(xe @ self.w1[e]) * (xe @ self.w3[e])) @ self.w2[e]) * w_s[pos:pos + c, None]
                out.index_add_(0, t_idx, ye.to(out.dtype))
                pos += c

        if self.n_shared > 0:
            if self.n_shared_stages == 1:
                sh = self.sh_w2(F.silu(self.sh_w1(xf)) * self.sh_w3(xf))
            else:
                st_i = min(shared_stage_idx, self.n_shared_stages - 1)
                sh = self.sh_w2_list[st_i](F.silu(self.sh_w1_list[st_i](xf)) * self.sh_w3_list[st_i](xf))
            if self.shared_gate:
                sg = torch.sigmoid(self.sh_gate[s_idx](xf)).to(sh.dtype)
                sh = sh * sg
            out = out + sh

        f_cnt = counts_t.float() / max(N * self.k, 1)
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
                        self.expert_bias.add_(self.bias_lr * err.sign())
                        self.expert_bias.sub_(self.expert_bias.mean())

        if self.aux_free:
            aux = x.new_zeros(())
        else:
            aux = self.aux_coef * self.E * (probs.mean(0) * f_cnt).sum()

        if return_mask:
            cur_mask = torch.zeros((N, self.E), device=x.device, dtype=torch.float32)
            cur_mask.scatter_(1, idx, 1.0)
            return out.view(B, T, D), aux, cur_mask
        return out.view(B, T, D), aux
