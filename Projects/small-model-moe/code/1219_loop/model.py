"""Self-contained V6 ablations and six-layer dense controls.

Set attention_transform to callable(loop, q, k, v, mask, window, native).
Q, K and V are head-major and precede GQA repetition. Body V contains
[V0 | fused V] along the last axis. A None mask means full causal attention.
The native callable takes (q, k, v, mask).

Set fusion_transform to callable(loop, v0, raw_slots, gates, fused) to replace
V at a refresh. gates are source probabilities [B, Hkv, T, slots] in v6 and
None in latest/full. The returned V persists until the next refresh.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


V6_ARMS = ("v6", "latest", "full")
ARMS = (*V6_ARMS, "loop", "stack")


def model_config(arm):
    if arm in V6_ARMS:
        return dict(vocab=16384, seq=512, d_model=160, n_heads=8, n_kv_heads=4,
                    head_dim=32, n_loops=10, n_routed=16, d_expert=256, top_k=3,
                    d_shared=128, og_rank=16, n_shared_stages=3, rope_theta=1_000_000.0,
                    body_layer_map=(0, 0, 0, 1, 1, 1, 2, 2, 2),
                    shared_stage_map=(0, 0, 0, 0, 1, 1, 1, 2, 2, 2),
                    kv_refresh_loops=(1, 2, 4, 6), swa_loops=(0, 1, 2, 3, 5, 6, 8),
                    swa_window=256, l0_scale_max=1.6, body_scale_max=2.4)
    if arm in ("loop", "stack"):
        return dict(vocab=16384, seq=512, d_model=192, n_heads=6, head_dim=32,
                    n_loops=6, d_ff=512, rope_theta=10_000.0)
    raise ValueError(arm)


def build_model(arm, cfg=None):
    if cfg is None:
        cfg = model_config(arm)
    if arm in V6_ARMS:
        return V6LeanLoopLM(cfg, arm)
    if arm in ("loop", "stack"):
        return DenseLM(cfg, arm)
    raise ValueError(arm)


def init_module(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


def unit_rms(x, eps=1e-6):
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x = x.float()
        return self.w * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)


def register_rope(module, cfg):
    dh = cfg["head_dim"]
    frequencies = cfg["rope_theta"] ** (-torch.arange(0, dh, 2) / dh)
    angles = torch.arange(cfg["seq"])[:, None] * frequencies[None]
    angles = torch.cat((angles, angles), dim=-1)[None, None]
    module.register_buffer("cos", angles.cos(), persistent=False)
    module.register_buffer("sin", angles.sin(), persistent=False)


def apply_rope_q(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def split_heads(x, heads, head_dim):
    return x.unflatten(-1, (heads, head_dim)).transpose(1, 2)


def causal_mask(length, device, window=None):
    pos = torch.arange(length, device=device)
    distance = pos[:, None] - pos[None, :]
    mask = distance >= 0
    return mask if window is None else mask & (distance < window)


def expand_kv(q, k, v):
    repeats = q.shape[1] // k.shape[1]
    if repeats != 1:
        return k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
    return k, v


def native_sdpa(q, k, v, mask):
    k, v = expand_kv(q, k, v)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v,
                                          attn_mask=mask, is_causal=mask is None)


def softcap_sdpa(q, k, v, mask):
    k, v = expand_kv(q, k, v)
    if mask is None:
        mask = causal_mask(q.shape[-2], q.device)
    with torch.autocast(q.device.type, enabled=False):
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        scores = 12.0 * torch.tanh(scores / 12.0)
        probs = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        return (probs @ v.float()).to(v.dtype)


class AttentionReplay(nn.Module):
    attention_transform = None

    def attend(self, loop, q, k, v, mask, window, native=native_sdpa):
        if self.attention_transform is not None:
            return self.attention_transform(loop, q, k, v, mask, window, native)
        return native(q, k, v, mask)


class LowRankGate(nn.Module):
    def __init__(self, d, d_attn, rank):
        super().__init__()
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d_attn, bias=True)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, 1.0)

    def forward(self, x):
        return torch.sigmoid(self.up(self.down(x)))


class PerTokenSourceMixer(nn.Module):
    def __init__(self, d, n_steps, max_sources):
        super().__init__()
        self.d = d
        self.dirs = nn.Parameter(torch.zeros(n_steps, d))
        self.offs = nn.Parameter(torch.zeros(n_steps, max_sources))

    def forward(self, step_idx, sources):
        count = len(sources)
        stack = torch.stack(sources, dim=-2)
        scores = (stack.float() @ self.dirs[step_idx].float()) / math.sqrt(self.d)
        scores = scores + self.offs[step_idx, :count].float()
        weights = scores.softmax(dim=-1) * count
        return (weights.unsqueeze(-1).to(stack.dtype) * stack).sum(dim=-2)


class FastGroupedSwiGLUMoE(nn.Module):
    """The V6 sigmoid/aux-free configuration with per-expert GEMMs."""

    def __init__(self, cfg):
        super().__init__()
        d, de, ds = cfg["d_model"], cfg["d_expert"], cfg["d_shared"]
        self.E, self.k = cfg["n_routed"], cfg["top_k"]
        steps, stages = cfg["n_loops"], cfg["n_shared_stages"]
        self.w1 = nn.Parameter(torch.empty(self.E, d, de))
        self.w3 = nn.Parameter(torch.empty(self.E, d, de))
        self.w2 = nn.Parameter(torch.empty(self.E, de, d))
        nn.init.normal_(self.w1, std=d ** -0.5)
        nn.init.normal_(self.w3, std=d ** -0.5)
        nn.init.normal_(self.w2, std=de ** -0.5)
        self.gates = nn.ModuleList([nn.Linear(d, self.E, bias=False) for _ in range(steps)])
        for gate in self.gates:
            nn.init.normal_(gate.weight, std=0.02)
        self.register_buffer("usage_ema", torch.full((self.E,), 1.0 / self.E))
        self.register_buffer("expert_bias", torch.zeros(self.E))
        self.sh_w1_list = nn.ModuleList([nn.Linear(d, ds, bias=False) for _ in range(stages)])
        self.sh_w3_list = nn.ModuleList([nn.Linear(d, ds, bias=False) for _ in range(stages)])
        self.sh_w2_list = nn.ModuleList([nn.Linear(ds, d, bias=False) for _ in range(stages)])
        for w1, w3, w2 in zip(self.sh_w1_list, self.sh_w3_list, self.sh_w2_list, strict=True):
            nn.init.normal_(w1.weight, std=d ** -0.5)
            nn.init.normal_(w3.weight, std=d ** -0.5)
            nn.init.normal_(w2.weight, std=ds ** -0.5)
        self.sh_gate = nn.ModuleList([nn.Linear(d, 1, bias=True) for _ in range(steps)])
        for gate in self.sh_gate:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, 1.0)

    def forward(self, x, step_idx, shared_stage_idx):
        flat = x.flatten(0, 1)
        scores = self.gates[step_idx](flat).float().sigmoid()
        indices = (scores + self.expert_bias).topk(self.k, dim=-1).indices
        weights = scores.gather(-1, indices)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-9)

        experts = indices.flatten()
        order = experts.argsort()
        tokens = torch.arange(len(flat), device=x.device).repeat_interleave(self.k)[order]
        weights = weights.flatten().to(flat.dtype)[order]
        counts = torch.bincount(experts, minlength=self.E)
        inputs = flat.index_select(0, tokens)
        pieces = []
        offset = 0
        banks = (self.w1.unbind(0), self.w3.unbind(0), self.w2.unbind(0))
        for count, w1, w3, w2 in zip(counts.tolist(), *banks, strict=True):
            if count:
                end = offset + count
                rows = inputs[offset:end]
                values = (F.silu(rows @ w1) * (rows @ w3)) @ w2
                pieces.append((values * weights[offset:end, None]).to(flat.dtype))
                offset = end
        routed = torch.zeros_like(flat).index_add_(0, tokens, torch.cat(pieces))
        stage = shared_stage_idx
        shared = self.sh_w2_list[stage](F.silu(self.sh_w1_list[stage](flat)) * self.sh_w3_list[stage](flat))
        shared = shared * self.sh_gate[step_idx](flat).sigmoid().to(shared.dtype)

        if self.training:
            with torch.no_grad():
                fractions = counts.float() / (len(flat) * self.k)
                self.usage_ema.mul_(0.98).add_(fractions, alpha=0.02)
                self.expert_bias.add_(1e-3 * (1.0 / self.E - fractions).sign())
                self.expert_bias.sub_(self.expert_bias.mean())
        return (routed + shared).view_as(x)


class V6LeanLoopLM(AttentionReplay):
    fusion_transform = None

    def __init__(self, cfg, arm):
        super().__init__()
        self.cfg, self.arm = cfg, arm
        self.d, self.h = cfg["d_model"], cfg["n_heads"]
        self.dh, self.hkv = cfg["head_dim"], cfg["n_kv_heads"]
        d, h, dh, hkv = self.d, self.h, self.dh, self.hkv
        self.d_attn, self.d_kv = h * dh, hkv * dh
        self.n_loops = cfg["n_loops"]
        self.emb = nn.Embedding(cfg["vocab"], d)
        self.n1 = nn.ModuleList([RMSNorm(d) for _ in range(self.n_loops)])
        self.n2 = nn.ModuleList([RMSNorm(d) for _ in range(self.n_loops)])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, cfg["vocab"], bias=False)
        self.head.weight = self.emb.weight

        self.body_layer_map = cfg["body_layer_map"]
        self.n_body_layers = max(self.body_layer_map) + 1
        self.shared_stage_map = cfg["shared_stage_map"]
        self.attn0_wq = nn.Linear(d, self.d_attn, bias=False)
        self.attn0_wk = nn.Linear(d, self.d_kv, bias=False)
        self.attn0_wv = nn.Linear(d, self.d_kv, bias=False)
        self.attn0_wo = nn.Linear(self.d_attn, d, bias=False)
        self.body_wq = nn.ModuleList([nn.Linear(d, self.d_attn, bias=False) for _ in range(self.n_body_layers)])
        self.body_wk = nn.ModuleList([nn.Linear(d, self.d_kv, bias=False) for _ in range(self.n_body_layers)])
        self.body_wv = nn.ModuleList([nn.Linear(d, self.d_kv, bias=False) for _ in range(self.n_body_layers)])
        self.body_wo = nn.ModuleList([nn.Linear(self.d_attn, d, bias=False) for _ in range(self.n_body_layers)])
        self.raw_scale = nn.Parameter(torch.zeros(self.n_loops - 1, self.d_attn))

        self.l0_scale_max, self.body_scale_max = cfg["l0_scale_max"], cfg["body_scale_max"]
        self.qn0, self.kn0 = RMSNorm(dh), RMSNorm(dh)
        self.qn_b = nn.ModuleList([RMSNorm(dh) for _ in range(self.n_body_layers)])
        self.kn_b = nn.ModuleList([RMSNorm(dh) for _ in range(self.n_body_layers)])
        scales = torch.full((self.n_loops, h), math.log(dh ** 0.25))
        scales[0].fill_(math.log(dh ** 0.20))
        self.qk_log_scale_loops = nn.Parameter(scales)
        self.yn_raw, self.yn_src = RMSNorm(dh), RMSNorm(dh)
        self.og_l0 = LowRankGate(d, self.d_attn, cfg["og_rank"])
        self.og_body = nn.ModuleList([LowRankGate(d, self.d_attn, cfg["og_rank"])
                                      for _ in range(self.n_body_layers)])

        self.kv_refresh_loops = cfg["kv_refresh_loops"]
        self.ref_set = set(range(1, self.n_loops) if arm == "full" else self.kv_refresh_loops)
        self.slot_gates = nn.ModuleList([nn.Linear(d, (i + 2) * hkv)
                                         for i in range(len(self.kv_refresh_loops))])
        self.q_gates = nn.ModuleList([nn.Linear(d, h) for _ in range(self.n_loops - 1)])
        self.swa_loops = set(cfg["swa_loops"])
        self.swa_window = cfg["swa_window"]
        self.tok_mixer_attn = PerTokenSourceMixer(d, self.n_loops, self.n_loops + 2)
        self.tokmix_alpha_attn = nn.Parameter(torch.zeros(self.n_loops))
        self.tok_mixer_ffn = PerTokenSourceMixer(d, self.n_loops, self.n_loops + 2)
        self.tokmix_alpha_ffn = nn.Parameter(torch.zeros(self.n_loops))
        self.ffn = FastGroupedSwiGLUMoE(cfg)
        register_rope(self, cfg)

        self.apply(init_module)
        for gate in self.q_gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.0)
        for gate in self.slot_gates:
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
        for gate in (self.og_l0, *self.og_body):
            nn.init.zeros_(gate.up.weight)
            nn.init.constant_(gate.up.bias, 1.0)
        for gate in self.ffn.sh_gate:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, 1.0)

    def _proj_q(self, xn, cos, sin, wq, loop_t, b_idx):
        q = split_heads(wq(xn), self.h, self.dh)
        norm = self.qn0 if loop_t == 0 else self.qn_b[b_idx]
        cap = self.l0_scale_max if loop_t == 0 else self.body_scale_max
        scale = self.qk_log_scale_loops[loop_t].clamp(-2.0, cap).exp().view(1, self.h, 1, 1).to(q.dtype)
        return apply_rope_q(norm(q), cos, sin) * scale

    def _proj_kv(self, xn, cos, sin, wk, wv, loop_t, b_idx):
        k = split_heads(wk(xn), self.hkv, self.dh)
        v = split_heads(wv(xn), self.hkv, self.dh)
        norm = self.kn0 if loop_t == 0 else self.kn_b[b_idx]
        return apply_rope_q(norm(k), cos, sin), v

    def forward(self, ids):
        batch, length = ids.shape
        x = self.emb(ids)
        cos, sin = self.cos[:, :, :length], self.sin[:, :, :length]
        sources = [unit_rms(x)]
        local_mask = causal_mask(length, ids.device, self.swa_window)
        xn = self.n1[0](x)
        q0 = self._proj_q(xn, cos, sin, self.attn0_wq, 0, -1)
        k0, v0 = self._proj_kv(xn, cos, sin, self.attn0_wk, self.attn0_wv, 0, -1)
        y0 = self.attend(0, q0, k0, v0, local_mask, self.swa_window, softcap_sdpa)
        y0 = self.yn_src(y0).transpose(1, 2).reshape(batch, length, self.d_attn)
        x = x + self.attn0_wo(y0 * self.og_l0(xn).to(y0.dtype))
        x = x + self.ffn(self.n2[0](x), 0, self.shared_stage_map[0])
        sources.append(unit_rms(x))

        k_cur, v_fused = k0, v0
        raw_slots = [v0]
        for loop in range(1, self.n_loops):
            block = self.body_layer_map[loop - 1]
            mix = self.tok_mixer_attn(loop, sources)
            xn = self.n1[loop](x + self.tokmix_alpha_attn[loop].to(x.dtype) * mix)
            q = self._proj_q(xn, cos, sin, self.body_wq[block], loop, block)
            if loop in self.ref_set:
                k_cur, latest = self._proj_kv(xn, cos, sin, self.body_wk[block], self.body_wv[block], loop, block)
                if self.arm == "v6" or self.fusion_transform is not None:
                    raw_slots.append(latest)
                gates = None
                v_fused = latest
                if self.arm == "v6":
                    count = len(raw_slots)
                    gate_logits = self.slot_gates[count - 2](xn).view(batch, length, self.hkv, count)
                    gates = gate_logits.softmax(-1).permute(0, 2, 1, 3).to(latest.dtype)
                    v_fused = sum(gates[..., i:i + 1] * value for i, value in enumerate(raw_slots))
                if self.fusion_transform is not None:
                    v_fused = self.fusion_transform(loop, v0, tuple(raw_slots), gates, v_fused)

            window = self.swa_window if loop in self.swa_loops else None
            mask = local_mask if window is not None else None
            values = torch.cat((v0, v_fused), dim=-1)
            y_raw, y_src = self.attend(loop, q, k_cur, values, mask, window).split(self.dh, dim=-1)
            y_raw, y_src = self.yn_raw(y_raw), self.yn_src(y_src)
            gate = self.q_gates[loop - 1](xn).sigmoid().transpose(1, 2).unsqueeze(-1).to(y_raw.dtype)
            raw = (gate * y_raw).transpose(1, 2).reshape(batch, length, self.d_attn)
            src = ((1 - gate) * y_src).transpose(1, 2).reshape(batch, length, self.d_attn)
            src = src * self.og_body[block](xn).to(src.dtype)
            x = x + self.body_wo[block](src + self.raw_scale[loop - 1].to(raw.dtype) * raw)

            mix = self.tok_mixer_ffn(loop, sources)
            xf = self.n2[loop](x + self.tokmix_alpha_ffn[loop].to(x.dtype) * mix)
            x = x + self.ffn(xf, loop, self.shared_stage_map[loop])
            sources.append(unit_rms(x))
        return self.head(self.nf(x))


class DenseBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, hidden = cfg["d_model"], cfg["d_ff"]
        self.h, self.dh = cfg["n_heads"], cfg["head_dim"]
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.apply(init_module)

    def forward(self, x, cos, sin, loop, attend):
        xn = self.n1(x)
        q = apply_rope_q(split_heads(self.wq(xn), self.h, self.dh), cos, sin)
        k = apply_rope_q(split_heads(self.wk(xn), self.h, self.dh), cos, sin)
        v = split_heads(self.wv(xn), self.h, self.dh)
        y = attend(loop, q, k, v, None, None)
        x = x + self.o(y.transpose(1, 2).flatten(-2))
        xn = self.n2(x)
        return x + self.down(F.silu(self.gate(xn)) * self.up(xn))


class DenseLM(AttentionReplay):
    def __init__(self, cfg, arm):
        super().__init__()
        self.cfg, self.arm = cfg, arm
        self.n_loops = cfg["n_loops"]
        d, vocab = cfg["d_model"], cfg["vocab"]
        self.emb = nn.Embedding(vocab, d)
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        init_module(self.emb)
        # Both dense arms consume the same RNG prefix through block zero.
        self.blocks = nn.ModuleList([DenseBlock(cfg)])
        if arm == "stack":
            self.blocks.extend(DenseBlock(cfg) for _ in range(self.n_loops - 1))
        register_rope(self, cfg)

    def forward(self, ids):
        x = self.emb(ids)
        length = ids.shape[1]
        cos, sin = self.cos[:, :, :length], self.sin[:, :, :length]
        for loop in range(self.n_loops):
            block = self.blocks[0 if self.arm == "loop" else loop]
            x = block(x, cos, sin, loop, self.attend)
        return self.head(self.nf(x))
