"""Platform A: causal sequence compression, width, lexical and depth ablations."""
import torch
from torch import nn
import torch.nn.functional as F

from train_d3_v6_ceiling import (
    PerTokenSourceMixer, RMSNorm, V6LeanLoopLM, _flex_attn_compiled, _softcap_12,
    get_d3_v6_configs, unit_rms,
)

ARMS = {
    "base": {}, "unet2": {"stride": 2}, "unet4": {"stride": 4},
    "narrow": {"d_model": 256}, "kv128": {"kv_rank": 128},
    "hash2": {"ngram": 2}, "hash23": {"ngram": 3}, "exit": {"aux_ntp": .2},
}


def config(arm, steps=3000):
    cfg = dict(get_d3_v6_configs()["D3_v6_d640_iso440m"])
    # A fresh KV projection starts each stage, including the return to full T.
    cfg.update(name=f"A_{arm}", seq=512, vocab=16384, d_model=512, residual=512,
               n_routed=31, d_expert=352, d_shared=352, swa_window=128,
               kv_refresh_loops=[1, 2, 4, 7], seed=0, warmup=150, lr=.001,
               global_batch=64, micro_batch=32, steps=steps, eval_every=300,
               stride=1, kv_rank=0, ngram=0, aux_ntp=0., hash_rows=65536, hash_dim=64)
    cfg.update(ARMS[arm])
    return cfg


def expand_completed(z, stride, length):
    """Time axis -2. At t only chunks ending at or before t are available."""
    padded = F.pad(z, (0, 0, 1, 0))
    index = (torch.arange(length, device=z.device) + 1) // stride
    return padded.index_select(-2, index)


def ntp(logits, ids):
    return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), ids[:, 1:].reshape(-1))


class LoopA(V6LeanLoopLM):
    def __init__(self, cfg):
        super().__init__(cfg)
        d, r, L = self.d, cfg["residual"], self.n_loops
        self.stride = cfg["stride"]
        self.aux_ntp = cfg["aux_ntp"]
        self.order = cfg["ngram"]
        self.rank = cfg["kv_rank"]
        self.narrow = d != r
        if self.narrow:
            # Keep the residual, vocabulary and all depth sources wide.
            self.emb = nn.Embedding(cfg["vocab"], r)
            self._init(self.emb)
            self.head = nn.Linear(r, cfg["vocab"], bias=False)
            self.head.weight = self.emb.weight
            self.nf = RMSNorm(r)
            self.tok_mixer_attn = PerTokenSourceMixer(r, L, L + 2)
            self.tok_mixer_ffn = PerTokenSourceMixer(r, L, L + 2)
            self.read = nn.ModuleList(nn.Linear(r, d, bias=False) for _ in range(2))
            self.write = nn.ModuleList(nn.Linear(d, r, bias=False) for _ in range(2))
        if self.rank:
            self.kv_down = nn.ModuleList(nn.Linear(d, self.rank, bias=False) for _ in range(4))
            for layer in [self.attn0_wk, self.attn0_wv, *self.body_wk, *self.body_wv]:
                layer.in_features = self.rank
                layer.weight = nn.Parameter(torch.empty(self.d_kv, self.rank))
                self._init(layer)
        if self.order:
            # Equal total storage for the two hash arms. Prefix "no match" is zero.
            self.rows = cfg["hash_rows"] // (self.order - 1)
            self.emb_hash = nn.Embedding(cfg["hash_rows"], cfg["hash_dim"])
            self._init(self.emb_hash)
            self.lex = nn.Linear(cfg["hash_dim"], r, bias=False)
            self.lex_gate = nn.Parameter(torch.tensor(0.5))
        if self.aux_ntp:
            self.exit_norm = RMSNorm(r)

    def lexical(self, ids):
        prev = F.pad(ids[:, :-1], (1, 0))
        # Mix high bits as well as low bits before reducing to a power of two.
        def lookup(key, offset, missing):
            key = (key ^ (key >> 16)) * 0x45d9f3b
            h = (key ^ (key >> 16)) % self.rows + offset
            return F.pad(self.emb_hash(h[:, missing:]), (0, 0, missing, 0))

        pair = prev * self.cfg["vocab"] + ids
        mem = lookup(pair, 0, 1)
        if self.order == 3:
            triple = F.pad(prev[:, :-1], (1, 0)) * self.cfg["vocab"] ** 2 + pair
            mem = (mem + lookup(triple, self.rows, 2)) * (2 ** -.5)
        return self.lex_gate * self.lex(mem)

    def forward(self, ids, targets=None, threshold=None):
        if threshold is not None and (self.training or not self.aux_ntp or targets is not None):
            raise ValueError("exit thresholds are for evaluation of the auxiliary NTP arm")
        B, length = ids.shape
        s = self.stride
        if length < s:
            raise ValueError("need at least one complete chunk")
        x = self.emb(ids)
        if self.order:
            x = x + self.lexical(ids)
        sources, slots = [unit_rms(x)], []
        active = early = None
        cos, sin = self.cos[:, :, :length], self.sin[:, :, :length]
        for t in range(self.n_loops):
            if s > 1 and t == 4:
                skip, orig_src, orig_slots = x, sources, slots
                # Mean pool *completed* chunks. A's V slots refer to their endpoints.
                pooled = x[:, :length // s * s].reshape(B, -1, s, x.size(-1)).mean(2)
                x = pooled
                sources = [unit_rms(x)]
                slots = [v[:, :, s-1::s] for v in slots]
                cos, sin = cos[:, :, s-1::s], sin[:, :, s-1::s]
            if s > 1 and t == 7:
                x = skip + expand_completed(x - pooled, s, length)
                sources = orig_src + [unit_rms(x)]
                slots = orig_slots + [expand_completed(slots[-1], s, length)]
                cos, sin = self.cos[:, :, :length], self.sin[:, :, :length]

            T = x.shape[1]
            j = self.body_layer_map[t - 1] if t else -1
            z = x if not t else x + self.tokmix_alpha_attn[t] * self.tok_mixer_attn(t, sources)
            xn = self.n1[t](self.read[0](z).float() if self.narrow else z)
            q = self._proj_q(xn, cos, sin, self.body_wq[j] if t else self.attn0_wq, t, j)
            if t == 0 or t in self.ref_set:
                kv = self.kv_down[j + 1](xn) if self.rank else xn
                k, v = self._proj_kv(kv, cos, sin, self.body_wk[j] if t else self.attn0_wk,
                                     self.body_wv[j] if t else self.attn0_wv, t, j)
                slots.append(v)
                if t:
                    n = len(slots)
                    sw = self.slot_gates[n - 2](xn).view(B, T, self.hkv, n).softmax(-1)
                    sw = sw.transpose(1, 2).to(v.dtype)
                    fused = sum(sw[..., i:i+1] * value for i, value in enumerate(slots))
            window = self.swa_window if t in self.swa_loops else None
            if window and 4 <= t < 7:
                window //= s
            mask = self._get_block_mask(T, window, ids.device)
            values = torch.cat((slots[0], fused), -1) if t else slots[0]
            y = _flex_attn_compiled(q, k, values, score_mod=None if t else _softcap_12,
                                    block_mask=mask, enable_gqa=self.h != self.hkv)
            if t:
                raw, src = y.split(self.dh, -1)
                gate = self.q_gates[t-1](xn).sigmoid().view(B, T, self.h, 1).transpose(1, 2)
                raw = (gate * self.yn_raw(raw)).transpose(1, 2).reshape(B, T, -1)
                src = ((1 - gate.float()) * self.yn_src(src)).transpose(1, 2).reshape(B, T, -1)
                a = self.body_wo[j](self.og_body[j](xn) * src + self.raw_scale[t-1] * raw)
            else:
                src = self.yn_src(y).transpose(1, 2).reshape(B, T, -1)
                a = self.attn0_wo(src * self.og_l0(xn))
            x = x + (self.write[0](a) if self.narrow else a)
            z = x if not t else x + self.tokmix_alpha_ffn[t] * self.tok_mixer_ffn(t, sources)
            xf = self.n2[t](self.read[1](z).float() if self.narrow else z)
            if active is not None:
                # Attention remains dense for causal context. Only live tokens enter MoE.
                xf = xf.flatten(0, 1).index_select(0, active).unsqueeze(0)
            f, _ = self.ffn(xf, step_idx=t, shared_stage_idx=self.shared_stage_map[t])
            if active is None:
                x = x + (self.write[1](f) if self.narrow else f)
            else:
                live = x.flatten(0, 1).index_select(0, active) + f[0]
                x = frozen.index_copy(0, active, live).view(B, T, -1)
            sources.append(unit_rms(x))
            if t == 3 and self.aux_ntp and (targets is not None or threshold is not None):
                early = self.head(self.exit_norm(x))
                if threshold is not None:
                    conf = early.float().softmax(-1).amax(-1)
                    active = (conf < threshold).reshape(-1).nonzero().flatten()
                    if not active.numel():
                        return early, B * T
                    frozen = x.flatten(0, 1)

        if active is not None:
            final = self.head(self.nf(x.flatten(0, 1).index_select(0, active)))
            early.flatten(0, 1).index_copy_(0, active, final)
            return early, B * length - active.numel()
        logits = self.head(self.nf(x))
        if targets is None:
            return logits, 0
        loss = ntp(logits, targets)
        if early is not None:
            loss = loss + self.aux_ntp * ntp(early, targets)
        return loss, 0
