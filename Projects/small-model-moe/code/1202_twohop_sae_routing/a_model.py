"""Six-layer frozen-Qwen adapter, plus explicit hooks on actual attention writes."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LEGACY = Path(__file__).resolve().parent.parent / "1201_spectral_training"
sys.path.insert(0, str(LEGACY))
from split_model import SplitModel, rms, WIDTH, HEAD, H, KV

LAYERS = tuple(range(12, 18))


class QKVUpdate(nn.Module):
    def __init__(self, rank, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.down = nn.Parameter(torch.empty(3, rank, WIDTH))
        self.up = nn.ParameterList([nn.Parameter(torch.zeros(n, rank))
                                    for n in (H*HEAD, KV*HEAD, KV*HEAD)])
        nn.init.uniform_(self.down, -WIDTH**-.5, WIDTH**-.5, generator=generator)

    def forward(self, x):
        rows = F.linear(x, self.down.flatten(0, 1).to(x.dtype)).unflatten(-1, self.down.shape[:2])
        return torch.cat([F.linear(rows[..., i, :], up.to(x.dtype))
                          for i, up in enumerate(self.up)], -1)

    def weight(self):
        return torch.cat([up.float() @ self.down[i].float() for i, up in enumerate(self.up)])


class LookupModel(SplitModel):
    def __init__(self, seed=17, rank=16, device="cuda", dtype=torch.bfloat16):
        super().__init__("A", seed, dtype, device)
        del self.attn
        self.seed, self.rank = seed, rank
        self.updates = nn.ModuleDict({str(i): QKVUpdate(rank, seed + i).to(device)
                                      for i in LAYERS})
        self.register_buffer("fp32_head", self.embed.weight.detach().float(), persistent=False)

    def forward_features(self, ids, positions=None, capture=(), hook=None):
        x = self.embed(ids)
        rope = self.rope(ids)
        traces = {}
        for i, layer in enumerate(self.layers):
            pre = rms(x, layer.pre)
            attn = layer.attn
            if i in LAYERS or i in capture or hook is not None:
                flat = attn.qkv(pre)
                if i in LAYERS:
                    flat = flat + self.updates[str(i)](pre)
                q, k, v = attn.qkv_heads(flat, rope)
                write = attn.o_proj(attn.attend(q, k, v))
                if hook is not None:
                    write = hook(i, layer, pre, rope, q, k, v, write)
                if i in capture:
                    traces[i] = dict(x=pre, rope=rope, q=q, k=k, v=v, write=write)
            else:
                write = attn(pre, rope)
            x = layer.finish(x, write)
        if positions is not None:
            x = x[torch.arange(len(x), device=x.device)[:, None], positions]
        return rms(x, self.norm), traces

    def scores(self, ids, positions, choices=None, hook=None):
        x, _ = self.forward_features(ids, positions, hook=hook)
        weight = self.fp32_head if choices is None else self.fp32_head[choices]
        return F.linear(x.float(), weight)

    def save_adapter(self, path, metadata):
        import os
        temporary = Path(path).with_suffix(".partial")
        torch.save(dict(seed=self.seed, rank=self.rank, state=self.updates.state_dict(),
                        **metadata), temporary)
        os.replace(temporary, path)

    @classmethod
    def from_checkpoint(cls, path, device="cuda"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        result = cls(checkpoint["seed"], checkpoint["rank"], device)
        result.updates.load_state_dict(checkpoint["state"])
        result.requires_grad_(False)
        return result
