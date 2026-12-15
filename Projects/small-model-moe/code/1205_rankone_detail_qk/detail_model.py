"""Wrap only the registered attention blocks of the native A0 model."""
import contextlib

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from a0_formal import ReplayLoadCounts
from detail_attention import DetailAttention
from model import Qwen3Config, _rope
from train import configure_rankone_layers


class RankOneDetailA0(nn.Module):
    def __init__(self, native, cfg):
        super().__init__()
        self.embed, self.norm, self.layers = native.embed, native.norm, native.blocks
        self.config, self.ce_fn = native.config, type(native)._ce
        self.options = Qwen3Config(**cfg["model"])
        self.detail_layers = tuple(cfg["detail_qk"]["target_layers"])
        self.recompute_layers = set(cfg["training"]["recompute_split_layers"])
        self.eval_step = 0
        for index in self.detail_layers:
            block = self.layers[index]
            block.self_attn = DetailAttention(block.attn, self.options, cfg["detail_qk"])
            del block.attn
        self.target_names = configure_rankone_layers(self, cfg)

    @property
    def output_weight(self):
        return self.embed.weight

    @property
    def blocks(self):
        return self.layers

    def block(self, block, x, valid, positions, rotary, use_aux):
        normed = block.norm1(x)
        if hasattr(block, "self_attn"):
            attention, _, aux = block.self_attn(normed, *rotary, valid=valid if use_aux else None)
        else:
            attention, aux = block.attn(normed, positions, None), None
        x = x + attention
        return x + block.moe(block.norm2(x), valid), aux

    def features(self, tokens, valid, use_aux):
        x = self.embed(tokens)
        positions = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
        dtype = torch.get_autocast_gpu_dtype() if tokens.is_cuda and torch.is_autocast_enabled() else x.dtype
        rotary = _rope(tokens.shape[1], self.options.head_dim, self.options.rope_theta, tokens.device, dtype)
        auxiliary = []
        for index, block in enumerate(self.layers):
            if self.training and index in self.recompute_layers:
                def run(hidden, current=block):
                    return self.block(current, hidden, valid, positions, rotary, use_aux)

                def contexts(current=block):
                    return contextlib.nullcontext(), ReplayLoadCounts(current.moe)

                x, aux = checkpoint(run, x, use_reentrant=False, context_fn=contexts)
            else:
                x, aux = self.block(block, x, valid, positions, rotary, use_aux)
            if aux is not None:
                auxiliary.append(aux)
        return x, auxiliary

    def forward_features(self, tokens):
        x, _ = self.features(tokens, torch.ones_like(tokens, dtype=torch.bool), False)
        return x, self.norm(x)

    def forward(self, tokens, targets, step=0):
        valid = targets.ne(-100)
        x, auxiliary = self.features(tokens, valid, self.training)
        ce, count = self.ce_fn(self, self.norm(x), targets, valid)
        if auxiliary:
            reconstruction, balance, loads = zip(*auxiliary)
            return ce, count, torch.stack(reconstruction).mean(), torch.stack(balance).mean(), torch.stack(loads)
        return ce, count, None, None, None
