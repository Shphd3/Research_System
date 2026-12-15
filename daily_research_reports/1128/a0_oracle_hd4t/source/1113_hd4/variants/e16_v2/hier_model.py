"""HA5 uses an externally supplied or detached dictionary path, with unit expert weights."""
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from moe_baseline.model import Attention, DenseAlignedMoE, Expert, MoeConfig, RMSNorm
from tree import route_deltas

LEVEL_WIDTHS = (2, 4, 8, 16)
LOAD_BIAS_RATE = 0.001


class TreeMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        root_width, branch_width = dim * 13 // 8, dim * 11 // 32
        self.root = Expert(SimpleNamespace(hidden_size=dim, intermediate_size=root_width))
        expert_config = SimpleNamespace(hidden_size=dim, intermediate_size=branch_width)
        self.experts = nn.ModuleList(Expert(expert_config) for _ in range(sum(LEVEL_WIDTHS)))
        self.register_buffer("counts", torch.zeros(30, dtype=torch.long), persistent=False)
        self.register_buffer("load_bias", torch.zeros(15, dtype=torch.float32))
        self.collect = False
        self.last_routes = None
        self.last_route_delta = None

    def forward(self, x, path, valid, gates=None):
        flat = x.reshape(-1, x.shape[-1])
        path = path.detach()
        self.last_routes = path
        keys = path.unbind(dim=1)
        order = [key.argsort(stable=True) for key in keys]
        counts = [torch.bincount(key, minlength=width) for key, width in zip(keys, LEVEL_WIDTHS)]
        sizes = torch.cat(counts).tolist()
        if self.collect:
            self.counts += torch.cat([
                torch.zeros(width, device=x.device, dtype=torch.long).scatter_add_(0, key, valid.long())
                for key, width in zip(keys, LEVEL_WIDTHS)
            ])

        # Keep empty experts in the autograd graph so every DDP rank has the
        # same parameter hooks. Each position is assigned once per level.
        output = self.root(flat).float()
        offset = 0
        for depth, (width, sort) in enumerate(zip(LEVEL_WIDTHS, order)):
            chunks = flat.index_select(0, sort).split(sizes[offset:offset + width], dim=0)
            outputs = torch.cat([
                expert(chunk)
                for expert, chunk in zip(self.experts[offset:offset + width], chunks)
            ])
            if gates is not None:
                gate = gates[:, depth].index_select(0, sort).to(outputs.dtype)
                outputs = outputs * gate[:, None]
            output = output.index_add(0, sort, outputs.float())
            offset += width
        return output.reshape_as(x)


class HierBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = Attention(config)
        self.moe = TreeMoE(config)

    def forward(self, x, positions, valid, layer, target, teacher_deltas, side, samples, trees,
                diagnostics, gate_beta, gate_observer):
        residual = x + self.attn(self.norm1(x), positions, None)
        normalized = self.norm2(residual)
        flat = normalized.detach().reshape(-1, normalized.shape[-1])
        if side is not None:
            route = side.path(layer, flat, tree=None if trees is None else trees[layer],
                              bias=self.moe.load_bias, return_delta=diagnostics)
        elif teacher_deltas is not None:
            route = route_deltas(teacher_deltas, self.moe.load_bias, return_delta=diagnostics)
        else:
            route = target
        if diagnostics:
            path, self.moe.last_route_delta = route
        else:
            path = route
            self.moe.last_route_delta = None
        if path is None or path.shape != (len(flat), 4):
            raise ValueError("HA5 requires one complete routing path per position")
        expert_input = normalized
        gates = None
        if side is not None and (gate_beta != 0 or gate_observer is not None):
            if gate_observer is None:
                gate_input = normalized
            else:
                # Separate backward edges isolate the two contributions to
                # the same norm2 output, with no numerical forward change.
                expert_input = normalized.view_as(normalized)
                gate_input = normalized.view_as(normalized)
            gates, margins, fresh_path = side.gate(
                layer, gate_input.reshape_as(flat), path, self.moe.load_bias, gate_beta,
                diagnostics=gate_observer is not None)
            if gate_observer is not None:
                gate_observer.observe(layer, gate_input, expert_input, path, valid, gates, margins, fresh_path)
        sample = None if samples is None else flat.index_select(0, samples)
        return residual + self.moe(expert_input, path, valid, gates=gates), sample


class HierLM(DenseAlignedMoE):
    def __init__(self, config):
        nn.Module.__init__(self)
        if config.gradient_checkpointing:
            raise ValueError("HA5 inherits the A-series setting gradient_checkpointing=false")
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(HierBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = None if config.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        branch = sum(p.numel() for block in self.blocks for p in block.moe.experts.parameters())
        root_width = self.blocks[0].moe.root.gate.out_features
        branch_width = self.blocks[0].moe.experts[0].gate.out_features
        return dict(total=total, active=total - branch + branch * 4 // 30,
                    root_width=root_width, branch_width=branch_width,
                    active_swiglu_width=root_width + 4 * branch_width,
                    total_swiglu_width=root_width + 30 * branch_width,
                    active_definition="shared backbone, root and four selected experts per layer")

    def begin_load_step(self):
        for block in self.blocks:
            block.moe.counts.zero_()
            block.moe.collect = True

    @torch.no_grad()
    def end_load_step(self):
        counts = torch.stack([block.moe.counts for block in self.blocks])
        if dist.is_initialized():
            dist.all_reduce(counts)
        for block in self.blocks:
            block.moe.collect = False
        return counts.reshape(len(self.blocks), 15, 2)

    def load_biases(self):
        return torch.stack([block.moe.load_bias for block in self.blocks])

    @torch.no_grad()
    def update_load_bias(self, counts):
        # Counts were reduced globally once. Unvisited or equally loaded
        # siblings have a zero sign and leave their bias unchanged.
        signs = (counts[..., 0] - counts[..., 1]).sign()
        for block, change in zip(self.blocks, signs):
            block.moe.load_bias.add_(change, alpha=LOAD_BIAS_RATE)

    def forward_features(self, x, *, load_mask=None, target=None, teacher_deltas=None,
                         side=None, samples=None, trees=None, diagnostics=False, gate_beta=0.,
                         gate_observer=None):
        if sum(x is not None for x in (target, teacher_deltas, side)) != 1 or (diagnostics and target is not None):
            raise ValueError("Provide teacher deltas, one dictionary per layer, or an explicit test path")
        if x.ndim != 2 or x.dtype != torch.long or x.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Expected int64 packed token sequences")
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        valid = torch.ones_like(x, dtype=torch.bool) if load_mask is None else load_mask
        h = self.embed(x)
        captured = []
        for layer, block in enumerate(self.blocks):
            h, sample = block(h, pos, valid.flatten(), layer, target, teacher_deltas,
                              side, samples, trees, diagnostics, gate_beta, gate_observer)
            if sample is not None:
                captured.append(sample)
        return self.norm(h), captured

    def forward(self, x, y, *, target=None, teacher_deltas=None, side=None, samples=None,
                gate_beta=0., gate_observer=None):
        h, captured = self.forward_features(x, load_mask=y.ne(-100), target=target,
                                            teacher_deltas=teacher_deltas, side=side, samples=samples,
                                            gate_beta=gate_beta, gate_observer=gate_observer)
        ce, tokens = self._ce(h, y, torch.ones_like(y, dtype=torch.bool))
        return ce, tokens, captured
