"""A0 blocks followed by the final four engine-aligned HA5 blocks."""

import torch
import torch.distributed as dist
from torch import nn

from hier_model import HierBlock, LOAD_BIAS_RATE
from moe_baseline.model import Block, DenseAlignedMoE, MoeConfig, RMSNorm


class HD4LM(DenseAlignedMoE):
    """Use unmodified native and tree block implementations at their boundaries."""

    def __init__(self, config, deep_mode="tree"):
        if deep_mode not in {"tree", "native"}:
            raise ValueError(f"Unsupported deep_mode {deep_mode!r}")
        if not isinstance(config, MoeConfig):
            config = MoeConfig.from_dict(config)
        if config.gradient_checkpointing or config.num_hidden_layers < 4:
            raise ValueError("HD4 requires at least four layers and A0's non-checkpointed blocks")
        self.deep_mode = deep_mode
        self.deep_start = config.num_hidden_layers - 4 if deep_mode == "tree" else config.num_hidden_layers
        self.last_native_load = {}
        if deep_mode == "native":
            super().__init__(config)
            return

        nn.Module.__init__(self)
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(
            (Block if layer < self.deep_start else HierBlock)(config)
            for layer in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = None
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init)

    @property
    def native_blocks(self):
        return tuple(self.blocks[layer] for layer in range(self.deep_start))

    @property
    def deep_blocks(self):
        return tuple(self.blocks[layer] for layer in range(self.deep_start, len(self.blocks)))

    def load_a0_initial(self, weights):
        """Copy all A0 tensors except the replaced deep experts and routers."""
        if self.deep_mode == "native":
            self.load_state_dict(weights)
            return
        deep_prefixes = tuple(f"blocks.{layer}.moe." for layer in range(self.deep_start, len(self.blocks)))
        shared = {key: value for key, value in weights.items() if not key.startswith(deep_prefixes)}
        result = self.load_state_dict(shared, strict=False)
        expected = {key for key in self.state_dict() if key.startswith(deep_prefixes)}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise RuntimeError(f"Unmatched A0 initial state: {result}")

    def parameter_counts(self):
        if self.deep_mode == "native":
            return super().parameter_counts()
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for block in self.native_blocks:
            one = sum(p.numel() for p in block.moe.experts[0].parameters())
            inactive += one * (block.moe.num_experts - block.moe.top_k)
        for block in self.deep_blocks:
            one = sum(p.numel() for p in block.moe.experts[0].parameters())
            inactive += one * (len(block.moe.experts) - 4)
        root_width = self.deep_blocks[0].moe.root.gate.out_features
        branch_width = self.deep_blocks[0].moe.experts[0].gate.out_features
        return dict(total=total, active=total - inactive, root_width=root_width,
                    branch_width=branch_width, active_swiglu_width=root_width + 4 * branch_width,
                    total_swiglu_width=root_width + 30 * branch_width,
                    native_layer_moe_parameters=sum(p.numel() for p in self.native_blocks[0].moe.parameters()),
                    deep_layer_moe_parameters=sum(p.numel() for p in self.deep_blocks[0].moe.parameters()))

    def begin_load_step(self):
        for block in self.native_blocks:
            block.moe.begin_load_step()
        for block in self.deep_blocks:
            block.moe.counts.zero_()
            block.moe.collect = True

    @torch.no_grad()
    def end_load_step(self, update_rate=None, process_group=None):
        rate = self.config.load_bias_update_rate if update_rate is None else update_rate
        self.last_native_load = {
            f"layer_{index}": block.moe.end_load_step(rate, process_group)
            for index, block in enumerate(self.native_blocks)
        }
        if not self.deep_blocks:
            return self.last_native_load
        counts = torch.stack([block.moe.counts for block in self.deep_blocks])
        if dist.is_initialized():
            dist.all_reduce(counts, group=process_group)
        for block in self.deep_blocks:
            block.moe.collect = False
        return counts.reshape(len(self.deep_blocks), 15, 2)

    def load_biases(self):
        return torch.stack([block.moe.load_bias for block in self.deep_blocks])

    @torch.no_grad()
    def update_load_bias(self, counts):
        signs = (counts[..., 0] - counts[..., 1]).sign()
        for block, change in zip(self.deep_blocks, signs):
            block.moe.load_bias.add_(change, alpha=LOAD_BIAS_RATE)

    def forward_features(self, x, *, load_mask=None, target=None, teacher_deltas=None,
                         side=None, samples=None, trees=None, diagnostics=False, gate_beta=0.,
                         gate_observer=None):
        if self.deep_mode == "native":
            _, hidden = DenseAlignedMoE.forward_features(self, x, load_mask=load_mask)
            return hidden, []
        if sum(source is not None for source in (target, teacher_deltas, side)) != 1 or (diagnostics and target is not None):
            raise ValueError("Provide teacher votes, a dictionary per deep layer, or an explicit path")
        if x.ndim != 2 or x.dtype != torch.long or x.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Expected int64 packed token sequences")
        positions = torch.arange(x.shape[1], device=x.device).expand_as(x)
        valid = torch.ones_like(x, dtype=torch.bool) if load_mask is None else load_mask
        h = self.embed(x)
        for block in self.native_blocks:
            h = block(h, positions, None, valid)
        captured = []
        for local_layer, block in enumerate(self.deep_blocks):
            h, sample = block(h, positions, valid.flatten(), local_layer, target,
                              teacher_deltas, side, samples, trees, diagnostics, gate_beta, gate_observer)
            if sample is not None:
                captured.append(sample)
        return self.norm(h), captured

    def forward(self, x, y, *, target=None, teacher_deltas=None, side=None, samples=None,
                gate_beta=0., gate_observer=None):
        hidden, captured = self.forward_features(x, load_mask=y.ne(-100), target=target,
                                                teacher_deltas=teacher_deltas, side=side, samples=samples,
                                                gate_beta=gate_beta, gate_observer=gate_observer)
        ce, tokens = self._ce(hidden, y, torch.ones_like(y, dtype=torch.bool))
        return ce, tokens, captured
