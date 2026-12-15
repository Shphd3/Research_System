"""A0 causal LM with a narrow residual and layer-dependent expert eligibility."""

from dataclasses import dataclass

import torch
from torch import nn

from moe_baseline.model import Attention, Block, DenseAlignedMoE, MoeConfig, RMSNorm, SparseMoE


@dataclass
class NarrowConfig(MoeConfig):
    first_two_pool_layer: int = 4
    context_experts: int = 4
    context_top_k: int = 1

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.first_two_pool_layer < self.num_hidden_layers:
            raise ValueError("Two-pool layers must be a nonempty suffix")
        detail_experts = self.num_experts - self.context_experts
        detail_top_k = self.num_experts_per_tok - self.context_top_k
        if not 0 < self.context_top_k <= self.context_experts or not 0 < detail_top_k <= detail_experts:
            raise ValueError("Both pools must have enough experts for their selections")
        if self.context_top_k * detail_experts != detail_top_k * self.context_experts:
            raise ValueError("The inherited common load target requires equal pool selection fractions")


class TwoPoolMoE(SparseMoE):
    def __init__(self, config):
        super().__init__(config)
        self.context_experts = config.context_experts
        self.context_top_k = config.context_top_k

    def route(self, flat_hidden):
        probabilities = self.router(flat_hidden).float().softmax(dim=-1)
        selection_score = probabilities + self.load_bias
        boundary = self.context_experts
        context = selection_score[:, :boundary].topk(self.context_top_k, dim=-1).indices
        detail = selection_score[:, boundary:].topk(self.top_k - self.context_top_k, dim=-1).indices
        selected = torch.cat((context, detail + boundary), dim=-1)
        selected_probability = probabilities.gather(-1, selected)
        gates = selected_probability / selected_probability.sum(-1, keepdim=True).clamp_min(
            torch.finfo(torch.float32).tiny
        )
        return probabilities, selected, gates


class NarrowBlock(Block):
    def __init__(self, config, index):
        nn.Module.__init__(self)
        self.norm1 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = Attention(config)
        moe = SparseMoE if index < config.first_two_pool_layer else TwoPoolMoE
        self.moe = moe(config)


class NarrowResidualMoE(DenseAlignedMoE):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config if isinstance(config, NarrowConfig) else NarrowConfig.from_dict(config)
        config = self.config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(NarrowBlock(config, i) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = None if config.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init)

    @torch.no_grad()
    def load_a0_initial(self, source):
        """Copy shared prefixes and use each original expert neuron exactly once."""
        for name, target in self.state_dict().items():
            if ".moe.experts." in name:
                prefix, suffix = name.split(".experts.")
                expert_id, suffix = suffix.split(".", 1)
                expert_id = int(expert_id)
                origin = source[f"{prefix}.experts.{expert_id // 2}.{suffix}"]
                width = self.config.intermediate_size
                start = expert_id % 2 * width
                if suffix == "down.weight":
                    available = origin[:self.config.hidden_size, start:start + width]
                    target[:, :available.shape[1]].copy_(available)
                else:
                    available = origin[start:start + width, :self.config.hidden_size]
                    target[:available.shape[0]].copy_(available)
            elif name.endswith(".moe.router.weight"):
                target[::2].copy_(source[name][:, :self.config.hidden_size])
            elif not (name.endswith(".moe.load_bias") or name.endswith(".moe.load_bias_updates")):
                present = source[name]
                target.copy_(present[tuple(slice(size) for size in target.shape)])

    def budget(self):
        counts = self.parameter_counts()
        config = self.config
        active_expert = counts["experts"] * config.num_experts_per_tok // config.num_experts
        attention_linear = config.num_hidden_layers * config.hidden_size * config.head_dim * (
            2 * config.num_attention_heads + 2 * config.num_key_value_heads
        )
        vocab_projection = config.hidden_size * config.vocab_size
        return dict(
            **counts,
            active=counts["shared"] + counts["router"] + active_expert,
            active_expert=active_expert,
            attention_linear_mac_per_token=attention_linear,
            vocab_projection_mac_per_target=vocab_projection,
            linear_mac_per_full_target=active_expert + counts["router"] + attention_linear + vocab_projection,
        )
