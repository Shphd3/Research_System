"""Add causal history reads to the native dense-aligned MoE."""
from contextlib import nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from moe_baseline.model import DenseAlignedMoE, rotary

from e1_model import _disable_autocast, prior_gate_features
from e40_recall import recall_left_cue, recall_positions, recall_read
from e53_match import recalled_values, soft_match


RULES = ('standard', 'rec_match_half', 'soft_detach', 'sep_add', 'soft_forward')
MAX_CONTEXT = 2048


def mix_soft_read(attention, values, normalized, gate, rule, match, repeat, *, training):
    probabilities, mass, cue = match
    with _disable_autocast(attention.device):
        bank = values.detach() if rule == 'soft_forward' else values
        # The match is shared across heads. Expand only the recalled result.
        recalled = recalled_values(bank, bank, probabilities, successor=True).repeat_interleave(repeat, dim=1)
        features = prior_gate_features(normalized)
        cue_feature = cue.unsqueeze(-1) * math.sqrt(features.shape[-1])
        weight = gate.weight.float()
        if rule == 'sep_add':
            logits = F.linear(torch.cat((features, cue_feature), dim=-1), weight, gate.bias.float())
        else:
            logits = F.linear(features, weight[:, :-1].contiguous(), gate.bias.float())
            logits = logits + cue_feature * weight[:, -1]
        alpha = ((.5 if training else .25) * logits.tanh()).transpose(1, 2).unsqueeze(-1)
        read = attention.float()
        if rule == 'sep_add':
            return (read + alpha * recalled).to(attention.dtype)
        public = read.detach() if rule == 'soft_forward' else read
        correction = recalled - mass[:, None, :, None] * public
        return (read + alpha * correction).to(attention.dtype)


def recall_attention(attn, normalized, positions, gate, rule, match, *, training):
    batch, length, _ = normalized.shape
    c = attn.c
    q = attn.qnorm(attn.q(normalized).view(batch, length, c.num_attention_heads, c.head_dim)).transpose(1, 2)
    k = attn.knorm(attn.k(normalized).view(batch, length, c.num_key_value_heads, c.head_dim)).transpose(1, 2)
    v = attn.v(normalized).view(batch, length, c.num_key_value_heads, c.head_dim).transpose(1, 2)
    q, k = rotary(q, positions, c.rope_theta), rotary(k, positions, c.rope_theta)
    repeat = c.num_attention_heads // c.num_key_value_heads
    expanded_v = v.repeat_interleave(repeat, dim=1)
    read = F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, dim=1), expanded_v,
                                          attn_mask=None, is_causal=True, dropout_p=0.0)
    if rule == 'rec_match_half':
        recalled, valid, cue = match
        read = recall_read(read, expanded_v, normalized, gate, 'rec_match', recalled, valid,
                           cue=cue, alpha_scale=1. if training else .5)
    else:
        read = mix_soft_read(read, v, normalized, gate, rule, match, repeat, training=training)
    return attn.o(read.transpose(1, 2).contiguous().view(batch, length, -1))


class RecallMoE(DenseAlignedMoE):
    """Keep the original state layout until a recall rule is enabled."""

    def __init__(self, config):
        super().__init__(config)
        self.rule = None
        self.gates = None

    def enable_recall(self, rule):
        assert self.rule is None, 'The recall rule can only be enabled once'
        assert rule in RULES, rule
        c = self.config
        gates = nn.ModuleList()
        if rule != 'standard':
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                for _ in self.blocks:
                    gate = nn.Linear(c.hidden_size + 1, c.num_attention_heads, device='cpu', dtype=torch.float32)
                    gate.weight.zero_()
                    gate.bias.zero_()
                    gates.append(gate.to(device=self.embed.weight.device))
        self.gates = gates.train(self.training)
        self.rule = rule

    def forward_features(self, input_ids, attention_mask=None, segment_ids=None, load_mask=None):
        rule = self.rule
        if rule in (None, 'standard'):
            return super().forward_features(input_ids, attention_mask, segment_ids, load_mask)
        if attention_mask is not None or segment_ids is not None:
            raise ValueError('Recall requires unsegmented full input blocks. Use load_mask for accounting.')
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError('input_ids must be int64 [batch, sequence]')
        batch, length = input_ids.shape
        if length > min(self.config.max_position_embeddings, MAX_CONTEXT):
            raise ValueError('Sequence exceeds recall context')
        if load_mask is None:
            load_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if load_mask.shape != input_ids.shape:
            raise ValueError('load mask has wrong shape')

        positions = torch.arange(length, device=input_ids.device)[None].expand(batch, length)
        x = self.embed(input_ids)
        if rule == 'rec_match_half':
            recalled, valid = recall_positions(input_ids, 0, 'rec_match')
            cue = recall_left_cue(input_ids, 0, recalled, valid, 'rec_match')
            match = recalled, valid, cue
        else:
            match = soft_match(x, 0, 'soft_detach')

        training = self.training
        for index, (block, gate) in enumerate(zip(self.blocks, self.gates, strict=True)):
            def apply(hidden, *, layer=block, adapter=gate):
                read = recall_attention(layer.attn, layer.norm1(hidden), positions, adapter, rule, match,
                                        training=training)
                residual = hidden + read
                return residual + layer.moe(layer.norm2(residual), load_mask)

            if self.config.gradient_checkpointing and training and index < len(self.blocks) - 1:
                x = checkpoint(apply, x, use_reentrant=False,
                               context_fn=lambda layer=block: (nullcontext(), layer.moe.recompute_context()))
            else:
                x = apply(x)
        return x, self.norm(x)


def parameter_budget(model):
    """Count physical parameters once and nominally active parameters at one token."""
    c = model.config
    counts = model.parameter_counts()
    adapter = 0 if model.rule is None else sum(p.numel() for p in model.gates.parameters())
    inactive = counts['experts'] * (c.num_experts - c.num_experts_per_tok) // c.num_experts
    return dict(total=counts['total'], base=counts['total'] - adapter, adapter=adapter,
                nominal_active=counts['total'] - inactive)


def matrix_mac_budget(model, sequence_length):
    """Forward matrix MACs per sequence and mean per position, with full vocabulary projection.

    Native SDPA counts visible pairs. The match and recall BMMs execute full rectangles.
    Embedding lookup, normalization, masking, the split cue product, and other pointwise work are outside this count.
    """
    c, rule = model.config, model.rule
    length = sequence_length
    assert 0 < length <= min(c.max_position_embeddings, MAX_CONTEXT)
    layers, width = c.num_hidden_layers, c.hidden_size
    q_width = c.num_attention_heads * c.head_dim
    kv_width = c.num_key_value_heads * c.head_dim
    linear = layers * (2 * (q_width + kv_width) * width + c.num_experts * width
                       + 3 * c.num_experts_per_tok * c.intermediate_size * width) + c.vocab_size * width
    active = rule not in (None, 'standard')
    soft = active and rule != 'rec_match_half'
    gate_per_position = layers * c.num_attention_heads * (width + (rule == 'sep_add')) if active else 0
    if active and rule != 'sep_add':
        # The legacy gate computes the cue column as a separate multiply-add.
        cue_per_position = layers * c.num_attention_heads
    else:
        cue_per_position = 0
    per_sequence = dict(native_linear=length * linear,
                        native_causal_attention=layers * q_width * length * (length + 1),
                        extra_gate_projection=length * gate_per_position,
                        extra_prefix_match=length * length * width if soft else 0,
                        extra_recall_values=layers * length * length * kv_width if soft else 0)
    per_sequence['total'] = sum(per_sequence.values())
    return dict(per_sequence=per_sequence, per_position={key: value / length for key, value in per_sequence.items()},
                extra_split_cue_multiply_adds_per_position=cue_per_position)
