"""Small deterministic checks for the formal model's forward and optimizer."""
import argparse
import copy
import json
from pathlib import Path

import torch

from a0_formal import import_native
from detail_model import RankOneDetailA0
from model import _rope
from rankone import GeometryAdamW, rankone_modules

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()
cfg = json.loads(Path(args.config).read_text())
native, *_ = import_native(cfg)
settings = copy.deepcopy(cfg["a0_reference"]["native_contract"]["model"])
settings.update(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                vocab_size=127, max_position_embeddings=16, ce_chunk_tokens=16)
cfg["model"].update(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=8, vocab_size=127, max_seq_len=16)
torch.manual_seed(17)
torch.set_num_threads(1)
original = native(settings)
native_attn = copy.deepcopy(original.blocks[2].attn)
model = RankOneDetailA0(original, cfg)
attention = model.layers[2].self_attn
assert len(model.target_names) == 24
assert set(model.detail_layers) == {2, 3, 4, 5}
x = torch.randn(2, 13, 32)
rotation = _rope(13, 8, settings["rope_theta"], x.device, x.dtype)
positions = torch.arange(13).expand(2, 13)
expected = native_attn(x, positions, None)
native_only, *_ = attention(x, *rotation, duplicate_shared=True)
torch.testing.assert_close(native_only, expected, rtol=1e-5, atol=1e-6)
before = attention(x, *rotation)[0]
perturbed = x.clone()
perturbed[:, 8:] = torch.randn_like(perturbed[:, 8:])
after = attention(perturbed, *rotation)[0]
torch.testing.assert_close(before[:, :8], after[:, :8], rtol=1e-5, atol=1e-6)

for _, layer in rankone_modules(model):
    weight = layer.effective_weight().detach().clone()
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    layer.append(u[:, 0], vh[0], s[0])
    torch.testing.assert_close(layer.effective_weight(), weight, rtol=2e-5, atol=1e-7)

saved = attention.attention
def maps():
    collected = []
    def capture(q, key, v):
        scores = q @ key.repeat_interleave(2, 1).transpose(-1, -2) / 8**0.5
        alpha = scores.masked_fill(torch.ones(13, 13, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
        collected.append(alpha.detach())
        return saved(q, key, v)
    attention.attention = capture
    try:
        attention(x, *rotation)
    finally:
        attention.attention = saved
    return collected
before = maps()
attention.k_proj.expert_scales.mul_(1.5)
after = maps()
assert not torch.allclose(before[0], after[0])
torch.testing.assert_close(before[1], after[1], atol=0, rtol=0)

tokens = torch.randint(0, 127, (2, 13))
ce, count, reconstruction, balance, _ = model(tokens, tokens.roll(-1, 1))
(ce / count).backward()
pure_ntp = {name: float(p.grad.norm()) for name, p in model.named_parameters()
            if name.endswith("q_side.encoder.weight")}
assert len(pure_ntp) == 4 and all(v > 0 for v in pure_ntp.values())
assert all(p.grad is None for name, p in model.named_parameters() if name.endswith("q_side.decoder.weight"))
model.zero_grad(set_to_none=True)
ce, count, reconstruction, balance, _ = model(tokens, tokens.roll(-1, 1))
((reconstruction + balance) / count).backward()
assert attention.q_side.decoder.weight.grad.norm() > 0
assert attention.q_proj.residual.grad is None
assert attention.k_proj.residual.grad is None

side = attention.q_side
side.zero_grad()
with torch.no_grad():
    delta, _, selected, _ = side(x, attention.q_proj(x))
    expert = int(selected.flatten()[0])
with torch.enable_grad():
    delta, _, _, _ = side(x[:1, :1], attention.q_proj(x[:1, :1]))
    delta.square().mean().backward()
assert side.experts[expert].residual.grad.norm() > 0
assert all(not torch.count_nonzero(e.residual.grad) for i, e in enumerate(side.experts) if i != expert)

layer = copy.deepcopy(attention.k_proj)
test_model = torch.nn.Sequential(layer)
before = layer.residual.detach().clone()
gradient = before / before.abs().mean()
def residual_step(multiplier):
    target = copy.deepcopy(test_model)
    target[0].residual.grad = gradient.clone()
    optimizer = GeometryAdamW(target, lr=0.001, weight_decay=0., step_mode="grouped")
    optimizer.defaults["post_extraction_residual_lr_multiplier"] = multiplier
    optimizer.step()
    return target[0].residual.detach() - before
torch.testing.assert_close(residual_step(2), 2 * residual_step(1), atol=3e-7, rtol=1e-4)
print(json.dumps(dict(status="PASS", pure_ntp_encoder_grad_norms=pure_ntp, architecture_checks=[
    "A0_shared_equivalence", "causal_prefix", "Q_and_K_and_leaf_weight_continuity",
    "detail_invariant_to_K_common", "pure_NTP_encoder_backward", "aux_detach",
    "inactive_expert_zero_gradient", "post_extraction_residual_2x_update"])))
