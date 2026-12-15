"""Audit exact parameter equality and the new block's numerical contract locally."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from back4_attention import (BackFourAttention, COMMON_SLOTS, FEATURES, LEAVES,
    TARGET_LAYERS, DETAIL_MIX, RECONSTRUCTION_WEIGHT, install, objective)


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main(args):
    from moe_baseline.model import Attention, DenseAlignedMoE, MoeConfig, rotary

    torch.manual_seed(17)
    opts = json.loads(args.a0_config.read_text())["a0_reference"]["native_contract"]["model"]
    with torch.device("meta"):
        model = DenseAlignedMoE(opts)
        total = count(model)
        leading = [tuple(model.blocks[j].parameters()) for j in range(4)]
        mlps = [block.moe for block in model.blocks]
        old_attention = count(model.blocks[4].attn)
        install(model, rotary)
        assert count(model) == total == 507_988_992
        assert all(tuple(map(id, before)) == tuple(map(id, model.blocks[j].parameters())) for j,before in enumerate(leading))
        assert all(a is b.moe for a,b in zip(mlps,model.blocks))
        assert all(count(model.blocks[j].attn) == old_attention for j in TARGET_LAYERS)
        block = model.blocks[4].attn
        enc = count(block.router.reduce) + count(block.router.expand)
        expert = count(block.router.leaves[0])
        q_slots = block.q.left.numel() + block.q.right.numel()
        k_slots = block.k.left.numel() + block.k.right.numel()
        front_n = sum(count(model.blocks[j]) for j in range(4))
        late_n = sum(count(model.blocks[j]) for j in TARGET_LAYERS)

    attn = BackFourAttention(Attention(MoeConfig.from_dict(opts)), rotary)
    base_block = count(attn)
    # Activating a slot removes the same rank-one term from the dense residual.
    for proj in (attn.q, attn.k):
        former = proj.residual.detach().clone()
        params = tuple(map(id, proj.parameters()))
        for _ in range(COMMON_SLOTS):
            v = torch.randn(proj.residual.shape[1])
            proj.extract(proj.residual.detach() @ v, v)
        effective = proj.residual + (proj.left * proj.scales[None, :]) @ proj.right.T
        torch.testing.assert_close(effective, former, atol=3e-7, rtol=1e-5)
        assert params == tuple(map(id, proj.parameters())) and proj.rank == COMMON_SLOTS
    assert count(attn) == base_block == old_attention

    t = torch.randn(2, 9, 1024)
    pos = torch.arange(t.size(1)).expand_as(t[..., 0])
    output, routes, rec = attn.project(t, pos, None, torch.ones_like(pos, dtype=torch.bool))
    prefix = attn(t[:, :5], pos[:, :5], None)
    torch.testing.assert_close(output[:, :5], prefix, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(output).all() and torch.isfinite(rec) and routes.unique().numel() >= 1
    labels = torch.randint(41, pos.shape)
    head = torch.randn(41, 1024)
    logits = F.linear(output, head)
    nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    (enc_grad,) = torch.autograd.grad(nll, (attn.router.reduce.weight,), retain_graph=True)
    assert torch.isfinite(enc_grad).all() and enc_grad.norm() > 0
    grads = torch.autograd.grad(nll, tuple(leaf[1].weight for leaf in attn.router.leaves), retain_graph=True)
    for index, grad in enumerate(grads):
        selected = (routes == index).any()
        assert torch.isfinite(grad).all()
        assert bool(grad.norm() > 0) == bool(selected)
    torch.testing.assert_close(objective(nll, [rec]*4), nll + .01*rec)
    # A single routed position exercises all three unselected leaves.
    token_x = t[:, :1].detach()
    qr = attn.q(token_x)[1]
    delta, _, routed, _ = attn.router(token_x[:1], qr[:1])
    first_grad = torch.autograd.grad(delta.square().sum(), tuple(leaf[1].weight for leaf in attn.router.leaves))
    active = int(routed[0, 0])
    assert sum(bool(g.norm() > 0) for g in first_grad) == 1 and first_grad[active].norm() > 0
    # Same output projection and native-axis causal mask, with optional explicit mask.
    mask = torch.ones(pos.size(1),pos.size(1),dtype=torch.bool).tril()[None,None]
    torch.testing.assert_close(attn(t, pos, mask), output)
    base_pred = total-8*(opts["num_experts"]-opts["num_experts_per_tok"])*3*opts["hidden_size"]*opts["intermediate_size"]
    candidate_max = base_pred-len(TARGET_LAYERS)*(LEAVES-1)*expert
    candidate_initial = candidate_max-len(TARGET_LAYERS)*(q_slots+k_slots)
    data = dict(status="PASS_LOCAL_ARCHITECTURE_AUDIT",layers=list(TARGET_LAYERS),
        a0_total=total,candidate_total=total,a0_prediction_active=base_pred,
        prediction_active_initial=candidate_initial,prediction_active_all_slots=candidate_max,
        tied_embedding_and_output=opts["tie_word_embeddings"],same_front_block_parameter_objects=True,
        same_mlp_parameter_objects=True,front_four_parameters=front_n,back_four_parameters=late_n,
        per_layer=dict(a0_attention=old_attention,late_attention_with_router=base_block,
            head_group_budget=(2+1+1+2)*opts["head_dim"]*opts["hidden_size"],
            sae_encoder_and_tied_decoder=enc,q_leaf_each=expert,q_leaves_total=LEAVES*expert,
            q_common_slots=q_slots,k_common_slots=k_slots),
        features=FEATURES,common_slots_per_projection=COMMON_SLOTS,detail_mix=DETAIL_MIX,
        reconstruction_weight=RECONSTRUCTION_WEIGHT,load_balance_loss_weight=0,
        local_checks=dict(causal_prefix=True,explicit_causal_mask=True,fixed_count_at_extraction=True,
            preserved_effective_weight=True,gradient_through_selected_gate=float(enc_grad.norm()),
            top1_unchosen_gradient_zero=True,finite_loss=float(nll)))
    assert enc + LEAVES*expert + q_slots + k_slots == 786432
    args.out.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a0-config",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
