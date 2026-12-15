"""Preflight the approved sparse and geometric derivatives."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from attention import BranchA0, HEADS, LAYERS, HeadSAE, QueryExperts, SlottedRankOne
from moe_baseline.train import seed_all
from rankone import ExtractionScheduler, GeometryAdamW
from state import ActiveSlots, extend_geometry_state
from train_branch import load_config, sample_pair, setup_local


def isolated_expert(device):
    bank = QueryExperts().to(device)
    sample = torch.randn(1, 2, 1024, device=device)
    choices = torch.zeros(HEADS, 2, dtype=torch.long, device=device)
    choices[6, 0] = 3
    choices[7, 0] = 5
    output = bank(sample, choices, sample.dtype)
    expected = F.linear(F.linear(sample[0, 0], bank.inputs[3]), bank.outputs[3, 6])
    torch.testing.assert_close(output[0, 0, 6], expected)
    output[0, 0, 6].square().sum().backward()
    input_used = bank.inputs.grad.square().sum(dim=(1, 2)).nonzero().flatten().tolist()
    output_used = bank.outputs.grad.square().sum(dim=(2, 3)).nonzero().tolist()
    assert input_used == [3] and output_used == [[3, 6]]
    return dict(selection="Q6 -> E3; Q7 -> E5", input_gradient_experts=input_used,
                output_gradient_expert_and_head=output_used)


def sparse_derivative(device):
    sae = HeadSAE().to(device)
    residual = torch.randn(HEADS, 11, 128, device=device)
    sparse, indices = sae._sparse(residual)
    dense, dense_indices = torch.bmm(residual, sae.encoder.transpose(1, 2)).relu().topk(2, dim=-1)
    assert torch.equal(indices, dense_indices) and torch.equal(sparse, dense)
    sparse_grad = torch.autograd.grad(sparse.square().sum(), sae.encoder)[0]
    dense_grad = torch.autograd.grad(dense.square().sum(), sae.encoder)[0]
    torch.testing.assert_close(sparse_grad, dense_grad, rtol=2e-5, atol=2e-6)
    return True


def rank_one_test(device):
    model = torch.nn.Sequential(SlottedRankOne(torch.randn(1792, 1024, device=device)*.02, 16))
    module = model[0]
    before = module.residual.detach().clone()
    ids = [id(module.left), id(module.right)]
    scheduler = ExtractionScheduler(dict(strategy="direction_stability", direction_stability=dict(
        interval_steps=1, required_consecutive_windows=1, score_threshold=.99,
        min_spectral_gap_ratio=0)), model)
    geometry = GeometryAdamW(ActiveSlots(model), lr=3e-4, step_mode="grouped")
    geometry.defaults["post_extraction_residual_lr_multiplier"] = 2.
    assert geometry.residual_lr_scale(module) == 1.
    assert not scheduler.run(model, 0, 1e-6).events
    event = scheduler.run(model, 1, 1e-6)
    assert len(event.events) == 1 and module.rank == 1
    extend_geometry_state(geometry, model, event)
    assert [id(module.left), id(module.right)] == ids
    assert geometry.residual_lr_scale(module) == 2.
    torch.testing.assert_close(module.effective_weight(), before, atol=1e-8, rtol=1e-5)
    x = torch.randn(2, 3, 1024, device=device)
    qc, qr = module.forward_split(x)
    (qc + qr).square().mean().backward()
    geometry.step()
    restored = SlottedRankOne(before, 16)
    restored.load_state_dict(module.state_dict(), strict=True)
    assert restored.rank == 1 and torch.equal(restored.effective_weight(), module.effective_weight())
    assert torch.isfinite(restored.effective_weight()).all()
    return dict(relative_extraction_error=event.events[0]["effective_weight_relative_fro_change"],
                rank=restored.rank, stable_parameter_objects=True, residual_lr_multiplier=2.)


def verify(args):
    branch, native, _ = load_config(args.config, False)
    _, _, device = setup_local()
    seed_all(native["seed"])
    selected = isolated_expert(device)
    exact_sparse_derivative = sparse_derivative(device)
    rank = rank_one_test(device)
    ck_path = Path(branch["a0_1b_staged"]) / "state.pt"
    ck = torch.load(ck_path, map_location="cpu", mmap=True, weights_only=False)
    model = BranchA0(native["model"])
    model.load_state_dict(ck["model"], strict=True)
    del ck
    model.compact(branch["sae_chunk_tokens"])
    model = model.cuda().train()
    gamma = branch["gamma_end"] / branch["detail_warmup_updates"]
    model.set_gamma(gamma)
    x, y = sample_pair(branch["frozen_eval_root"], device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(input_ids=x, target_ids=y, auxiliary=True)
        loss = result.lm_loss_sum / result.lm_tokens
    loss.backward()
    values = {}
    for layer in LAYERS:
        a = model.blocks[layer].attn
        assert a.sae.decoder.grad is None or not bool(a.sae.decoder.grad.abs().max())
        head_grad = a.sae.encoder.grad.float().flatten(1).norm(dim=1)
        assert torch.isfinite(head_grad).all() and (head_grad > 0).all()
        expert_a = float(a.experts.inputs.grad.float().norm())
        expert_b = float(a.experts.outputs.grad.float().norm())
        assert expert_a > 0 and expert_b > 0
        values[str(layer)] = dict(encoder_per_head=head_grad.tolist(),
                                  expert_input=expert_a, expert_output=expert_b,
                                  decoder_pure_language_gradient=0)
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        first = model.forward_features(x[:, :32])[1]
        longer = model.forward_features(x[:, :64])[1][:, :32]
        torch.testing.assert_close(first, longer, atol=.03, rtol=.02)
    data = dict(status="PASS", parameters=model.parameters_contract(), router_unit=selected,
                forced_rank_one=rank, pure_next_token_gradient=values,
                bf16_causal_prefix=True, dense_equivalent_top2_gradient=exact_sparse_derivative, gamma=gamma, language_nll=float(loss.detach()),
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--config", default="config.json")
    a.add_argument("--output", required=True)
    verify(a.parse_args())
