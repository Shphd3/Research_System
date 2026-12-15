#!/usr/bin/env python3
"""Two-PPU runtime smoke test for the four new rank-one mechanisms."""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rankone import ExtractionScheduler, GeometryAdamW, RankOneLinear, spectral_check
from train import setup


class Holder(nn.Module):
    def __init__(self, weight, mode, orthogonal):
        super().__init__()
        self.layer = RankOneLinear(weight, expert_scale_mode=mode)
        self.layer.expert_mutual_orthogonality = orthogonal

    def forward(self, x):
        return self.layer(x)


def maximum_across_ranks(value, device):
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rank, world, local, device = setup("cuda")
    if world != 2:
        raise RuntimeError(f"expected two ranks, got {world}")
    torch.manual_seed(101)
    torch.cuda.manual_seed(101)
    reports = []

    # Setting A: dynamic scale parameter creation, DDP rewrap, update, and resume.
    model = Holder(torch.randn(16, 12, device=device), "learnable", False)
    before = model.layer.effective_weight().clone()
    extracted = spectral_check(model, 0, extraction_mode="batch")
    continuity = float((model.layer.effective_weight() - before).norm() / before.norm())
    optimizer = GeometryAdamW(model, 1e-3, step_mode="grouped")
    optimizer.on_extraction(extracted.replacements)
    wrapped = DDP(model, device_ids=[local], broadcast_buffers=True, find_unused_parameters=True)
    x = torch.randn(4, 12, device=device)
    optimizer.zero_grad()
    wrapped(x).square().mean().backward()
    optimizer.step()
    saved_model = copy.deepcopy(model.state_dict())
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    clone = Holder(torch.empty(16, 12, device=device), "learnable", False)
    clone.layer.u = nn.Parameter(torch.empty(16, model.layer.rank, device=device))
    clone.layer.v = nn.Parameter(torch.empty(12, model.layer.rank, device=device))
    clone.layer.expert_scales = nn.Parameter(torch.empty(model.layer.rank, device=device))
    clone.load_state_dict(saved_model)
    resumed = GeometryAdamW(clone, 1e-3, step_mode="grouped")
    resumed.load_state_dict(saved_optimizer)
    reports.append(dict(
        setting="nonorth_free_scale",
        extracted=len(extracted.events),
        continuity_error=maximum_across_ranks(continuity, device),
        scale_parameter_shape=list(model.layer.expert_scales.shape),
        optimizer_scale_state_shape=list(resumed.state["layer.expert_scales"]["exp_avg"].shape),
        checkpoint_resume_loaded=True,
    ))
    del wrapped, model, optimizer, clone, resumed
    torch.cuda.empty_cache()

    # Setting B: no extraction before the required stability windows.
    model = Holder(torch.diag(torch.tensor([4.0, 2.0, 1.0], device=device)),
                   "fixed_at_extraction", True)
    scheduler = ExtractionScheduler({
        "strategy": "direction_stability",
        "direction_stability": dict(interval_steps=1, score_threshold=0.995,
                                    required_consecutive_windows=2,
                                    min_spectral_gap_ratio=1.02),
    }, model)
    results = [scheduler.run(model, step, 1e-6) for step in [1, 2, 3]]
    reports.append(dict(
        setting="direction_stability",
        changed_by_step=[result.changed for result in results],
        final_reason=results[-1].events[0]["reason"],
        continuity_error=maximum_across_ranks(
            results[-1].events[0]["effective_weight_relative_fro_change"], device),
    ))
    del model, scheduler, results
    torch.cuda.empty_cache()

    # Setting C: multiplier four is consumed by the exact extraction decision.
    model = Holder(torch.diag(torch.tensor([3.9, 2.0, 1.0], device=device)),
                   "fixed_at_extraction", True)
    model.layer.tau.fill_(1.0)
    below = spectral_check(model, 1, extraction_mode="batch", threshold_multiplier=4.0)
    with torch.no_grad():
        model.layer.residual.copy_(torch.diag(torch.tensor([4.1, 2.0, 1.0], device=device)))
    above = spectral_check(model, 2, extraction_mode="batch", threshold_multiplier=4.0)
    reports.append(dict(
        setting="threshold4",
        extracted_below_four=below.changed,
        extracted_above_four=above.changed,
        sigma_over_extraction_threshold=above.events[0]["sigma_over_extraction_threshold"],
        continuity_error=maximum_across_ranks(
            above.events[0]["effective_weight_relative_fro_change"], device),
    ))

    if rank == 0:
        if reports[0]["continuity_error"] > 1e-5:
            raise RuntimeError(reports[0])
        if reports[1]["changed_by_step"] != [False, False, True] or reports[1]["continuity_error"] > 1e-5:
            raise RuntimeError(reports[1])
        if reports[2]["extracted_below_four"] or not reports[2]["extracted_above_four"] \
                or reports[2]["continuity_error"] > 1e-5:
            raise RuntimeError(reports[2])
        output = dict(status="pass", world_size=world, device="PPU-ZW810", reports=reports)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(output, indent=2), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
