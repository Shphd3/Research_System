"""Bounded CPU verification of the model, A0 initialization, and token budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dense_sae.data import BinaryTokenDataset
from moe_baseline.data_stream import DenseReferenceStream, global_fingerprint
from moe_baseline.model import SparseMoE
from moe_baseline.token_policy import next_token_limit
from moe_baseline.train import digest
from narrow_moe import NarrowConfig, NarrowResidualMoE, TwoPoolMoE
from heldout import verify_heldout


HERE = Path(__file__).resolve().parent
A0 = Path("/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline")


def route_and_loss(config):
    tiny = dict(config, hidden_size=16, intermediate_size=12, vocab_size=64,
                num_hidden_layers=2, first_two_pool_layer=1, num_attention_heads=4,
                num_key_value_heads=2, head_dim=4, max_position_embeddings=5,
                ce_chunk_tokens=6, checkpoint_ce=False)
    model = NarrowResidualMoE(tiny)
    model.train()
    assert type(model.blocks[0].moe) is SparseMoE
    deep = model.blocks[1].moe
    assert isinstance(deep, TwoPoolMoE)
    data = torch.randint(0, tiny["vocab_size"], (3, 5))
    targets = torch.roll(data, -1, 1)
    mask = torch.ones_like(data, dtype=torch.bool)
    mask[-1, -1] = False
    model.begin_load_step()
    output = model(data, target_ids=targets, target_mask=mask, return_logits=True)
    expected = torch.nn.functional.cross_entropy(output.logits[mask], targets[mask], reduction="sum")
    torch.testing.assert_close(output.lm_loss_sum, expected)
    assert output.lm_tokens.item() == 14
    output.lm_loss_sum.backward()
    assert deep.router.weight.grad[:4].norm().item() > 0
    assert deep.router.weight.grad[4:].norm().item() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    loads = model.end_load_step()
    assert all(row["assignments"] == 4 * 14 for row in loads.values())
    assert sum(loads["layer_1"]["expert_counts"][:4]) == 14
    assert sum(loads["layer_1"]["expert_counts"][4:]) == 42
    hidden = torch.randn(17, tiny["hidden_size"])
    probabilities, selected, gates = deep.route(hidden)
    assert (selected[:, :1] < 4).all() and (selected[:, 1:] >= 4).all()
    selected_probability = probabilities.gather(-1, selected)
    torch.testing.assert_close(gates, selected_probability / selected_probability.sum(-1, keepdims=True))
    torch.testing.assert_close(gates.sum(-1), torch.ones(len(hidden)))
    return {"masked_targets": 14, "gradient_norm_context_pool": deep.router.weight.grad[:4].norm().item(),
            "gradient_norm_detail_pool": deep.router.weight.grad[4:].norm().item()}


def counts_and_initial(config):
    torch.manual_seed(config["seed"])
    model = NarrowResidualMoE(config["model"])
    budget = model.budget()
    assert budget["total"] == config["expected_parameters"]
    path = A0 / "inputs/initial_state.pt"
    identity = json.loads((A0 / "inputs/initial_identity.json").read_text())
    assert digest(path) == identity["sha256"]
    input_state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    assert input_state["seed"] == config["seed"]
    model.load_a0_initial(input_state["model"])
    model_state = model.state_dict()
    source = input_state["model"]
    torch.testing.assert_close(model_state["embed.weight"], source["embed.weight"][:, :896], rtol=0, atol=0)
    donor_count = 0
    moments = {kind: np.zeros(3) for kind in ("inherited", "added")}

    def add(kind, value):
        sample = value.to(torch.bfloat16).float()
        moments[kind] += [sample.numel(), sample.sum(dtype=torch.float64), sample.square().sum(dtype=torch.float64)]

    for name, target in model.named_parameters():
        value = target.detach()
        if ".moe.experts." in name:
            prefix, suffix = name.split(".experts.")
            expert, suffix = suffix.split(".", 1)
            expert = int(expert)
            original = source[f"{prefix}.experts.{expert // 2}.{suffix}"]
            first = expert % 2 * 960
            if suffix == "down.weight":
                donor = original[:896, first:first + 960]
                inherited = value[:, :donor.shape[1]]
                extension = value[:, donor.shape[1]:]
            else:
                donor = original[first:first + 960, :896]
                inherited = value[:donor.shape[0]]
                extension = value[donor.shape[0]:]
        elif name.endswith("moe.router.weight"):
            donor, inherited, extension = source[name][:, :896], value[::2], value[1::2]
            assert torch.unique(value.to(torch.bfloat16), dim=0).shape[0] == 16
        else:
            donor = source[name][tuple(slice(size) for size in value.shape)]
            inherited, extension = value, value[:0]
        assert torch.equal(donor, inherited), name
        donor_count += donor.numel()
        # Norm scales are initialized to one and have a different distribution.
        if value.ndim >= 2:
            add("inherited", inherited)
            if extension.numel():
                add("added", extension)
    summary = {}
    for kind, (count, total, squared) in moments.items():
        summary[kind] = {"matrix_parameters": int(count), "mean": total / count,
                         "variance": squared / count - (total / count) ** 2}
    return dict(budget=budget, parent_sha256=identity["sha256"], inherited_parameters=donor_count,
                added_parameters=budget["total"] - donor_count, bf16_matrix_moments=summary)


def data_check(config):
    dataset = BinaryTokenDataset(config["data_dir"], config["seq_len"], max_tokens=config["unique_data_tokens"])
    stream = [DenseReferenceStream(dataset, config, rank) for rank in range(config["world_size"])]
    history = json.loads((A0 / "audit/dense10b_expected_fingerprints.json").read_text())
    checkpoint = config["target_tokens"]
    milestones = config["milestone_tokens"]
    tokens = 0
    coordinates = {}
    startup = []
    for step in range(1, config["max_steps"] + 1):
        count = next_token_limit(tokens, checkpoint, milestones, config["global_valid_tokens_per_update"])
        tokens += count
        if step <= config["embedded_startup_updates"]:
            step_batches = [lane.batches(config["micro_batch_size"], count) for lane in stream]
            ids = [lanes for _, lanes in step_batches]
            valid = np.concatenate([y.numpy() != -100 for batches, _ in step_batches for _, y in batches])
            fingerprint, start, end, independent_count = global_fingerprint(ids, valid)
            assert [fingerprint, independent_count, tokens] == history[step - 1]
            startup.append(dict(step=step, tokens=tokens, independent_count=independent_count,
                                fingerprint=fingerprint, sample_start=start, sample_end=end))
        if tokens in milestones:
            coordinates[str(tokens)] = step
        if tokens == checkpoint:
            break
    assert tokens == checkpoint and step == config["max_steps"]
    assert list(map(int, coordinates)) == milestones
    return dict(startup_fingerprints=startup, milestone_steps=coordinates, maximum_tokens=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(17)
    config = json.loads((HERE / "config.json").read_text())
    payload = dict(status="PASS", config_sha256=digest(HERE / "config.json"),
                   model=route_and_loss(config["model"]), initialization=counts_and_initial(config),
                   data=data_check(config), heldout=verify_heldout())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
