"""Test E16-selected updates on HD4-T's last shared-root projection slice."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from conditional_capacity_e16 import DATA, EXP, SEQ, SEQS_PER_SHARD, TREE, data, digest
from hd4_model import HD4LM
from tree import node_deltas, route_deltas


VERSION = EXP / "1113_hd4/variants/e16_v2"
FORMAL = VERSION / "runs/HD4_T/formal"
CHECKPOINT = FORMAL / "checkpoints/step_002000.pt"
CHECKPOINT_ASSET = "checkpoint_hd4_t_e16_v2_step2000_20261113"
GROUPS = ("B", "A_same_parent", "A_cross_parent", "A_matched_random")
CAP = 16
SLICE_WIDTH = 128
CHUNK = 32


def panel(split, feature_ids, excluded_sequences=(), target_count=CAP, confirm=False):
    first = 16 if split == "DEV" else 0
    chosen = {name: [] for name in feature_ids}
    for shard in range(first, 32):
        ids, values = data(split, shard)
        for name, feature in feature_ids.items():
            here = ((ids == feature) & (values > 0)).any(1).reshape(SEQS_PER_SHARD, SEQ)
            for index in np.flatnonzero(here.sum(1) >= 2):
                sequence = shard * SEQS_PER_SHARD + int(index)
                if sequence not in excluded_sequences:
                    chosen[name].append((sequence, np.flatnonzero(here[index])))
    rng = np.random.default_rng(112924 if confirm else (112921 if split == "DEV" else 112922))
    selected = {}
    for name, choices in chosen.items():
        assert len(choices) >= CAP, (name, split, len(choices))
        subset = rng.choice(len(choices), size=min(target_count, len(choices)), replace=False)
        selected[name] = [(choices[i][0], np.sort(rng.choice(choices[i][1], size=min(32, len(choices[i][1])), replace=False)))
                          for i in subset]
    return selected


@torch.no_grad()
def collect(model, split, selected, ht, path_replay):
    wanted = {}
    for name, source in selected.items():
        for index, positions in source:
            wanted.setdefault(index, {})[name] = positions
    source = np.load(DATA / f"{split}_tokens.npy", mmap_mode="r")
    root_input, residual = [], []
    moeroot = model.blocks[7].moe.root
    root_hook = moeroot.register_forward_pre_hook(lambda _, args: root_input.append(args[0]))
    norm_hook = model.norm.register_forward_pre_hook(lambda _, args: residual.append(args[0]))
    buffers = {name: [[], [], [], []] for name in selected}
    last_shard = -1
    chosen_targets = 0
    route_mismatch = 0
    try:
        for batch_index, index in enumerate(sorted(wanted), 1):
            shard, line = divmod(index, SEQS_PER_SHARD)
            if shard != last_shard:
                ids, values = data(split, shard)
                last_shard = shard
            length = 1 + max(int(p.max()) for p in wanted[index].values())
            start = line * SEQ
            cached_indices = torch.from_numpy(ids[start:start + length].astype(np.int64))
            cached_values = torch.from_numpy(values[start:start + length])
            deltas = node_deltas(cached_indices, cached_values, ht)
            x = torch.from_numpy(source[index * SEQ:index * SEQ + length].astype(np.int64))[None]
            y = torch.from_numpy(source[index * SEQ + 1:index * SEQ + length + 1].astype(np.int64))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                if path_replay is None:
                    model.forward_features(x, teacher_deltas=deltas)
                else:
                    positions = torch.arange(length)[None]
                    valid = torch.ones_like(x, dtype=torch.bool)
                    hidden = model.embed(x)
                    for block in model.native_blocks:
                        hidden = block(hidden, positions, None, valid)
                    for deep, block in enumerate(model.deep_blocks):
                        exact = torch.from_numpy(path_replay[deep, index, :length].astype(np.int64))
                        replayed = route_deltas(deltas, block.moe.load_bias)
                        route_mismatch += int((replayed != exact).any(1).sum())
                        chosen_targets += length
                        hidden, _ = block(hidden, positions, valid.flatten(), deep, exact, None, None, None,
                                          None, False, 0., None)
                    model.norm(hidden)
                picked = root_input.pop()
                activation = (F.silu(moeroot.gate(picked)) * moeroot.up(picked))[:, :SLICE_WIDTH].float()
            hidden = residual.pop().squeeze(0).float()
            for name, rows in wanted[index].items():
                a, h, target, seq = buffers[name]
                pos = torch.from_numpy(rows)
                a.append(activation[pos])
                h.append(hidden[pos])
                target.append(y[pos])
                seq.append(np.full(len(rows), index))
            if batch_index % 16 == 0 or batch_index == len(wanted):
                print(f"COLLECT {split} {batch_index}/{len(wanted)} sequences", flush=True)
    finally:
        root_hook.remove()
        norm_hook.remove()
    return {name: (torch.cat(a), torch.cat(h), torch.cat(y), np.concatenate(seq))
            for name, (a, h, y, seq) in buffers.items()}, dict(checked=chosen_targets, addresses_changed=route_mismatch)


def cross_entropy(model, hidden, target):
    # Full tied vocabulary at the native output, evaluated in FP32 to resolve small shifts.
    normalized = model.norm(hidden)
    return F.cross_entropy(F.linear(normalized, model.output_weight), target, reduction="none")


def direction(model, measurements):
    activations, hidden, target, _ = measurements
    gradient = torch.zeros((hidden.shape[-1], SLICE_WIDTH))
    for a, h, y in zip(activations.split(CHUNK), hidden.split(CHUNK), target.split(CHUNK)):
        variable = h.detach().requires_grad_()
        error = torch.autograd.grad(cross_entropy(model, variable, y).sum(), variable)[0]
        gradient += error.T @ a
    size = gradient.norm()
    assert size.isfinite() and size.item() > 0
    return -gradient / size, float(size / len(target))


@torch.no_grad()
def trial(model, measurements, directions):
    pairs = [("B", "B")]
    for group in GROUPS[1:]:
        pairs.extend(((group, "B"), ("B", group), (group, group)))
    results, vectors, bootstraps = [], {}, {}
    for dest in GROUPS:
        selected_sources = [source for source, target in pairs if target == dest]
        activation, hidden, targets, sequences = measurements[dest]
        unique, relative = np.unique(sequences, return_inverse=True)
        count = np.bincount(relative, minlength=len(unique))
        assert len(unique) >= CAP and (count > 0).all()
        draws = np.random.default_rng(112923).integers(len(unique), size=(4000, len(unique)))
        bootstraps[dest] = draws
        reference = torch.cat([cross_entropy(model, h, y) for h, y in zip(hidden.split(CHUNK), targets.split(CHUNK))])
        for source in selected_sources:
            for step in (0., .025, .05):
                step_direction = directions[source] * step
                offset = F.linear(activation, step_direction)
                updated = torch.cat([cross_entropy(model, h, y) for h, y in zip((hidden + offset).split(CHUNK), targets.split(CHUNK))])
                change = (reference - updated).double().numpy()
                if step == 0:
                    assert np.array_equal(change, np.zeros_like(change))
                totals = np.bincount(relative, weights=change, minlength=len(unique))
                vectors[source, dest, step] = totals, count
                low, high = np.quantile(totals[draws].sum(1) / count[draws].sum(1), [.025, .975])
                results.append(dict(pair=f"{source}→{dest}", parameter_l2=step, gain=float(change.mean()),
                                    low=float(low), high=float(high), targets=len(targets), sequences=len(unique),
                                    original_full_vocab_nll=float(reference.mean())))
    compare = []
    draws = bootstraps["B"]
    for step in (.025, .05):
        score, count = vectors["A_cross_parent", "B", step]
        control, _ = vectors["A_matched_random", "B", step]
        diff = score - control
        lo, hi = np.quantile(diff[draws].sum(1) / count[draws].sum(1), [.025, .975])
        compare.append(dict(parameter_l2=step, mean=float(diff.sum() / count.sum()), low=float(lo), high=float(hi)))
    return results, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirm-from", type=Path, help="Use the original frozen DEV panel and exclude all pilot EVAL sequences")
    args = parser.parse_args()
    torch.set_num_threads(8 if args.confirm_from else 12)
    torch.set_num_interop_threads(1)
    selection = json.loads((args.out / "e16_frozen_feature_choice.json").read_text())["selected"]
    features = {name: selection[name]["feature"] for name in GROUPS}
    original = json.loads(CHECKPOINT.with_suffix(".json").read_text())
    assert original["step"] == 2000 and digest(CHECKPOINT) == original["sha256"]
    state = torch.load(CHECKPOINT, mmap=args.confirm_from is None, map_location="cpu", weights_only=False)
    with torch.device("meta"):
        model = HD4LM(json.loads((VERSION / "config.json").read_text())["model"])
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.eval().requires_grad_(False)
    ht = torch.load(TREE / "e16_tree.pt", map_location="cpu", weights_only=True)
    teacher = json.loads((TREE / "e16_tree_manifest.json").read_text())
    assert digest(TREE / "e16_tree.pt") == teacher["sha256"]
    with np.load(FORMAL / "positions_002000.npz") as artifact:
        assert np.array_equal(artifact["seq_ids"], np.arange(1024))
        paths = artifact["paths"]
    if args.confirm_from:
        pilot = json.loads(args.confirm_from.read_text())
        train_subset = {name: [(seq, np.asarray(rows)) for seq, rows in values] for name, values in pilot["DEV"].items()}
        excluded = {sequence for rows in pilot["EVAL"].values() for sequence, _ in rows}
        test_subset = panel("EVAL", features, excluded_sequences=excluded, target_count=64, confirm=True)
        assert all(sequence not in excluded for group in test_subset.values() for sequence, _ in group)
        stem = "hd4_native_confirm"
    else:
        excluded = set()
        train_subset = panel("DEV", features)
        test_subset = panel("EVAL", features)
        stem = "hd4_native"
    frozen = {split: {name: [(i, rows.tolist()) for i, rows in selected] for name, selected in subset.items()}
              for split, subset in (("DEV", train_subset), ("EVAL", test_subset))}
    frozen_panel = args.out / f"{stem}_frozen_positions.json"
    if frozen_panel.is_file():
        assert json.loads(frozen_panel.read_text()) == json.loads(json.dumps(frozen))
    else:
        frozen_panel.write_text(json.dumps(frozen, indent=2) + "\n")
    print("FROZEN_PANEL", {"DEV": {name: len(rows) for name, rows in train_subset.items()},
                           "EVAL": {name: len(rows) for name, rows in test_subset.items()},
                           "excluded_pilot_evaluation_sequences": len(excluded)}, flush=True)
    train, _ = collect(model, "DEV", train_subset, ht, None)
    test, agreement = collect(model, "EVAL", test_subset, ht, paths)
    agreement["evaluation_used_historical_routes"] = True
    print("Recovered native last-block intermediates", agreement, flush=True)
    directions, native_norm = {}, {}
    for name, source in train.items():
        directions[name], native_norm[name] = direction(model, source)
    results, compare = trial(model, test, directions)
    result = dict(checkpoint_asset=CHECKPOINT_ASSET, sha256=original["sha256"], teacher=teacher["teacher"],
                  sequence_sampling=dict(dev={name: len(rows) for name, rows in train_subset.items()},
                                         eval={name: len(rows) for name, rows in test_subset.items()},
                                         eval_target=64 if args.confirm_from else CAP, max_positions_per_sequence=32,
                                         excluded_pilot_eval_sequences=len(excluded), actual_overlap=0 if args.confirm_from else None,
                                         pilot_positions_sha256=digest(args.confirm_from) if args.confirm_from else None),
                  input_panel="DEV shards 16–31 and independently frozen EVAL", route_replay=agreement,
                  target="blocks.7.moe.root.down.weight[:, :128]", upstream="native HD4-T with CPU BF16 and cached teacher codes",
                  readout="full tied vocabulary and final RMSNorm in FP32; no weight file mutations",
                  cpu_threads=8 if args.confirm_from else 12,
                  checkpoint_loading="eager CPU" if args.confirm_from else "CPU mmap",
                  bootstrap="4,000 paired resamples of selected EVAL sequences",
                  gradient_l2_per_target=native_norm, paired_cross_minus_random_on_b=compare,
                  full_step=[row for row in results if row["parameter_l2"] == .05], all_steps=results)
    (args.out / f"{stem}_finite_transfer.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
