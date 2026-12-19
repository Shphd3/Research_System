"""Frozen L9 joint-slot interventions on the reconstructed K1 A0 model.

NPZ axes after the input row are query for condition metrics, loop then
query for base loop metrics, and slot for adjacent-pair statistics.
Route metrics append the expert rank axis. Slot mass uses query then slot.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F


SLOT_GROUPS = {"early": (0, 1), "late": (4, 5)}
TREATMENTS = ("K", "Kpost", "V", "KV", "Vlock", "Vnear", "Vfar")


def query_positions(length, device=None):
    return torch.arange(3, length - 1, 4, device=device)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def block_pairs(doc_ids):
    paired = doc_ids.unflatten(1, (-1, 2))
    return paired[..., 0] == paired[..., 1]


def choose_value_pairs(values, eligible, treatment):
    pairs = values.unflatten(2, (-1, 2))
    similarity = F.cosine_similarity(pairs[..., 0, :], pairs[..., 1, :], dim=-1)
    scores = similarity.mean(dim=1).unflatten(1, (-1, 2))
    first_is_near = scores[..., 0] >= scores[..., 1]
    first_selected = first_is_near if treatment == "Vnear" else ~first_is_near
    selected = torch.stack((first_selected, ~first_selected), dim=-1)
    both_eligible = eligible.unflatten(1, (-1, 2)).all(dim=-1, keepdim=True)
    return (selected & both_eligible).flatten(1)


def expand_pairs(eligible):
    return eligible.repeat_interleave(2, dim=1)[:, None, :, None]


def pair_average(x, eligible):
    pairs = x.unflatten(2, (-1, 2))
    means = pairs.mean(dim=3, keepdim=True).expand_as(pairs).flatten(2, 3)
    return torch.where(expand_pairs(eligible), means, x)


def merge_slots(net, keys, values, slots, treatment, eligible):
    merged_keys, merged_values = list(keys), list(values)
    length = keys[0].shape[2]
    cos, sin = net.cos[:, :, :length], net.sin[:, :, :length]
    for slot in slots:
        if treatment in ("K", "KV"):
            embedding = net.slot_k_emb[slot].view(1, net.h, 1, net.dh)
            content_key = rotate(keys[slot] - embedding, cos, -sin)
            aligned = rotate(pair_average(content_key, eligible), cos, sin) + embedding
            merged_keys[slot] = torch.where(expand_pairs(eligible), aligned, keys[slot])
        elif treatment == "Kpost":
            merged_keys[slot] = pair_average(keys[slot], eligible)
        if treatment in ("V", "KV", "Vlock", "Vnear", "Vfar"):
            selected = eligible
            if treatment in ("Vnear", "Vfar"):
                selected = choose_value_pairs(values[slot], eligible, treatment)
            merged_values[slot] = pair_average(values[slot], selected)
    return merged_keys, merged_values


def adjacent_stats(bank_keys, values, cos, sin, doc_ids):
    # The observer's bank keys are already free of slot embeddings.
    same_doc = doc_ids[:, 1:] == doc_ids[:, :-1]
    pair_count = same_doc.sum(dim=1)
    pair_mask = same_doc[:, None, :]
    results = {name: [] for name in ("adjacent_k_cos", "adjacent_v_cos",
                                     "adjacent_v_sse", "adjacent_v_energy")}
    for bank_key, value in zip(bank_keys, values, strict=True):
        content_key = rotate(bank_key, cos, -sin)
        for name, tensor in (("adjacent_k_cos", content_key), ("adjacent_v_cos", value)):
            similarity = F.cosine_similarity(tensor[:, :, :-1], tensor[:, :, 1:], dim=-1)
            results[name].append((similarity.mean(dim=1) * same_doc).sum(dim=1) / pair_count)
        left, right = value[:, :, :-1], value[:, :, 1:]
        squared_error = (left - right).square().sum(dim=-1)
        energy = (left.square() + right.square()).sum(dim=-1)
        results["adjacent_v_sse"].append((squared_error * pair_mask).sum(dim=(1, 2)))
        results["adjacent_v_energy"].append((energy * pair_mask).sum(dim=(1, 2)))
    return {"adjacent_pair_count": pair_count,
            **{name: torch.stack(metrics, dim=1) for name, metrics in results.items()}}


def predictions(logits, ids):
    nll = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    return nll, logits.argmax(dim=-1)


def check_close(actual, expected, label):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=label)


def check_exact(actual, expected, label):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=label)


def run_condition(module, net, ids, doc_ids, queries, treatment, slots=(), locked_route=None):
    batch, length = ids.shape
    original_joint = module.sdpa_joint_slots
    call_count = 0
    is_base = treatment == "base"
    eligible = block_pairs(doc_ids)
    observed = {}
    loop_routes = []
    loop_cosines = []

    def joint(q, keys, values, bias, mask):
        nonlocal call_count
        call_count += 1
        y, mass = original_joint(q, keys, values, bias, mask)
        if call_count == 4:
            if slots:
                keys, values = merge_slots(net, keys, values, slots, treatment, eligible)
            replacement, _ = original_joint(q, keys, values, bias, mask)
            y = y.index_copy(2, queries, replacement.index_select(2, queries))
        return y, mass

    def observe(event, loop, **details):
        if event == "route" and (is_base or loop == 9):
            idx = details["idx"].view(batch, length, 4)
            weights = details["weights"].view(batch, length, 4)
            if is_base:
                loop_routes.append((idx[:, queries], weights[:, queries]))
            if loop == 9:
                observed["route"] = (idx, weights)
        if event == "state":
            if is_base:
                before = details["before_attn"][:, queries]
                after = details["after_ffn"][:, queries]
                loop_cosines.append(F.cosine_similarity(before, after, dim=-1))
            if loop == 9:
                observed["residual"] = details["after_attn"]
        if is_base and event == "kv" and loop == 9:
            observed["slot_mass"] = details["slot_mass"].mean(dim=1)[:, queries]
            observed.update(adjacent_stats(details["bank_keys"], details["values"],
                                           net.cos[:, :, :length], net.sin[:, :, :length], doc_ids))

    def lock_route(loop, h, probs, idx, weights):
        if loop == 9:
            base_idx, base_weights = locked_route
            return base_idx.reshape_as(idx), base_weights.reshape_as(weights)
        return idx, weights

    previous_observer = net.observer
    previous_transform = net.route_topk_transform
    try:
        net.observer = observe
        if locked_route is not None:
            net.route_topk_transform = lock_route
        if not is_base:
            module.sdpa_joint_slots = joint
        h, _, info = net.forward_body(ids)
        if not is_base and call_count != 4:
            raise RuntimeError(f"{treatment} saw {call_count} joint calls in forward_body, expected 4")
    finally:
        module.sdpa_joint_slots = original_joint
        net.observer = previous_observer
        net.route_topk_transform = previous_transform

    z = net._read_only_pass(h + net.ahead_emb.weight[0].view(1, 1, net.d), info)
    observed["nll"], observed["top1"] = predictions(net.head(net.nf(z)), ids)
    if is_base:
        idx, weights = zip(*loop_routes)
        observed["loop_route_ids"] = torch.stack(idx, dim=1)
        observed["loop_route_weights"] = torch.stack(weights, dim=1)
        observed["loop_residual_cos"] = torch.stack(loop_cosines, dim=1)
    return observed


def save_condition(results, name, current, base, queries):
    idx, weights = current["route"]
    base_residual = base["residual"][:, queries]
    difference = current["residual"][:, queries] - base_residual
    metrics = {
        "nll": current["nll"][:, queries],
        "top1": current["top1"][:, queries],
        "route_ids": idx[:, queries],
        "route_weights": weights[:, queries],
        "residual_relative_l2": difference.norm(dim=-1) / base_residual.norm(dim=-1),
    }
    results.update({f"{name}_{key}": value for key, value in metrics.items()})


def run_batch(module, net, ids, doc_ids):
    queries = query_positions(ids.shape[1], ids.device)
    base = run_condition(module, net, ids, doc_ids, queries, "base")
    native_nll, native_top1 = predictions(net(ids)[0], ids)
    check_close(base["nll"], native_nll, "Base NLL versus model(ids)[0]")
    check_exact(base["top1"], native_top1, "Base top1 versus model(ids)[0]")
    results = {f"base_{key}": base[key] for key in (
        "loop_residual_cos", "loop_route_ids", "loop_route_weights", "slot_mass",
        "adjacent_pair_count", "adjacent_k_cos", "adjacent_v_cos", "adjacent_v_sse",
        "adjacent_v_energy",
    )}
    save_condition(results, "base", base, base, queries)

    replay = run_condition(module, net, ids, doc_ids, queries, "replay")
    check_close(replay["nll"], base["nll"], "Replay NLL")
    check_exact(replay["top1"], base["top1"], "Replay top1")
    check_close(replay["residual"], base["residual"], "Replay L9 residual")
    check_exact(replay["route"][0], base["route"][0], "Replay L9 route IDs")
    check_close(replay["route"][1], base["route"][1], "Replay L9 route weights")
    save_condition(results, "replay", replay, base, queries)

    untouched = torch.ones(ids.shape[1], dtype=torch.bool, device=ids.device)
    untouched[queries] = False
    for group, slots in SLOT_GROUPS.items():
        for treatment in TREATMENTS:
            name = f"{group}_{treatment}"
            locked_route = base["route"] if treatment == "Vlock" else None
            current = run_condition(module, net, ids, doc_ids, queries, treatment, slots, locked_route)
            check_close(current["residual"][:, untouched], base["residual"][:, untouched],
                        f"{name} L9 residual at untouched queries")
            if locked_route is not None:
                check_exact(current["route"][0], locked_route[0], f"{name} locked route IDs")
                check_exact(current["route"][1], locked_route[1], f"{name} locked route weights")
            save_condition(results, name, current, base, queries)

    arrays = {key: value.cpu().numpy() for key, value in results.items()}
    for key, array in arrays.items():
        if not np.isfinite(array).all():
            raise FloatingPointError(f"Non-finite {key}")
    return arrays


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--rows", required=True, type=int)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "1211_history_readout_routing"))
    import model
    from diagnose_panels import unique_document_rows

    val = np.load(args.data / "val.npy").astype(np.int64)
    val_doc_ids = np.load(args.data / "val_doc_ids.npy").astype(np.int64)
    rows = np.asarray(unique_document_rows(val, val_doc_ids, args.start + args.rows)[args.start:],
                      dtype=np.int64)
    if len(rows) != args.rows:
        raise ValueError(f"Requested {args.rows} unique document rows and selected {len(rows)}")

    model.configure_attention(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    net = model.build_model(p["cfg"], p["arm"], backend="reference")
    net.load_state_dict(p["model"], strict=True)
    del p
    net = net.to(device="cuda", dtype=torch.float32).eval()

    batches = []
    for offset in range(0, len(rows), args.batch):
        selected = rows[offset:offset + args.batch]
        ids = torch.as_tensor(val[selected], device="cuda")
        doc_ids = torch.as_tensor(val_doc_ids[selected], device="cuda")
        batches.append(run_batch(model, net, ids, doc_ids))

    output = {key: np.concatenate([batch[key] for batch in batches], axis=0)
              for key in batches[0]}
    with args.out.open("xb") as file:
        np.savez(file, row_ids=rows, input_ids=val[rows], **output)


if __name__ == "__main__":
    main()
