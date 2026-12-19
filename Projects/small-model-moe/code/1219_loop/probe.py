"""Frozen V6 diagnostics on the same local documents as replay.py.

s axes are document, method, query, metric. route_overlap and moe_relative_l2
use document, route condition, loop, query. Gate means use document, source.
Source-drop arms alter the L6 fusion read by tail queries at all causally
visible key positions. Grouped raw V6 and L9 interventions alter prefix keys'
values only. All changed attention calls splice in the exact native prefix output.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from model import build_model, causal_mask
from replay import P, T, local_samples, protect_groups


SOURCES = (0, 1, 2, 4, 6)
ROUTE_LOOPS = (6, 7, 8, 9)
GROUPS = 84
DROP_METHODS = {f"drop_v{layer}": index for index, layer in enumerate(SOURCES)}
ROUTE_METHODS = ("drop_v6", "drop_v6_route_lock")
L9_METHODS = {"l9_00": (False, False), "l9_01": (False, True),
              "l9_10": (True, False), "l9_11": (True, True)}
METHODS = ("base", "identity", *DROP_METHODS, "only_v6", "only_v0", "uniform",
           "group_raw_v6", *L9_METHODS, "l9_no_raw_v0", "route_control", "drop_v6_route_lock")


def fuse_values(slots, gates, method, grouped_raw_v6=None):
    if method == "group_raw_v6":
        slots = (*slots[:-1], replace_prefix(slots[-1], grouped_raw_v6))
    elif method == "only_v6":
        return slots[-1]
    elif method == "only_v0":
        return slots[0]
    elif method == "uniform":
        return torch.stack(slots).mean(dim=0)
    else:
        dropped = DROP_METHODS["drop_v6" if method == "drop_v6_route_lock" else method]
        keep = torch.arange(len(slots), device=gates.device) != dropped
        gates = gates * keep
        gates = gates / gates.sum(dim=-1, keepdim=True)
    return sum(gates[..., index:index + 1] * value for index, value in enumerate(slots))


def replace_prefix(values, prefix):
    return torch.cat((prefix, values[..., prefix.shape[-2]:, :]), dim=-2)


def gather_group_values(groups, means):
    index = groups.unsqueeze(-1).expand(*groups.shape, means.shape[-1])
    return means.gather(-2, index)


def mean_group_values(groups, values, n):
    index = groups.unsqueeze(-1).expand_as(values)
    sums = values.new_zeros((*values.shape[:-2], n, values.shape[-1])).scatter_add_(-2, index, values)
    counts = values.new_zeros((*groups.shape[:-1], n)).scatter_add_(
        -1, groups, torch.ones_like(groups, dtype=values.dtype))
    return gather_group_values(groups, sums / counts.unsqueeze(-1))


def l9_values(k, values, group_prefix, swap_raw):
    raw, fused = values.chunk(2, dim=-1)
    if swap_raw:
        raw = replace_prefix(raw, raw[..., :P, :].roll(P // 2, dims=-2))
    if group_prefix is not None:
        repeats = group_prefix.shape[1] // fused.shape[1]
        k = k.repeat_interleave(repeats, dim=1)
        raw = raw.repeat_interleave(repeats, dim=1)
        fused = replace_prefix(fused.repeat_interleave(repeats, dim=1), group_prefix)
    return k, torch.cat((raw, fused), dim=-1)


def select_routes(logits, expert_bias, top_k):
    return (logits.float().sigmoid() + expert_bias).topk(top_k, dim=-1).indices


def route_overlap(native, changed):
    common = (native.unsqueeze(-1) == changed.unsqueeze(-2)).any(dim=-1)
    return common.float().mean(dim=-1)


def assert_same(actual, expected, label):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=label)


def run_arm(net, ids, method, base=None, raw_groups=None, l9_prefix=None):
    state = {"attention": {}, "route_logits": {}, "routes": {}, "moe": {}}
    changed_fusion = None
    change_l6 = method in DROP_METHODS or method in (
        "only_v6", "only_v0", "uniform", "group_raw_v6", "drop_v6_route_lock")
    record_routes = method in ("base", "route_control", *ROUTE_METHODS)
    lock_routes = method in ("route_control", "drop_v6_route_lock")
    global_tail_mask = causal_mask(ids.shape[1], ids.device)[P:]

    def fusion(loop, _v0, slots, gates, fused):
        nonlocal changed_fusion
        if loop == 6:
            if method == "base":
                state["gate_mean"] = gates[..., :P, :].mean(dim=(1, 2))
                state["raw_v6"] = slots[-1][..., :P, :].contiguous()
            if change_l6:
                changed_fusion = fuse_values(slots, gates, method, raw_groups)
        return fused

    def attention(loop, q, k, v, mask, _window, native):
        if method == "base":
            output = native(q, k, v, mask)
            if loop in ROUTE_LOOPS:
                state["attention"][loop] = output[..., :P, :].contiguous()
            if loop in (6, 9):
                state[f"qk{loop}"] = tuple(tensor[..., :P, :].contiguous() for tensor in (q, k))
            if loop == 9:
                state["fused_l9"] = v.chunk(2, dim=-1)[1][..., :P, :].contiguous()
            return output

        alter_l6_read = change_l6 and loop in ROUTE_LOOPS
        alter_l9_read = loop == 9 and method in ("l9_01", "l9_10", "l9_11", "l9_no_raw_v0")
        if not (alter_l6_read or alter_l9_read):
            return native(q, k, v, mask)
        tail_mask = global_tail_mask if mask is None else mask[..., P:, :]
        if alter_l6_read:
            raw = v.chunk(2, dim=-1)[0]
            v = torch.cat((raw, changed_fusion), dim=-1)
        elif method != "l9_no_raw_v0":
            group, swap = L9_METHODS[method]
            k, v = l9_values(k, v, l9_prefix if group else None, swap)

        tail = native(q[..., P:, :], k, v, tail_mask)
        if method == "l9_no_raw_v0":
            raw, fused = tail.chunk(2, dim=-1)
            tail = torch.cat((torch.zeros_like(raw), fused), dim=-1)
        return torch.cat((base["attention"][loop], tail), dim=-2)

    def router_hook(loop):
        def hook(_module, _args, logits):
            if loop in state["route_logits"]:
                raise RuntimeError(f"{method}: duplicate router call at L{loop}")
            applied = base["route_logits"][loop].clone() if lock_routes else logits
            state["route_logits"][loop] = applied.detach().clone()
            selected = select_routes(applied, net.ffn.expert_bias, net.ffn.k)
            state["routes"][loop] = selected.view(*ids.shape, net.ffn.k)
            if lock_routes:
                return applied
        return hook

    def moe_hook(_module, args, output):
        _, loop, _ = args
        if loop in ROUTE_LOOPS:
            if loop in state["moe"]:
                raise RuntimeError(f"{method}: duplicate MoE call at L{loop}")
            state["moe"][loop] = output[:, P:].contiguous()

    with ExitStack() as cleanup:
        cleanup.callback(setattr, net, "attention_transform", net.attention_transform)
        cleanup.callback(setattr, net, "fusion_transform", net.fusion_transform)
        net.attention_transform = attention
        net.fusion_transform = fusion
        if record_routes:
            for loop in ROUTE_LOOPS:
                cleanup.callback(net.ffn.gates[loop].register_forward_hook(router_hook(loop)).remove)
            cleanup.callback(net.ffn.register_forward_hook(moe_hook).remove)
        logits = net(ids)[:, P:].contiguous()

    if record_routes:
        for key in ("route_logits", "routes", "moe"):
            if set(state[key]) != set(ROUTE_LOOPS):
                raise RuntimeError(f"{method}: incomplete {key} at L6–L9")
    if lock_routes:
        for loop in ROUTE_LOOPS:
            torch.testing.assert_close(state["route_logits"][loop], base["route_logits"][loop], rtol=0, atol=0)
            torch.testing.assert_close(state["routes"][loop], base["routes"][loop], rtol=0, atol=0)
    return logits, state


def group_prefixes(base):
    q6, k6 = base["qk6"]
    raw = base["raw_v6"]
    repeats = q6.shape[1] // k6.shape[1]
    # GQA query heads [0, 2, 4, 6] provide one ranking per KV head at the write.
    groups, _, _, _ = protect_groups(q6[:, ::repeats], k6, raw, GROUPS)
    raw_means = mean_group_values(groups, raw, GROUPS)

    q9, k9 = base["qk9"]
    # L9 has its own grouping for each actual query head.
    fused = base["fused_l9"]
    repeats = q9.shape[1] // k9.shape[1]
    groups, _, pooled, _ = protect_groups(q9, k9.repeat_interleave(repeats, dim=1),
                                          fused.repeat_interleave(repeats, dim=1), GROUPS)
    return raw_means, gather_group_values(groups, pooled)


def score(reference, candidate, targets):
    kl = (reference.exp() * (reference - candidate)).sum(dim=-1)
    nll = -candidate.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    hit = (candidate.argmax(dim=-1) == targets).to(candidate.dtype)
    return torch.stack((nll, kl, hit), dim=-1)


def evaluate_batch(net, tokens):
    ids, targets = tokens[:, :-1], tokens[:, P + 1:]
    native_logits = net(ids)[:, P:].contiguous()
    base_logits, base = run_arm(net, ids, "base")
    assert_same(base_logits, native_logits, "Base capture versus the unhooked model")
    reference = native_logits.log_softmax(dim=-1)
    raw_prefix, l9_prefix = group_prefixes(base)
    scores, overlaps, relative = [score(reference, reference, targets)], [], []
    for method in METHODS[1:]:
        logits, state = run_arm(net, ids, method, base, raw_prefix, l9_prefix)
        if method in ("identity", "l9_00", "route_control"):
            assert_same(logits, native_logits, f"{method} versus the unhooked model")
            torch.testing.assert_close(logits.argmax(-1), native_logits.argmax(-1), rtol=0, atol=0,
                                       msg=f"{method} top1")
        scores.append(score(reference, logits.log_softmax(dim=-1), targets))
        if method in ROUTE_METHODS:
            overlaps.append(torch.stack([
                route_overlap(base["routes"][loop][:, P:], state["routes"][loop][:, P:])
                for loop in ROUTE_LOOPS
            ], dim=1))
            relative.append(torch.stack([
                (state["moe"][loop] - base["moe"][loop]).norm(dim=-1)
                / base["moe"][loop].norm(dim=-1) for loop in ROUTE_LOOPS
            ], dim=1))

    result = {"s": torch.stack(scores, dim=1), "l6_gate_mean": base["gate_mean"],
              "route_overlap": torch.stack(overlaps, dim=1),
              "moe_relative_l2": torch.stack(relative, dim=1)}
    for key, values in result.items():
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Non-finite {key}")
    return {key: values.cpu().numpy() for key, values in result.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be positive")

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["arm"] != "v6" or state["step"] != config["steps"]:
        raise ValueError("Expected a final v6 training checkpoint")
    net = build_model(config["arm"], config["model"])
    net.load_state_dict(state["model"], strict=True)
    del state
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = net.to(device="cuda", dtype=torch.float32).eval()

    val = np.load(args.data / "val.npy", mmap_mode="r")
    docs = np.load(args.data / "val_doc_ids.npy", mmap_mode="r")
    tokens, metadata = local_samples(val, docs)
    tokens = tokens[:, 0]
    batches = []
    for start in range(0, len(tokens), args.batch):
        selected = torch.as_tensor(tokens[start:start + args.batch], dtype=torch.long, device="cuda")
        batches.append(evaluate_batch(net, selected))
        print(f"probed {min(start + args.batch, len(tokens))}/{len(tokens)} documents", flush=True)
    data = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
    with args.out.open("xb") as output:
        np.savez(output, methods=np.asarray(METHODS), metric_names=np.array(["nll", "kl", "accuracy"]),
                 target_ids=tokens[:, P + 1:], query_positions=np.arange(P, P + T),
                 source_loops=np.asarray(SOURCES), route_methods=np.asarray(ROUTE_METHODS),
                 route_loops=np.asarray(ROUTE_LOOPS), **metadata, **data)


if __name__ == "__main__":
    main()
