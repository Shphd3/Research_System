"""Collect frozen L6 value-fusion gate interventions on disjoint K1 A0 rows."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from kv_probe import check_close, check_exact, predictions


BATCH = 8
SKIP_ROWS = 704
CAL_ROWS = 32
SOURCES = 7
ROUTE_LOOPS = (6, 7, 8, 9)
CONDITIONS = ("base", "replay", "static", "token", "swap", "latest", "uniform")


def calibration_tables(ids, probabilities, vocab_size):
    token_ids = ids.flatten()
    by_position = probabilities.flatten(0, 1).to(torch.float64)
    static = by_position.mean(dim=0)
    counts = torch.bincount(token_ids, minlength=vocab_size)
    totals = by_position.new_zeros((vocab_size, *static.shape))
    totals.index_add_(0, token_ids, by_position)
    seen = counts > 0
    by_token = static.expand_as(totals).clone()
    by_token[seen] = totals[seen] / counts[seen, None, None]
    return static.to(probabilities.dtype), by_token.to(probabilities.dtype), counts


def swap_adjacent_rows(logits):
    return logits.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def latest_logits(logits):
    result = torch.full_like(logits, -torch.inf)
    result[..., -1] = 0
    return result


def replacement_logits(condition, logits, ids, static_log, token_log):
    if condition == "replay":
        return logits.clone()
    if condition == "static":
        return static_log.expand_as(logits)
    if condition == "token":
        return token_log[ids]
    if condition == "swap":
        return swap_adjacent_rows(logits)
    if condition == "latest":
        return latest_logits(logits)
    if condition == "uniform":
        return torch.zeros_like(logits)
    raise ValueError(condition)


def gate_forward(net, ids, condition, static_log=None, token_log=None, *, collect_routes=True):
    gate_probabilities = []
    routes = {}

    def gate_hook(_module, _inputs, output):
        logits = output.view(*ids.shape, net.h, SOURCES)
        used = logits if condition == "base" else replacement_logits(
            condition, logits, ids, static_log, token_log
        )
        # Match the body's head-major layout when computing the effective softmax.
        gate_probabilities.append(used.transpose(1, 2).softmax(dim=-1).transpose(1, 2))
        if condition != "base":
            return used.reshape_as(output)

    def observe(event, loop, **details):
        if event == "route" and loop in ROUTE_LOOPS:
            if loop in routes:
                raise RuntimeError(f"{condition}: duplicate L{loop} route event")
            routes[loop] = details["idx"].view(*ids.shape, 4)

    previous_observer = net.observer
    handle = net.slot_gates[5].register_forward_hook(gate_hook)
    try:
        if collect_routes:
            net.observer = observe
        h, _, info = net.forward_body(ids)
    finally:
        handle.remove()
        net.observer = previous_observer

    if len(gate_probabilities) != 1:
        raise RuntimeError(f"{condition}: expected one L6 gate call, saw {len(gate_probabilities)}")
    probs, = gate_probabilities
    if not torch.isfinite(probs).all():
        raise FloatingPointError(f"{condition}: non-finite L6 gate probabilities")
    check_close(probs.sum(dim=-1), torch.ones_like(probs[..., 0]), f"{condition}: gate normalization")
    if not collect_routes:
        return probs

    if set(routes) != set(ROUTE_LOOPS):
        raise RuntimeError(f"{condition}: expected L6–L9 route events, saw {sorted(routes)}")
    route_ids = torch.stack([routes[loop] for loop in ROUTE_LOOPS], dim=1)
    z = net._read_only_pass(h + net.ahead_emb.weight[0].view(1, 1, net.d), info)
    nll, top1 = predictions(net.head(net.nf(z)), ids)
    if not torch.isfinite(nll).all():
        raise FloatingPointError(f"{condition}: non-finite next-token NLL")
    return probs, nll, top1[:, :-1], route_ids


def evaluate_batch(net, ids, static_log, token_log):
    base_probs, base_nll, base_top1, base_routes = gate_forward(net, ids, "base")
    native_nll, native_top1 = predictions(net(ids)[0], ids)
    check_close(base_nll, native_nll, "Base NLL versus model(ids)[0]")
    check_exact(base_top1, native_top1[:, :-1], "Base top1 versus model(ids)[0]")

    results = {"base_probs": base_probs.cpu().numpy()}
    for name in CONDITIONS:
        if name == "base":
            probs, nll, top1, routes = base_probs, base_nll, base_top1, base_routes
        else:
            probs, nll, top1, routes = gate_forward(net, ids, name, static_log, token_log)
        if name == "replay":
            check_exact(probs, base_probs, "Replay L6 gate probabilities")
            check_close(nll, base_nll, "Replay NLL")
            check_exact(top1, base_top1, "Replay top1")
            check_exact(routes, base_routes, "Replay L6–L9 route IDs")
        results[f"{name}_nll"] = nll.cpu().numpy()
        results[f"{name}_top1"] = top1.cpu().numpy()
        results[f"{name}_route_ids"] = routes[:, :, :-1].cpu().numpy()
        results[f"{name}_tv"] = (0.5 * (probs - base_probs).abs().sum(dim=-1)).cpu().numpy()
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=192)
    args = parser.parse_args()
    if args.rows <= 0 or args.rows % BATCH:
        parser.error("--rows must be a positive multiple of 8")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "1211_history_readout_routing"))
    import model
    from diagnose_panels import unique_document_rows

    val = np.load(args.data / "val.npy").astype(np.int64)
    docs = np.load(args.data / "val_doc_ids.npy").astype(np.int64)
    requested = SKIP_ROWS + CAL_ROWS + args.rows
    selected = np.asarray(unique_document_rows(val, docs, requested)[SKIP_ROWS:], dtype=np.int64)
    if len(selected) != CAL_ROWS + args.rows:
        raise ValueError(f"Expected {CAL_ROWS + args.rows} eligible rows after skip, got {len(selected)}")
    cal_rows, rows = selected[:CAL_ROWS], selected[CAL_ROWS:]
    if np.intersect1d(docs[cal_rows], docs[rows]).size:
        raise ValueError("Calibration and evaluation rows share validation document IDs")

    model.configure_attention(False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if p["arm"] != "A0":
        raise ValueError(f"Expected an A0 checkpoint, got {p['arm']}")
    net = model.build_model(p["cfg"], p["arm"], backend="reference")
    net.load_state_dict(p["model"], strict=True)
    del p
    net = net.to(device="cuda", dtype=torch.float32).eval()

    cal_ids = torch.from_numpy(val[cal_rows])
    cal_probs = torch.cat([
        gate_forward(net, batch.cuda(), "base", collect_routes=False).cpu()
        for batch in cal_ids.split(BATCH)
    ])
    static, by_token, counts = calibration_tables(cal_ids, cal_probs, net.emb.num_embeddings)
    static_log, token_log = static.log().cuda(), by_token.log().cuda()

    eval_ids = val[rows]
    batches = [evaluate_batch(net, batch.cuda(), static_log, token_log)
               for batch in torch.from_numpy(eval_ids).split(BATCH)]
    output = {key: np.concatenate([batch[key] for batch in batches], axis=0)
              for key in batches[0]}
    with args.out.open("xb") as stream:
        np.savez(stream, row_ids=rows, cal_row_ids=cal_rows, input_ids=eval_ids,
                 static_probs=static.numpy(), token_counts=counts.numpy(), **output)


if __name__ == "__main__":
    main()
