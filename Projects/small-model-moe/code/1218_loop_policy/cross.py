"""Collect and score the K1 A0 L6 fusion-gate and L6–L9 routing cross."""

import argparse
from functools import partial
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

from gate import BATCH, CAL_ROWS, ROUTE_LOOPS, SKIP_ROWS, SOURCES, replacement_logits
from kv_probe import check_close, check_exact, predictions
from score import previous_distances, resampled_means, write_csv


PANEL_ROWS = 96
CAL_END = SKIP_ROWS + CAL_ROWS
EVAL_END = CAL_END + 3 * PANEL_ROWS
AB_ROWS = 2 * PANEL_ROWS
PANEL_SLICES = {
    "A": slice(0, PANEL_ROWS), "B": slice(PANEL_ROWS, AB_ROWS),
    "AB": slice(0, AB_ROWS), "C": slice(AB_ROWS, 3 * PANEL_ROWS),
}
CONTRASTS = (("static", "base"), ("locked", "base"),
             ("static", "locked"), ("donor", "base"))
METRICS = ("total", "mass", "within")
N_BUCKETS = 5


def bucket_mass_nll(logits, target_buckets, bucket_members):
    full_log_mass = torch.logsumexp(logits, dim=-1)
    bucket_log_mass = torch.stack([
        torch.logsumexp(logits.index_select(-1, members), dim=-1)
        for members in bucket_members
    ], dim=-1)
    target_log_mass = bucket_log_mass.gather(-1, target_buckets.unsqueeze(-1)).squeeze(-1)
    return full_log_mass - target_log_mass


def replay_route(recorded, loop, _h, _probs, idx, weights):
    if loop in ROUTE_LOOPS:
        return recorded[loop]
    return idx, weights


def run_condition(net, ids, name, token_buckets, bucket_members, static_log=None, replay=None):
    applied = {}
    gate_calls = 0

    def observe(event, loop, **details):
        if event == "route" and loop in ROUTE_LOOPS:
            if loop in applied:
                raise RuntimeError(f"{name}: duplicate L{loop} route event")
            applied[loop] = (details["idx"].clone(), details["weights"].clone())

    def static_hook(_module, _inputs, output):
        nonlocal gate_calls
        gate_calls += 1
        logits = output.view(*ids.shape, net.h, SOURCES)
        return replacement_logits("static", logits, ids, static_log, None).reshape_as(output)

    previous_observer = net.observer
    previous_transform = net.route_topk_transform
    hook = None
    try:
        if static_log is not None:
            hook = net.slot_gates[5].register_forward_hook(static_hook)
        net.observer = observe
        if replay is not None:
            net.route_topk_transform = partial(replay_route, replay)
        h, _, info = net.forward_body(ids)
    finally:
        net.observer = previous_observer
        net.route_topk_transform = previous_transform
        if hook is not None:
            hook.remove()

    if static_log is not None and gate_calls != 1:
        raise RuntimeError(f"{name}: expected one L6 gate call, saw {gate_calls}")
    if set(applied) != set(ROUTE_LOOPS):
        raise RuntimeError(f"{name}: expected L6–L9 route events, saw {sorted(applied)}")
    if replay is not None:
        for loop in ROUTE_LOOPS:
            for kind, actual, expected in zip(("IDs", "weights"), applied[loop], replay[loop], strict=True):
                check_exact(actual, expected, f"{name}: applied L{loop} route {kind}")

    z = net._read_only_pass(h + net.ahead_emb.weight[0].view(1, 1, net.d), info)
    logits = net.head(net.nf(z))
    nll, top1 = predictions(logits, ids)
    mass_nll = bucket_mass_nll(logits[:, :-1], token_buckets[ids[:, 1:]], bucket_members)
    for metric, values in (("total", nll), ("mass", mass_nll)):
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"{name}: non-finite {metric} NLL")
    return {"nll": nll, "mass_nll": mass_nll, "top1": top1[:, :-1]}, applied


def evaluate_batch(net, ids, token_buckets, bucket_members, static_log):
    inputs = net, ids
    buckets = token_buckets, bucket_members
    base, base_routes = run_condition(*inputs, "base", *buckets)
    native_nll, native_top1 = predictions(net(ids)[0], ids)
    check_close(base["nll"], native_nll, "Base NLL versus model(ids)[0]")
    check_exact(base["top1"], native_top1[:, :-1], "Base top1 versus model(ids)[0]")

    static, static_routes = run_condition(*inputs, "static", *buckets, static_log=static_log)
    locked, _ = run_condition(*inputs, "locked", *buckets, static_log=static_log, replay=base_routes)
    donor, _ = run_condition(*inputs, "donor", *buckets, replay=static_routes)
    control, _ = run_condition(*inputs, "control", *buckets, replay=base_routes)
    check_close(control["nll"], base["nll"], "Control total NLL")
    check_close(control["mass_nll"], base["mass_nll"], "Control bucket mass NLL")
    check_exact(control["top1"], base["top1"], "Control top1")

    return {f"{name}_{key}": value.cpu().numpy()
            for name, metrics in (("base", base), ("static", static), ("locked", locked),
                                  ("donor", donor), ("control", control))
            for key, value in metrics.items()}


def target_groups(ids, documents, token_buckets):
    targets = ids[:, 1:]
    buckets = token_buckets[targets]
    distances = previous_distances(ids, documents, np.arange(1, ids.shape[1]))
    common = buckets == 0
    rare = buckets == 4
    return {"all": np.ones_like(rare), "common": common, "common_known": common & (targets != 0),
            "unk": targets == 0, "rare": rare, "rare_first": rare & (distances == -1),
            "rare_repeat": rare & (distances > 0), "rare_distant": rare & (distances >= 64)}


def contrast_arrays(raw):
    losses = {}
    for name in ("base", "static", "locked", "donor"):
        total = raw[f"{name}_nll"].astype(np.float64)
        mass = raw[f"{name}_mass_nll"].astype(np.float64)
        losses[name] = (total, mass, total - mass)
    deltas = {}
    for left, right in CONTRASTS:
        total, mass, within = (a - b for a, b in zip(losses[left], losses[right], strict=True))
        np.testing.assert_allclose(total, mass + within, rtol=0, atol=1e-12,
                                   err_msg=f"{left}-{right} NLL decomposition")
        for metric, values in zip(METRICS, (total, mass, within), strict=True):
            deltas[f"{left}-{right}", metric] = values
    return deltas


def effect_rows(panel, groups, deltas, rng):
    for group, mask in groups.items():
        row_targets = mask.sum(axis=1)
        active = row_targets > 0
        n_rows = int(active.sum())
        n_targets = int(row_targets.sum())
        prefix = {"panel": panel, "group": group, "n_targets": n_targets, "n_rows": n_rows}
        if n_rows:
            row_sums = np.column_stack([
                np.sum(values, axis=1, where=mask)[active] for values in deltas.values()
            ])
            counts = rng.multinomial(n_rows, np.full(n_rows, 1 / n_rows), size=3000)
            draws = resampled_means(counts, row_targets[active], row_sums)
            low, high = np.quantile(draws, (0.025, 0.975), axis=0)
            estimates = zip(row_sums.sum(axis=0) / n_targets, low, high, strict=True)
        else:
            estimates = [(None, None, None)] * len(deltas)
        for (contrast, metric), (mean, lower, upper) in zip(deltas, estimates, strict=True):
            yield {**prefix, "contrast": contrast, "metric": metric, "mean_delta_nll": mean,
                   "ci95_low": lower, "ci95_high": upper}


def select_rows(unique_document_rows, val, docs, p2):
    eligible = np.asarray(unique_document_rows(val, docs, EVAL_END)[SKIP_ROWS:EVAL_END], dtype=np.int64)
    if len(eligible) != EVAL_END - SKIP_ROWS:
        raise ValueError(f"Expected {EVAL_END - SKIP_ROWS} eligible calibration and evaluation rows")
    cal_rows, rows = eligible[:CAL_ROWS], eligible[CAL_ROWS:]
    np.testing.assert_array_equal(cal_rows, p2["cal_row_ids"], err_msg="P2 calibration rows")
    np.testing.assert_array_equal(rows[:AB_ROWS], p2["row_ids"], err_msg="P2 AB rows")
    sections = {"calibration": docs[cal_rows], **{name: docs[rows[PANEL_SLICES[name]]]
                                                 for name in ("A", "B", "C")}}
    unique = {name: np.unique(values) for name, values in sections.items()}
    for (left, left_docs), (right, right_docs) in combinations(unique.items(), 2):
        if np.intersect1d(left_docs, right_docs, assume_unique=True).size:
            raise ValueError(f"{left} and {right} share validation document IDs")
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "1211_history_readout_routing"))
    import model
    from diagnose_panels import unique_document_rows

    val = np.load(args.data / "val.npy").astype(np.int64)
    docs = np.load(args.data / "val_doc_ids.npy").astype(np.int64)
    buckets = np.load(args.data / "tok_bucket.npy").astype(np.int64)
    with np.load(args.root / "gate_03000.npz") as source:
        p2 = {name: source[name] for name in ("cal_row_ids", "row_ids", "static_probs", "base_nll", "static_nll")}
    rows = select_rows(unique_document_rows, val, docs, p2)
    if val[rows].shape != (3 * PANEL_ROWS, 512):
        raise ValueError("Expected 288 evaluation rows with 512 positions each")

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

    if buckets.shape != (net.emb.num_embeddings,) or np.any((buckets < 0) | (buckets >= N_BUCKETS)):
        raise ValueError("tok_bucket.npy must assign each vocabulary ID to one of the five buckets")
    if p2["static_probs"].shape != (net.h, SOURCES):
        raise ValueError("P2 static probabilities must have one seven-source distribution per head")
    static_log = torch.from_numpy(p2["static_probs"]).log().cuda()
    device_buckets = torch.from_numpy(buckets).cuda()
    bucket_members = tuple(torch.from_numpy(np.flatnonzero(buckets == bucket)).cuda()
                           for bucket in range(N_BUCKETS))
    ids = val[rows]
    batches = [evaluate_batch(net, batch.cuda(), device_buckets, bucket_members, static_log)
               for batch in torch.from_numpy(ids).split(BATCH)]
    raw = {key: np.concatenate([batch[key] for batch in batches], axis=0) for key in batches[0]}
    for name in ("base_nll", "static_nll"):
        check_close(torch.from_numpy(raw[name][:AB_ROWS]), torch.from_numpy(p2[name]), f"P2 AB {name}")

    deltas = contrast_arrays(raw)
    rng = np.random.default_rng(1218)
    effects = []
    for panel, selection in PANEL_SLICES.items():
        groups = target_groups(ids[selection], docs[rows[selection]], buckets)
        effects.extend(effect_rows(panel, groups, {key: value[selection] for key, value in deltas.items()}, rng))

    args.out.mkdir()
    with (args.out / "raw.npz").open("xb") as stream:
        np.savez(stream, row_ids=rows, input_ids=ids, **raw)
    write_csv(args.out / "effects.csv", effects)


if __name__ == "__main__":
    main()
