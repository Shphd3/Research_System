"""Replay D1--D3 from trained K1 checkpoints and a pinned validation split."""

from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from diagnose_metrics import geometry, js_divergence, linear_probe, paired_ci, write_csv, write_json
from diagnose_observers import RouteCapture, RouteLoad, SlotSample, StateSample, install_route_override
from diagnose_panels import prefix_pairs, topic_panels, unique_document_rows


LOOPS = tuple(range(6, 10))


def batches(model, tokens, batch, observer=None, hook=None, context=None):
    """Yield final-head native losses, one value per target token."""
    before = model.observer
    model.observer = observer
    try:
        for start in range(0, len(tokens), batch):
            ids = torch.as_tensor(tokens[start:start + batch].copy(), dtype=torch.long, device=next(model.parameters()).device)
            if hook is not None:
                hook(ids, start)
            with context() if context is not None else nullcontext():
                logits, _ = model(ids)
            losses = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                     ids[:, 1:].reshape(-1), reduction="none").view(len(ids), -1)
            if not torch.isfinite(losses).all():
                raise ValueError("Non-finite CE in frozen replay")
            yield losses.cpu().numpy()
    finally:
        model.observer = before


def run(model, tokens, batch, *, observer=None, hook=None, context=None):
    return np.concatenate(list(batches(model, tokens, batch, observer, hook, context)))


def fit_natural_probes(reader, tokens, fit_index, test_index, pos, anchor_token, output):
    results = []
    for (loop, site), records in sorted(reader.sample.items()):
        x = np.concatenate(records)
        token_pairs = tokens[:, pos - 2] * 65536 + tokens[:, pos - 1]
        tasks = (("current_token_id", tokens[:, pos]), ("previous_token_id", tokens[:, pos - 1]),
                 ("previous_two_token_phrase", token_pairs))
        for task, labels in tasks:
            fit = x[fit_index].reshape(-1, x.shape[-1])
            test = x[test_index].reshape(-1, x.shape[-1])
            label_fit = labels[fit_index].ravel()
            label_test = labels[test_index].ravel()
            result = linear_probe(fit, label_fit, test, label_test)
            results.append(dict(loop=loop, site=site, label=task, **result))
            if task != "current_token_id":
                matching_fit = tokens[fit_index][:, pos].ravel() == anchor_token
                matching_test = tokens[test_index][:, pos].ravel() == anchor_token
                previous = linear_probe(fit[matching_fit], label_fit[matching_fit], test[matching_test],
                                        label_test[matching_test])
                results.append(dict(loop=loop, site=site, label=task + "_fixed_current_id", **previous))
    for row in results:
        for key in ("fit_by_label", "holdout_by_label"):
            row[key] = json.dumps(row[key], sort_keys=True)
    write_csv(output / "d1_token_readouts.csv", results)


def d1(model, natural, doc_ids, state, positions, args, context, out):
    pos = positions.cpu().numpy()
    geometry_rows = []
    spectra = {}
    observed = []
    pairs = (doc_ids[:, pos], doc_ids[:, pos + state.lag]) if doc_ids is not None else None
    for (loop, site), values in sorted(state.sample.items()):
        samples = np.concatenate(values)
        adjacent = np.concatenate(state.neighbor[loop, site])
        stats, eig = geometry(samples, adjacent, pairs)
        geometry_rows.append(dict(loop=loop, site=site, **stats))
        spectra[f"L{loop}_{site}"] = eig
        observed.append(site)
    write_csv(out / "d1_geometry.csv", geometry_rows)
    np.savez(out / "d1_spectra.npz", **spectra)
    indices = unique_document_rows(natural, doc_ids, len(natural))
    natural_fit_count = len(indices) // 2
    fit, test = indices[:natural_fit_count], indices[natural_fit_count:]
    if not len(fit) or not len(test):
        raise ValueError("Need disjoint natural records for the D1 probe")
    count = np.bincount(natural[fit][:, pos].ravel())
    if len(count) > 1:
        count[0] = 0  # compact vocabulary UNK does not define the shared anchor
    anchor = int(count.argmax())
    fit_natural_probes(state, natural, fit, test, pos, anchor, out)
    panel, metadata = topic_panels(args.topic_panel, args.data, args.topic_per_class)
    write_json(out / "d1_panel.json", {
        "positions_0based": pos.tolist(), "geometry_lag": state.lag, "anchor_id": anchor,
        "natural_fit_rows": fit.tolist(), "natural_holdout_rows": test.tolist(),
        "document_ids_checked": doc_ids is not None, "sites": sorted(set(observed)),
        "topic_panel": metadata,
    })
    if not panel:
        return
    readout_rows = []
    for condition in ("natural", "matched"):
        learned = {}
        for split in ("fit", "test"):
            text = panel[split][condition]
            y = panel[split][condition + "_label"]
            if not len(text):
                continue
            probe = StateSample(torch.as_tensor([text.shape[1] - 2], device=positions.device))
            run(model, text, args.batch, observer=probe, context=context)
            learned[split] = {key: np.concatenate(values).squeeze(1)
                              for key, values in probe.sample.items()}, y
        if set(learned) != {"fit", "test"}:
            continue
        a, ya = learned["fit"]
        b, yb = learned["test"]
        for (loop, site), data in sorted(a.items()):
            result = linear_probe(data, ya, b[loop, site], yb)
            for key in ("fit_by_label", "holdout_by_label"):
                result[key] = json.dumps(result[key], sort_keys=True)
            readout_rows.append(dict(loop=loop, site=site, layout=condition, **result))
    write_csv(out / "d1_topic_readouts.csv", readout_rows)


def summarize_slots(samples, ids, positions, bucket):
    freq = [bucket[ids[:, positions]], bucket[ids[:, positions + 1]]]
    for loop, sample in samples.items():
        shape = sample["p"].shape
        for head in range(-1, shape[-2]):
            hidx = slice(None) if head < 0 else slice(head, head + 1)
            for axis, labels in zip(("all", "input", "target"), (np.zeros_like(freq[0]), *freq)):
                for band in np.unique(labels):
                    use = labels == band
                    mass = sample["p"][use][:, hidx]
                    distance = sample["distance"][use][:, hidx]
                    row = dict(loop=loop, head=head, group_axis=axis, bucket=int(band),
                               queries=int(use.sum()), head_queries=int(mass.shape[0] * mass.shape[1]),
                               distance_tokens=float((mass * distance).sum(-1).mean()))
                    for key in ("slot_entropy", "source_v0", "query_v0", "focal_scale", "semantic_gate"):
                        row[key] = float(sample[key][use][:, hidx].mean()) if key in sample else None
                    for slot in range(shape[-1]):
                        weight = mass[..., slot]
                        s = float(weight.sum())
                        semantic_id = slot + 1 if loop >= 6 else loop
                        yield dict(**row, slot=semantic_id, mass=float(weight.mean()),
                                   slot_distance=float((weight * distance[..., slot]).sum() / s) if s > 0 else None,
                                   slot_source_v0=float(sample["slot_source_v0"][use][:, hidx, slot].mean())
                                   if "slot_source_v0" in sample else None)


def d2_pair(model, pairs, position, args, context, out, softcap):
    recorder = SlotSample(torch.as_tensor([position], device=args.device), softcap=softcap)
    run(model, pairs, args.batch, observer=recorder, context=context)
    table = []
    for loop, tensors in recorder.distribution().items():
        if loop not in LOOPS:
            continue
        p = tensors["p"][:, 0]
        difference = .5 * np.abs(p[::2] - p[1::2]).sum(-1)
        mean, low, high = paired_ci(difference.mean(1))
        table.append(dict(loop=loop, pairs=len(difference), slot_mass_tv=mean, low95=low, high95=high))
    write_csv(out / "d2_fixed_suffix_slot_shift.csv", table)


def d2_ablation(model, panel, args, context, out, reference, bucket):
    bucket_targets = bucket[panel[:, 1:]]
    table = []
    raw = {}
    for loop in LOOPS:
        for slot in range(len(model.kv_refresh_loops)):
            model.blocked_slot = (loop, slot)
            try:
                perturbed = run(model, panel, args.batch, context=context)
            finally:
                model.blocked_slot = None
            delta = perturbed - reference
            raw[f"L{loop}_KV{slot+1}"] = delta
            for band in [-1, *np.unique(bucket_targets)]:
                include = np.ones_like(delta, dtype=bool) if band < 0 else bucket_targets == band
                tokens = include.sum(1)
                totals = (delta * include).sum(1)
                den = [(i, t) for i, t in enumerate(tokens) if t > 0]
                if not den:
                    continue
                ix, counts = (np.asarray(a) for a in zip(*den))
                # Cluster bootstrap preserving per-token weighting.
                draws = np.random.default_rng(1211).integers(len(ix), size=(1000, len(ix)))
                values = totals[ix][draws].sum(1) / counts[draws].sum(1)
                low, high = map(float, np.quantile(values, [.025, .975]))
                table.append(dict(loop=loop, slot=slot+1, target_bucket=int(band), sequences=int(len(ix)),
                                  tokens=int(counts.sum()), delta_ce=float(totals.sum() / counts.sum()),
                                  low95=low, high95=high))
        print(f"Completed D2 ablations for L{loop}", flush=True)
    write_csv(out / "d2_slot_ablation.csv", table)
    np.savez_compressed(out / "d2_token_deltas.npz", **raw)


def d3(model, panel, position, args, context, out):
    rows, detail = [], []
    if args.batch % 2:
        raise ValueError("Independent donor prefixes must stay in complete pairs")
    for loop in LOOPS:
        baseline = RouteCapture(loop, position)
        nll = run(model, panel, args.batch, observer=baseline, context=context)[::2]
        base = {k:np.concatenate(a) for k, a in baseline.samples.items()}
        for mode in ("other_prefix", "zero", "disjoint_next_best"):
            capture = RouteCapture(loop, position)
            install_route_override(model, loop, position, mode)
            try:
                perturbed = run(model, panel, args.batch, observer=capture, context=context)[::2]
            finally:
                model.route_context_transform = None
                model.route_topk_transform = None
            changed = {k:np.concatenate(a) for k, a in capture.samples.items()}
            h_error = float(np.abs(base["h"] - changed["h"]).max())
            h_relative = float(np.linalg.norm(base["h"] - changed["h"]) /
                               max(np.linalg.norm(base["h"]), 1e-9))
            if h_relative > .001:
                raise ValueError(f"Route intervention at L{loop} unexpectedly altered h: {h_relative}")
            delta = perturbed - nll
            per_anchor = delta[:, position]
            seq_ce = delta.mean(1)
            js = js_divergence(base["probs"], changed["probs"])
            topk = (base["idx"][:, :, None] == changed["idx"][:, None, :]).any(-1).mean(-1)
            local = np.linalg.norm(changed["output"] - base["output"], axis=1)
            base_norm = np.linalg.norm(base["output"], axis=1).clip(1e-9)
            mean, lo, hi = paired_ci(per_anchor)
            global_mean, global_lo, global_hi = paired_ci(seq_ce)
            local_mean, local_lo, local_hi = paired_ci(local / base_norm)
            if mode == "disjoint_next_best" and np.any(topk > 0):
                raise AssertionError("Dispatch-only ablation did not use disjoint experts")
            rows.append(dict(loop=loop, intervention=mode, pairs=len(delta), anchor_position=position,
                             anchor_delta_ce=mean, anchor_low95=lo, anchor_high95=hi,
                             full_delta_ce=global_mean, full_low95=global_lo, full_high95=global_hi,
                             routing_js=float(js.mean()), topk_overlap=float(topk.mean()),
                             local_output_delta=local_mean, local_low95=local_lo, local_high95=local_hi,
                             max_h_change=h_error, h_relative_change=h_relative))
            for i in range(len(delta)):
                detail.append(dict(loop=loop, intervention=mode, pair=i,
                                   anchor_ce=float(nll[i, position]), anchor_delta_ce=float(per_anchor[i]),
                                   full_delta_ce=float(seq_ce[i]), js_nats=float(js[i]),
                                   overlap=float(topk[i]), local_relative_delta=float(local[i]/base_norm[i]),
                                   base_experts=json.dumps(base["idx"][i].astype(int).tolist()),
                                   changed_experts=json.dumps(changed["idx"][i].astype(int).tolist())))
        print(f"Completed D3 interventions for L{loop}", flush=True)
    write_csv(out / "d3_router_intervention.csv", rows)
    write_csv(out / "d3_router_by_pair.csv", detail)


def inference_time(model, tokens, batch, context, repeats):
    device = next(model.parameters()).device
    if device.type != "cuda" or repeats <= 0:
        return None
    ids = torch.as_tensor(tokens[:batch].copy(), dtype=torch.long, device=device)
    if model.arm == "A2":
        from train import independent_donors
        model.route_permutation = independent_donors(np.arange(len(ids)))
    warmups = 5
    intervals = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(repeats)]
    with context():
        for _ in range(warmups):
            model(ids)
        torch.cuda.synchronize(device)
        for start, end in intervals:
            start.record()
            model(ids)
            end.record()
    torch.cuda.synchronize(device)
    times = [start.elapsed_time(end) for start, end in intervals]
    return dict(batch=len(ids), sequence_length=ids.shape[1], warmups=warmups,
                repetitions=repeats, milliseconds=times, median_ms=float(np.median(times)),
                scope="Full causal next-token logits on a resident tensor, no training loss")


@torch.inference_mode()
def main(args):
    from model import build_model

    if args.batch % 2:
        raise ValueError("Batch size must be even for paired diagnostics")
    tic = time.monotonic()
    data = args.data
    val = np.load(data / "val.npy", mmap_mode="r")
    bucket_path = next(path for path in [data / "tok_bucket.npy", data / "bucket.npy"] if path.exists())
    bucket = np.load(bucket_path)
    docs_path = data / "val_doc_ids.npy"
    docs = np.load(docs_path, mmap_mode="r") if docs_path.exists() else None
    natural = np.asarray(val[:args.natural_rows], dtype=np.int64)
    natural_docs = np.asarray(docs[:len(natural)]) if docs is not None else None
    pairs, description = prefix_pairs(val, docs, args.pairs, suffix=args.suffix)
    ablation_rows = unique_document_rows(natural, natural_docs, args.ablation_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    panel_manifest = {
        "data": str(data), "validation_rows": list(range(len(natural))), "pair_design": description,
        "ablation_rows": ablation_rows.tolist(),
        "target_count_per_row": int(val.shape[1] - 1), "topic_asset": str(args.topic_panel) if args.topic_panel else None,
    }
    panels_path = args.output / "panels.json"
    if panels_path.exists() and json.loads(panels_path.read_text()) != panel_manifest:
        raise ValueError("Frozen panels differ from this directory's prior diagnostics")
    write_json(panels_path, panel_manifest)
    lag = 8
    positions = torch.arange(16, val.shape[1] - lag - 1, 32, device=args.device)
    if not len(positions):
        raise ValueError("Natural sequences too short for fixed-position diagnostics")
    probe_position = description["anchor_position"]
    context = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if args.device.startswith("cuda") else nullcontext()
    receipt = args.output / "receipt.json"
    records = json.loads(receipt.read_text())["arms"] if receipt.exists() else []
    for arm in ("A0", "A1", "A2"):
        checkpoint_path = getattr(args, arm.lower())
        if checkpoint_path is None:
            continue
        print(f"Starting frozen checkpoints diagnostics for {arm}", flush=True)
        start = time.monotonic()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if str(checkpoint["arm"]).upper() != arm or checkpoint["step"] < 1:
            raise ValueError("Expected a trained checkpoint in the specified arm")
        model = build_model(checkpoint["cfg"], arm).to(args.device).eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint["model"]
        step = checkpoint["step"]
        out = args.output / arm
        out.mkdir(exist_ok=True)
        load = RouteLoad(positions, bucket)
        state = StateSample(positions, lag)
        slots = SlotSample(positions, softcap=float(getattr(model, "l0_softcap", 12.0)))

        def observer(event, loop, **val):
            load(event, loop, **val)
            if arm == "A0":
                state(event, loop, **val)
                slots(event, loop, **val)

        def load_batch(ids, start):
            load.set_batch(ids)
            if arm == "A2" and ids.is_cuda:
                from train import independent_donors
                model.route_permutation = independent_donors(np.arange(start, start + len(ids)))

        baseline = run(model, natural, args.batch, observer=observer, hook=load_batch, context=context)
        write_csv(out / "d3_expert_load.csv", load.rows(arm))
        if arm == "A0":
            d1(model, natural, natural_docs, state, positions, args, context, out)
            write_csv(out / "d2_slots.csv", summarize_slots(slots.distribution(), natural,
                                                           positions.cpu().numpy(), bucket))
            d2_pair(model, pairs, probe_position, args, context, out, float(getattr(model, "l0_softcap", 12.0)))
            d2_ablation(model, natural[ablation_rows], args, context, out, baseline[ablation_rows], bucket)
        if arm == "A1":
            d3(model, pairs, probe_position, args, context, out)
        timing = inference_time(model, natural, args.batch, context, args.inference_repeats)
        records = [record for record in records if record["arm"] != arm]
        records.append(dict(arm=arm, checkpoint=str(checkpoint_path), step=int(step),
                            natural_baseline_ce=float(baseline.mean()), seconds=time.monotonic() - start,
                            inference=timing))
        write_json(receipt, {
            "arms": records, "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device,
            "batch": args.batch, "slots_and_expert_load": "fixed sampled positions; native causal replay",
            "d3_full_ce": "descriptive full-window mean after perturbing a single late anchor",
            "elapsed_seconds": time.monotonic() - tic,
        })
        del model, checkpoint


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    for arg in ("a0", "a1", "a2"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--topic-panel", type=Path, help="Registered M2D2 N8 input with fit.jsonl and test.jsonl")
    parser.add_argument("--topic-per-class", type=int, default=16)
    parser.add_argument("--natural-rows", type=int, default=128)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--suffix", type=int, default=96)
    parser.add_argument("--ablation-rows", type=int, default=32)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--inference-repeats", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    opts = parser.parse_args()
    if not any((opts.a0, opts.a1, opts.a2)):
        parser.error("At least one trained checkpoint is required")
    main(opts)
