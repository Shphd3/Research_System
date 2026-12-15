"""Measure document-disjoint native Qwen3 next-token gradients at the E16 hook."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from conditional_capacity_e16 import DATA, EXP, SEQ, SEQS_PER_SHARD, TREE, data, digest

EOS = 151645
SEED = 112960
HF = Path("/data/250010109/dependency_packages/hf_transformers_qwen3")
HD4 = EXP / "1113_hd4"
INPUT_ASSETS = [
    "model_qwen3_0p6b_base_official_a5", "sae_qwen3_0p6b_e16_layer27_final_1b",
    "dataset_teacher_routing_dev_eval_20261109", "analysis_hd4_e16_tree_20261113",
    "analysis_hifer_full_feature_hierarchy_20261123",
]


def read_pairs(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def stratified_pairs(rows, cap):
    if not cap:
        return rows
    rng = np.random.default_rng(SEED)
    controls = {row["matched_pair_id"]: row for row in rows if row["group"] == "D"}
    keep = []
    for group in sorted({row["group"] for row in rows} - {"D"}):
        eligible = [row for row in rows if row["group"] == group]
        if any(row["pair_id"] not in controls for row in eligible):
            raise RuntimeError(f"Group {group} contains structural pairs without matched controls")
        picked = [eligible[index] for index in rng.choice(len(eligible), min(cap, len(eligible)), replace=False)]
        keep.extend(picked)
        keep.extend(controls[row["pair_id"]] for row in picked)
    if not keep:
        raise RuntimeError("No matched structural pairs were available")
    return keep


def activation_positions(pairs):
    features = sorted({int(row[field]) for row in pairs for field in ("feature_a", "feature_b")})
    position_lists = {feature: [] for feature in features}
    for shard in range(32):
        ids, values = data("EVAL", shard)
        positions, slots = np.nonzero((values > 0) & np.isin(ids, features))
        feature_ids = ids[positions, slots]
        for feature in np.unique(feature_ids):
            position_lists[feature].append(positions[feature_ids == feature] + shard * SEQ * SEQS_PER_SHARD)
    return {feature: np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
            for feature, chunks in position_lists.items()}


def document_split(tokens):
    eos = np.flatnonzero(tokens[:-1] == EOS)
    seqs = (len(tokens) - 1) // SEQ
    doc = np.searchsorted(eos, np.arange(len(tokens) - 1))
    mid = seqs // 2
    folds = np.repeat(np.arange(seqs) >= mid, SEQ).astype(np.int8)
    left, right = doc[:mid * SEQ], doc[mid * SEQ:]
    shared = np.intersect1d(left, right)
    if len(shared):
        touching = np.flatnonzero(np.isin(doc.reshape(seqs, SEQ), shared).any(axis=1))
        folds.reshape(seqs, SEQ)[touching] = -1
    if np.intersect1d(doc[folds == 0], doc[folds == 1]).size:
        raise RuntimeError("Source document overlaps the two gradient folds")
    # An EOS prefix's next token belongs to the next document.
    folds[eos] = -1
    return doc, folds


def sample_positions(pairs, positions, docs, folds, cap):
    selection = []
    for pair in pairs:
        a, b = int(pair["feature_a"]), int(pair["feature_b"])
        members = positions[a], positions[b]
        pair_selection = []
        for side, (feature, mate) in enumerate((members, members[::-1])):
            exclusive = np.setdiff1d(feature, mate, assume_unique=True)
            for fold in (0, 1):
                eligible = exclusive[folds[exclusive] == fold]
                rng = np.random.default_rng(np.random.SeedSequence([SEED, a, b, fold, side]))
                # A uniform permutation picks one uniform event per document, then randomly caps documents.
                shuffled = rng.permutation(eligible)
                _, first = np.unique(docs[shuffled], return_index=True)
                selected = rng.permutation(shuffled[first])[:cap]
                pair_selection.append((selected, len(first)))
        selection.append(pair_selection)
    return selection


def load_model(manifest):
    sys.path[:0] = [str(HF), str(HD4)]
    from transformers import AutoModelForCausalLM
    from e16_sae_core import TopKSAE
    from lm_step import configure_runtime

    configure_runtime()
    identity = manifest["teacher"]
    base, sae_path = Path(identity["base"]), Path(identity["sae"])
    for path, key in ((base / "config.json", "model_config_sha256"),
                      (base / "model.safetensors", "model_weights_sha256"), (sae_path, "sae_sha256")):
        if digest(path) != identity[key]:
            raise RuntimeError(f"Frozen E16 payload fingerprint differed: {path}")
    model = AutoModelForCausalLM.from_pretrained(
        str(base), local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval().requires_grad_(False)
    sae = TopKSAE.from_pretrained(sae_path).to("cuda").eval().requires_grad_(False)
    if (model.config.model_type, len(model.model.layers), model.config.hidden_size,
            sae.d_model, sae.n_latents, sae.k, sae.encoder.weight.dtype) != (
            "qwen3", 28, 1024, 1024, 30000, 32, torch.float32):
        raise RuntimeError("Frozen E16 model or SAE shape differed")
    return model, sae


def measure(tokens, positions, batch_size, manifest):
    model, sae = load_model(manifest)
    sequences = np.unique(positions // SEQ)
    gradients = np.empty((len(positions), 1024), np.float32)
    losses = np.empty(len(positions), np.float32)
    cache_checks = []
    direct_gradient_max_abs = None
    hook_values = []

    def capture(_module, _args, output):
        value = output.detach().requires_grad_(True)
        hook_values.append(value)
        return value

    hook = model.model.layers[27].post_attention_layernorm.register_forward_hook(capture)
    try:
        for start in range(0, len(sequences), batch_size):
            seqs = sequences[start:start + batch_size]
            # Select the positions associated with these complete causal-context rows.
            left = np.searchsorted(positions, seqs[0] * SEQ)
            right = np.searchsorted(positions, (seqs[-1] + 1) * SEQ)
            batch_positions = positions[left:right]
            row_np = np.searchsorted(seqs, batch_positions // SEQ)
            row = torch.as_tensor(row_np, device="cuda")
            column = torch.as_tensor(batch_positions % SEQ, device="cuda")
            x = torch.as_tensor(tokens[seqs[:, None] * SEQ + np.arange(SEQ)], device="cuda", dtype=torch.long)
            y = torch.as_tensor(tokens[batch_positions + 1], device="cuda", dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
                if len(hook_values) != 1:
                    raise RuntimeError("Expected exactly one final MLP input hook invocation")
                activation = hook_values.pop()
                # After this hook the teacher is strictly positionwise, so
                # summing native CE does not mix selected target gradients.
                logits = model.lm_head(hidden[row, column]).float()
                ce = F.cross_entropy(logits, y, reduction="none")
                if start == 0:
                    direct, = torch.autograd.grad(ce[0], activation, retain_graph=True)
                derivative, = torch.autograd.grad(ce.sum(), activation)
            if start == 0:
                first = (row[0], column[0])
                direct_gradient_max_abs = float((direct[first].float() - derivative[first].float()).abs().max())
                if direct_gradient_max_abs > 1e-4:
                    raise RuntimeError("Single-target and pooled-target gradients differed at the measured hook")
            gradients[left:right] = derivative[row, column].float().cpu().numpy()
            losses[left:right] = ce.detach().cpu().numpy()
            if start < batch_size * 4:
                n_test = min(64, len(batch_positions))
                with torch.no_grad():
                    encoded = sae.encoder(activation[row[:n_test], column[:n_test]].float())
                    val, ids = encoded.relu().topk(sae.k, dim=-1)
                cache_checks.extend(zip(batch_positions[:n_test], ids.cpu().numpy(), val.cpu().numpy()))
            if start == 0 or start // batch_size % 16 == 0:
                print(f"Gradient forward rows {min(start + batch_size, len(sequences))}/{len(sequences)}", flush=True)
    finally:
        hook.remove()
    if not np.isfinite(gradients).all() or not np.isfinite(losses).all():
        raise RuntimeError("Nonfinite native E16 gradients or CE")
    return gradients, losses, cache_checks, len(sequences), direct_gradient_max_abs


def cache_overlap(checks):
    expected = {}
    for position, ids, values in checks:
        expected.setdefault(position // (SEQS_PER_SHARD * SEQ), []).append(
            (position % (SEQS_PER_SHARD * SEQ), set(ids[values > 0].tolist())))
    counts = []
    for shard, rows in sorted(expected.items()):
        ids, values = data("EVAL", shard)
        for position, online in rows:
            offline = set(ids[position][values[position] > 0].tolist())
            counts.append(len(offline & online) / len(offline | online))
    return dict(positions=len(counts), mean_positive_jaccard=float(np.mean(counts)),
                minimum_positive_jaccard=float(np.min(counts)))


def cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 0 else float("nan")


def pair_results(pairs, selection, positions, gradients, losses, min_docs):
    labels = ("a_left", "a_right", "b_left", "b_right")
    results = []
    for pair, samples in zip(pairs, selection):
        row = dict(pair)
        mean = []
        for label, (selected, support) in zip(labels, samples):
            row[f"{label}_documents"] = len(selected)
            row[f"{label}_eligible_documents"] = support
            selected_rows = np.searchsorted(positions, selected)
            mean.append(gradients[selected_rows].mean(axis=0, dtype=np.float64) if len(selected) else None)
            row[f"{label}_mean_nll"] = float(losses[selected_rows].mean()) if len(selected) else ""
        if min(len(selected) for selected, _ in samples) >= min_docs:
            a_l, a_r, b_l, b_r = mean
            row["gradient_cos_a_left_b_right"] = cosine(a_l, b_r)
            row["gradient_cos_b_left_a_right"] = cosine(b_l, a_r)
            row["gradient_cos_crossfold"] = (row["gradient_cos_a_left_b_right"] + row["gradient_cos_b_left_a_right"]) / 2
            row["gradient_cos_self_a"] = cosine(a_l, a_r)
            row["gradient_cos_self_b"] = cosine(b_l, b_r)
        else:
            for field in ("a_left_b_right", "b_left_a_right", "crossfold", "self_a", "self_b"):
                row[f"gradient_cos_{field}"] = ""
        results.append(row)
    return results


def summarize(rows):
    statics = [key for key in rows[0] if "cos" in key.lower() and not key.startswith("gradient_cos_")]
    report = {}
    for group in ("pooled", *sorted({row["group"] for row in rows})):
        selected = [row for row in rows if group == "pooled" or row["group"] == group]
        evaluable = [row for row in selected if row["gradient_cos_crossfold"] != ""
                     and np.isfinite(row["gradient_cos_crossfold"])]
        summary = dict(pairs=len(selected), evaluable_pairs=len(evaluable))
        if evaluable:
            gamma = [row["gradient_cos_crossfold"] for row in evaluable]
            for key in ("gradient_cos_crossfold", "gradient_cos_self_a", "gradient_cos_self_b"):
                summary[f"median_{key}"] = float(np.median([row[key] for row in evaluable]))
            summary["static_spearman"] = {}
            for key in statics:
                matched = [(float(row[key]), g) for row, g in zip(evaluable, gamma)
                           if row[key] and np.isfinite(float(row[key]))]
                if len(matched) >= 3 and all(len(set(column)) > 1 for column in zip(*matched)):
                    summary["static_spearman"][key] = dict(n=len(matched), rho=float(spearmanr(matched).statistic))
        report[group] = summary
    return report


def compare_static(out, path):
    measured = read_pairs(out / "native_e16_gradient_pairs.csv")
    static = {row["pair_id"]: row for row in read_pairs(path)}
    merged = []
    for measured_row in measured:
        static_row = static[measured_row["pair_id"]]
        fields = ("feature_a", "feature_b", "group")
        if any(measured_row[field] != static_row[field] for field in fields):
            raise RuntimeError("Static pair identity differs from measured E16 gradient pair")
        row = dict(measured_row) | static_row
        for key in ("crossfold", "self_a", "self_b"):
            field = f"gradient_cos_{key}"
            value = row[field]
            row[field] = float(value) if value else ""
        merged.append(row)
    by_id = {row["pair_id"]: row for row in merged}
    contrasts = {}
    for group in sorted({row["group"] for row in merged} - {"D"}):
        differences = []
        for row in merged:
            if row["group"] != "D" or row["matched_group"] != group:
                continue
            structural = by_id[row["matched_pair_id"]]["gradient_cos_crossfold"]
            control = row["gradient_cos_crossfold"]
            if structural != "" and control != "" and np.isfinite([structural, control]).all():
                differences.append(structural - control)
        if differences:
            contrasts[group] = dict(evaluable_pairs=len(differences), median=float(np.median(differences)),
                                    fraction_greater_than_control=float(np.mean(np.array(differences) > 0)))
    result = dict(stratified_matches_vs_D=contrasts, group_and_pooled_static_correlations=summarize(merged),
                  static_pairs_sha256=digest(path),
                  measured_gradient_pairs_sha256=digest(out / "native_e16_gradient_pairs.csv"))
    artifact = out / "native_e16_gradient_static.json"
    artifact.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pairs", type=Path)
    modes.add_argument("--static-pairs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap-documents", type=int, default=48)
    parser.add_argument("--min-documents", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pairs-per-structural-group", type=int, default=0)
    args = parser.parse_args()
    if args.static_pairs:
        compare_static(args.out, args.static_pairs)
        return
    torch.set_num_threads(2)
    if not 1 <= args.min_documents <= args.cap_documents or args.batch_size < 1 or args.pairs_per_structural_group < 0:
        parser.error("Expected positive valid support and batch size")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((TREE / "e16_tree_manifest.json").read_text())
    token_path = DATA / "EVAL_tokens.npy"
    if digest(token_path) != manifest["eval_tokens_sha256"]:
        raise RuntimeError("Frozen EVAL token fingerprint differed")
    tokens = np.load(token_path, mmap_mode="r")
    split_manifest = json.loads((DATA / "split.json").read_text())
    if tokens.shape != (1024 * SEQ + 1,) or split_manifest["eos_token"] != EOS:
        raise RuntimeError("Unexpected packed EVAL shape or source document delimiter")
    pairs = read_pairs(args.pairs)
    if not pairs or not {"group", "feature_a", "feature_b"}.issubset(pairs[0]):
        parser.error("Expected nonempty pair CSV with group, feature_a, feature_b")
    pairs = stratified_pairs(pairs, args.pairs_per_structural_group)
    documents, folds = document_split(tokens)
    choices = sample_positions(pairs, activation_positions(pairs), documents, folds, args.cap_documents)
    positions = np.unique(np.concatenate([value[0] for pair in choices for value in pair]))
    if not len(positions):
        raise RuntimeError("No exclusive selected EVAL events")
    print(f"{len(pairs)} pairs and {len(positions)} unique held-out targets", flush=True)
    gradients, losses, checks, n_sequences, direct_gradient_error = measure(tokens, positions, args.batch_size, manifest)
    agreement = cache_overlap(checks)
    if agreement["mean_positive_jaccard"] < 0.90:
        raise RuntimeError(f"Historical versus replayed E16 activation labels diverged: {agreement}")
    rows = pair_results(pairs, choices, positions, gradients, losses, args.min_documents)
    csv_path = args.out / "native_e16_gradient_pairs.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raw = args.out / "native_e16_gradient_events.npz"
    sampled = [np.searchsorted(positions, selected) for group in choices for selected, _ in group]
    indptr = np.r_[0, np.cumsum([len(group) for group in sampled])]
    np.savez_compressed(raw, positions=positions, documents=documents[positions], folds=folds[positions],
                        gradient=gradients, next_token_nll=losses,
                        pair_group_event_rows=np.concatenate(sampled), pair_group_indptr=indptr)
    result = dict(
        input_assets=INPUT_ASSETS, teacher=manifest["teacher"], token_sha256=digest(token_path),
        pair_file=str(args.pairs.resolve()), pair_file_sha256=digest(args.pairs), precision="native BF16 Qwen; FP32 CE",
        hook="model.layers.27.post_attention_layernorm output / final MLP input",
        target="observed next token, native frozen full-vocabulary cross entropy",
        fold="contiguous EVAL sequence halves excluding all rows touching a source document that crosses the fold boundary",
        sample="feature-positive other-feature-inactive based on cached frozen labels; uniformly sampled one event per source document, excluding EOS inputs",
        statistic="mean of cosine(A left, B right) and cosine(B left, A right); mean error gradient in each group is document-weighted",
        structural_pair_cap=args.pairs_per_structural_group,
        pair_sampling="seeded equal cap per structural class and each selected pair's own matched D control",
        support=dict(per_group_cap=args.cap_documents, minimum_in_each_of_four_groups=args.min_documents,
                     sequences=n_sequences, unique_events=len(positions), unique_documents=len(np.unique(documents[positions]))),
        cache_replay=agreement, direct_vs_pooled_gradient_max_abs=direct_gradient_error,
        event_index_layout="pair CSV order, groups A left, A right, B left, B right",
        observations=summarize(rows), seed=SEED, batch_size=args.batch_size,
        device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
        csv_sha256=digest(csv_path), events_sha256=digest(raw), script_sha256=digest(Path(__file__)),
    )
    (args.out / "native_e16_gradient_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
