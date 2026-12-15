"""Encode the held-out E16 arXiv panel at token resolution for pair comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from conditional_capacity_hifer_domains import E16, EXP, FEATURES, LABEL_ROOT, PREFIX, panel
from plot_narrow896_losses import sha256, verify


REFERENCE = EXP / "1129_narrow896_shared_fine/analysis_readout_hifer"
COUNTS = "hifer_arxiv_feature_counts.npz"


def encode_test(destination, threads):
    import torch
    from tokenizers import Tokenizer
    from e16_base import BASE, SAE, LAYER, MLPInputCaptured, load_teacher

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    entries, categories, input_sha = panel()
    lineage = json.loads(E16.read_text())["teacher"]
    verify(BASE / "model.safetensors", lineage["model_weights_sha256"])
    verify(BASE / "config.json", lineage["model_config_sha256"])
    verify(SAE, lineage["sae_sha256"])
    if LAYER != lineage["layer"]:
        raise ValueError("E16 hook layer disagrees with frozen manifest")
    manifest = json.loads((REFERENCE / "artifact_manifest.json").read_text())
    verify(REFERENCE / COUNTS, manifest["artifacts"][COUNTS])
    with np.load(REFERENCE / COUNTS) as source:
        if str(source["source_sha256"]) != input_sha or source["ids"].tolist() != [
            row["sample_id"] for row in entries
        ]:
            raise ValueError("Reference counts describe a different panel")
        reference_counts = source["counts"]
        reference_lengths = source["lengths"]

    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    token_ids = [
        encoding.ids[:PREFIX]
        for encoding in tokenizer.encode_batch([row["text"] for row in entries], add_special_tokens=False)
    ]
    model, sae = load_teacher(device="cpu")
    if sae.encoder.weight.dtype != torch.float32:
        raise ValueError("Expected frozen float32 E16 encoder")

    def capture(_module, args):
        raise MLPInputCaptured(args[0])

    handles = model.layers[LAYER].mlp.register_forward_pre_hook(capture)
    chunks, hidden_chunks = [], []
    document_labels, document_ids, lengths = [], [], []
    try:
        with torch.inference_mode():
            for start in range(0, len(entries), 8):
                records = entries[start:start + 8]
                if all(row["split"] != "test" for row in records):
                    continue
                batch = token_ids[start:start + 8]
                size = max(map(len, batch))
                batch_lengths = [len(row) for row in batch]
                ids = torch.tensor([row + [0] * (size - len(row)) for row in batch], dtype=torch.long)
                mask = torch.arange(size)[None, :] < torch.tensor(batch_lengths)[:, None]
                try:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        model(input_ids=ids, attention_mask=mask, use_cache=False)
                except MLPInputCaptured as result:
                    if result.activation.dtype != torch.bfloat16:
                        raise ValueError("Expected BF16 frozen teacher states")
                    activations = result.activation[mask].float()
                else:
                    raise RuntimeError("Expected E16 L27 pre-MLP activation")
                for offset, (row, doc) in enumerate(zip(records, activations.split(batch_lengths))):
                    if row["split"] != "test":
                        continue
                    values, indices = sae.encoder(doc).relu_().topk(32, dim=-1, sorted=False)
                    active = values > 0
                    count = np.bincount(indices[active].numpy(), minlength=FEATURES)
                    if len(doc) != reference_lengths[start + offset] or not np.array_equal(
                        count, reference_counts[start + offset]
                    ):
                        raise ValueError(f"Frozen per-document counts failed replay for {row['sample_id']}")
                    chunks.append(indices.masked_fill(~active, -1).numpy().astype(np.int16))
                    # Store BF16 values losslessly as 16-bit bit patterns.
                    hidden_chunks.append(doc.to(torch.bfloat16).view(torch.int16).numpy())
                    document_ids.append(row["sample_id"])
                    document_labels.append(categories.index(row["category"]))
                    lengths.append(len(doc))
                if len(chunks) % 64 == 0:
                    print(f"Verified held-out arXiv documents {len(chunks)}/512", flush=True)
    finally:
        handles.remove()
    if len(chunks) != 512:
        raise ValueError("Incomplete held-out arXiv panel")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination, feature_ids=np.concatenate(chunks),
        hidden_bfloat16_bits=np.concatenate(hidden_chunks), lengths=lengths, categories=categories,
        labels=document_labels, sample_ids=document_ids, source_sha256=input_sha,
        source_counts_sha256=manifest["artifacts"][COUNTS], e16_manifest_sha256=sha256(E16),
    )


def sparse_events(feature_ids, endpoints):
    active = feature_ids >= 0
    token_indices = np.broadcast_to(np.arange(len(feature_ids))[:, None], active.shape)[active]
    event_features = feature_ids[active]
    used_ids, compact_endpoints = np.unique(endpoints, return_inverse=True)
    compact_endpoints = compact_endpoints.reshape(endpoints.shape)
    compact_ids = np.full(FEATURES, -1, dtype=np.int32)
    compact_ids[used_ids] = np.arange(len(used_ids))
    feature_columns = compact_ids[event_features]
    used_events = feature_columns >= 0
    matrix = sparse.csc_matrix(
        (np.ones(np.count_nonzero(used_events), dtype=np.float32),
         (token_indices[used_events], feature_columns[used_events])),
        shape=(len(feature_ids), len(used_ids)),
    )
    return matrix, compact_endpoints


def pair_hits(matrix, compact_endpoints):
    left, right = compact_endpoints.T
    joint = np.empty(len(compact_endpoints), dtype=np.int32)
    for start in range(0, len(compact_endpoints), 2048):
        use = slice(start, start + 2048)
        joint[use] = np.asarray(matrix[:, left[use]].multiply(matrix[:, right[use]]).sum(axis=0)).ravel()
    return joint


def support_and_geometry(feature_ids, hidden, endpoints):
    matrix, compact_endpoints = sparse_events(feature_ids, endpoints)
    feature_counts = np.asarray(matrix.sum(axis=0)).ravel().astype(np.int32)
    conditional = (matrix.T @ hidden) / np.maximum(feature_counts, 1).astype(np.float32)[:, None]
    supported = (feature_counts[compact_endpoints] > 0).all(axis=1)
    left, right = compact_endpoints.T
    joint = pair_hits(matrix, compact_endpoints)
    uncentered = pair_cosine(conditional, left, right, supported)
    centered = pair_cosine(conditional - hidden.mean(axis=0), left, right, supported)
    return feature_counts[compact_endpoints], joint, uncentered, centered


def pair_cosine(means, left, right, supported):
    norms = np.linalg.norm(means, axis=1)
    denominator = norms[left] * norms[right]
    supported = supported & (denominator > 0)
    scores = np.full(len(left), np.nan, dtype=np.float32)
    for start in range(0, len(left), 2048):
        use = slice(start, start + 2048)
        numerators = np.einsum("ij,ij->i", means[left[use]], means[right[use]])
        np.divide(numerators, denominator[use], out=scores[use], where=supported[use])
    return np.clip(scores, -1, 1)


def write_csv(path, rows):
    with path.open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flag_column(rows, name):
    values = [row[name].lower() for row in rows]
    if any(value not in {"true", "false", "0", "1"} for value in values):
        raise ValueError(f"Unexpected flag values in {name}")
    return np.asarray([value in {"true", "1"} for value in values])


def arxiv_panels(cache, endpoints):
    with np.load(cache) as data:
        feature_ids = data["feature_ids"]
        hidden = (data["hidden_bfloat16_bits"].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        labels, lengths, categories = data["labels"], data["lengths"], data["categories"]
    if len(feature_ids) != lengths.sum() or len(hidden) != len(feature_ids):
        raise ValueError("ArXiv activation and hidden-state lengths differ")
    panels = [("arxiv_all_test", np.ones(len(labels), dtype=bool))]
    panels.extend((str(category), labels == i) for i, category in enumerate(categories))
    label_contract = json.loads((LABEL_ROOT / "analysis_contract.json").read_text())
    fields = np.array([label_contract["domains"][category] for category in categories])
    panels.extend((field, fields[labels] == field) for field in sorted(set(fields)))
    for domain, documents in panels:
        tokens = np.repeat(documents, lengths)
        measurements = support_and_geometry(feature_ids[tokens], hidden[tokens], endpoints)
        yield domain, int(documents.sum()), int(tokens.sum()), measurements


def dclm_panels(cache, endpoints):
    from conditional_capacity_e16 import data

    with np.load(cache) as source:
        labels = source["labels"]
        names = source["domains"]
        num_domains = len(names)
        documents, tokens = source["document_counts"], source["token_counts"]
        expected_counts = source["counts"][:, endpoints]
        means = source["means"]
        panel_means = source["panel_means"]
    total_joints = np.zeros((num_domains, len(endpoints)), dtype=np.int64)
    endpoint_counts = np.zeros_like(expected_counts)
    start = 0
    for shard in range(32):
        ids, vals = data("EVAL", shard)
        local_labels = labels[start:start + len(ids)]
        start += len(ids)
        for i in np.unique(local_labels[local_labels >= 0]):
            subset = local_labels == i
            matrix, compact_endpoints = sparse_events(np.where(vals[subset] > 0, ids[subset], -1), endpoints)
            total_joints[i] += pair_hits(matrix, compact_endpoints)
            endpoint_counts[i] += np.asarray(matrix.sum(axis=0)).ravel().astype(np.int64)[compact_endpoints]
    if start != len(labels):
        raise ValueError("DCLM replay covered different positions")
    np.testing.assert_array_equal(endpoint_counts, expected_counts)
    for i, name in enumerate(names):
        count = endpoint_counts[i]
        supported = (count > 0).all(axis=1)
        left, right = endpoints.T
        uncentered = pair_cosine(means[i], left, right, supported)
        centered = pair_cosine(means[i] - panel_means[i], left, right, supported)
        yield name, int(documents[i]), int(tokens[i]), (count, total_joints[i], uncentered, centered)


def summarize(cache, pairs_file, output, geometry, corpus):
    with pairs_file.open(newline="") as source:
        pairs = list(csv.DictReader(source))
    if not pairs:
        raise ValueError("Pair geometry input is empty")
    endpoints = np.asarray([(int(row["feature_a"]), int(row["feature_b"])) for row in pairs])
    groups = np.asarray([row["group"] for row in pairs])
    group_names = list(dict.fromkeys(groups))
    thresholds = geometry["read_high_thresholds"]
    frequency = np.asarray([(int(row["count_a"]), int(row["count_b"])) for row in pairs])
    frequency_limits = geometry["selection"]["high_low_cutoffs"]
    rare_limit = frequency_limits["rare_max_hits"]
    common_limit = frequency_limits["common_min_hits"]
    high_low = (frequency.min(axis=1) <= rare_limit) & (frequency.max(axis=1) >= common_limit)
    group_masks = [(g, "all", groups == g) for g in group_names]
    group_masks += [(g, "high_low", (groups == g) & high_low) for g in group_names]
    decoder = np.asarray([float(row["decoder_cosine"]) for row in pairs])
    write_positive = flag_column(pairs, "write_positive")
    write_negative = flag_column(pairs, "write_negative")
    write_near_zero = flag_column(pairs, "write_near_zero")

    rows, details = [], []
    panels = arxiv_panels(cache, endpoints) if corpus == "arxiv" else dclm_panels(cache, endpoints)
    for domain, num_documents, num_tokens, measurements in panels:
        count, joint, uncentered, centered = measurements
        supported = np.isfinite(uncentered)
        for i, pair in enumerate(pairs):
            details.append(dict(
                domain=domain, pair_id=pair["pair_id"], group=pair["group"],
                feature_a=endpoints[i, 0], feature_b=endpoints[i, 1],
                region_tokens=num_tokens, active_a=count[i, 0], active_b=count[i, 1],
                joint_positive=joint[i],
                p_b_given_a=joint[i] / count[i, 0] if count[i, 0] else None,
                p_a_given_b=joint[i] / count[i, 1] if count[i, 1] else None,
                read_context_cos=float(uncentered[i]) if supported[i] else None,
                read_centered_context_cos=float(centered[i]) if np.isfinite(centered[i]) else None,
            ))
        for minimum in (1, 5, 10):
            support = count.min(axis=1) >= minimum
            for variant, score, fixed_cutoff in (
                ("context", uncentered, thresholds["context_cosine"]),
                ("centered_context", centered, thresholds["context_centered_cosine"]),
                ("decoder", decoder, thresholds["decoder_cosine"]),
            ):
                valid = support & np.isfinite(score)
                ref_mask = valid & (groups == "D")
                reference_count = int(ref_mask.sum())
                local_cutoff = float(np.quantile(score[ref_mask], .95)) if reference_count >= 20 else None
                for cutoff_source, cutoff in (("DCLM_reference", fixed_cutoff), ("local_reference", local_cutoff)):
                    high = score >= cutoff if cutoff is not None else None
                    for group, frequency_stratum, group_mask in group_masks:
                        eligible = group_mask & valid
                        denominator = int(eligible.sum())
                        result = dict(
                            domain=domain, documents=num_documents, tokens=num_tokens,
                            group=group, frequency_stratum=frequency_stratum,
                            min_events_per_endpoint=minimum, read_variant=variant,
                            cutoff_source=cutoff_source, read_cutoff=cutoff,
                            local_reference_pairs=reference_count, original_pairs=int(group_mask.sum()),
                            supported_pairs=denominator, supported_with_joint_ge1=int((eligible & (joint >= 1)).sum()),
                        )
                        for label, write in (("positive", write_positive), ("negative", write_negative), ("near_zero", write_near_zero)):
                            numerator = int((eligible & high & write).sum()) if high is not None else None
                            result[f"high_read_{label}_n"] = numerator
                            result[f"high_read_{label}_share"] = (
                                numerator / denominator if numerator is not None and denominator else None
                            )
                        result["high_read_n"] = int((eligible & high).sum()) if high is not None else None
                        for label, write in (("positive", write_positive), ("negative", write_negative)):
                            numerator = int((eligible & ~high & write).sum()) if high is not None else None
                            result[f"low_read_{label}_n"] = numerator
                            result[f"low_read_{label}_share"] = (
                                numerator / denominator if numerator is not None and denominator else None
                            )
                        for label, qualifier in (
                            ("write_near_zero", write_near_zero),
                            ("both_cosines_near_zero", write_near_zero & (np.abs(score) <= .05)),
                        ):
                            numerator = int((eligible & qualifier).sum())
                            result[f"{label}_n"] = numerator
                            result[f"{label}_share"] = numerator / denominator if denominator else None
                        rows.append(result)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / f"{corpus}_pair_support.csv", details)
    write_csv(output / f"{corpus}_pair_regions.csv", rows)
    scope = {
        "pair_source": str(pairs_file),
        "pair_source_sha256": sha256(pairs_file),
        "domain_context_cache": str(cache),
        "domain_context_cache_sha256": sha256(cache),
        "phase": (
            "512 held-out source records, eight topics and four source-defined broad domains" if corpus == "arxiv"
            else "DCLM EVAL original packed context, 1870 verified source records, four site-label categories"
        ),
        "predicate": "Fixed DCLM pair membership; positive Top32 support counted per endpoint on each slice.",
        "geometry": "Average each endpoint's unweighted frozen L27 pre-MLP hidden states over its positive tokens; measure cosine. Centered sensitivity subtracts mean over all scored tokens on that slice. Write geometry is the frozen DCLM run's E16 decoder-to-vocabulary proxy.",
        "cutoffs": "Use DCLM matched-reference p95 or local matched-reference p95. Local cutoff is reported only with at least 20 eligible matched controls. Near zero uses absolute cosine <= 0.05.",
        "denominator": "Within a domain and fixed group, pairs with both positive endpoint supports meeting the minimum and finite read cosine; same-token joint support is tabulated separately.",
        "high_low": frequency_limits,
    }
    if corpus == "arxiv":
        scope["paper_identity"] = "Source record IDs are unique and split-disjoint; paper IDs unavailable."
    else:
        scope["record_scope"] = "Only mapped content tokens; EOS and unmapped original packed positions omitted from site subset denominators."
    (output / f"{corpus}_pair_scope.json").write_text(json.dumps(scope, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    encode = sub.add_parser("encode-test")
    encode.add_argument("--output", required=True, type=Path)
    encode.add_argument("--threads", type=int, default=4)
    report = sub.add_parser("summarize")
    report.add_argument("--cache", type=Path, required=True)
    report.add_argument("--pairs", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--geometry-summary", required=True, type=Path)
    report.add_argument("--corpus", choices=("arxiv", "dclm"), default="arxiv")
    args = parser.parse_args()
    if args.mode == "encode-test":
        encode_test(args.output, args.threads)
    else:
        geometry = json.loads(args.geometry_summary.read_text())
        if sha256(args.pairs) != geometry["artifact_sha256"]["pairs.csv"]:
            raise ValueError("Pair file and geometry summary have different provenance")
        summarize(args.cache, args.pairs, args.output, geometry, args.corpus)


if __name__ == "__main__":
    main()
