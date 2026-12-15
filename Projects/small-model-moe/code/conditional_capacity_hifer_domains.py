"""Measure HIFER E16 graph-depth specificity on held-out arXiv records."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse


EXP = Path("/data/250010109/MoE_Router/experiments")
LABEL_ROOT = EXP / "20260925_sae_domain_activation"
PANEL = LABEL_ROOT / "selected.jsonl"
E16 = EXP / "1113_hd4/e16_tree/e16_tree_manifest.json"
TREE = EXP / "1123_hifer_pretrain/tree/tree.npz"
PREFIX = 96
FEATURES = 30_000
SEED = 291129
MIN_FIT_DOCS = 8


def panel():
    from plot_narrow896_losses import sha256

    input_sha = json.loads((LABEL_ROOT / "analysis_contract.json").read_text())["selected_sha256"]
    assert sha256(PANEL) == input_sha
    entries = [json.loads(line) for line in PANEL.read_text().splitlines()]
    categories = sorted({row["category"] for row in entries})
    assert len(categories) == 8 and Counter((row["split"], row["category"]) for row in entries) == {
        (split, category): 64 for split in ("fit", "test") for category in categories
    }
    assert len({row["source_group_id"] for row in entries}) == len(entries)
    assert len({row["text"] for row in entries}) == len(entries)
    return entries, categories, input_sha


def encode(out, threads):
    import torch
    from tokenizers import Tokenizer
    from e16_base import BASE, SAE, LAYER, MLPInputCaptured, load_teacher
    from plot_narrow896_losses import verify

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    entries, categories, input_sha = panel()
    lineage = json.loads(E16.read_text())["teacher"]
    verify(BASE / "model.safetensors", lineage["model_weights_sha256"])
    verify(BASE / "config.json", lineage["model_config_sha256"])
    verify(SAE, lineage["sae_sha256"])
    assert LAYER == lineage["layer"]
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    token_ids = [record.ids[:PREFIX] for record in tokenizer.encode_batch([r["text"] for r in entries], add_special_tokens=False)]
    lengths = np.array([len(row) for row in token_ids])
    assert (lengths > 0).all()
    model, sae = load_teacher(device="cpu")
    model.eval()
    assert sae.encoder.weight.dtype == torch.float32

    def capture(_module, args):
        raise MLPInputCaptured(args[0])

    hook = model.layers[LAYER].mlp.register_forward_pre_hook(capture)
    counts = []
    try:
        with torch.inference_mode():
            for start in range(0, len(entries), 8):
                batch = token_ids[start:start + 8]
                size = max(map(len, batch))
                ids = torch.tensor([row + [0] * (size - len(row)) for row in batch], dtype=torch.long)
                mask = torch.arange(size)[None, :] < torch.from_numpy(lengths[start:start + len(batch)])[:, None]
                try:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        model(input_ids=ids, attention_mask=mask, use_cache=False)
                except MLPInputCaptured as result:
                    activations = result.activation[mask].float()
                else:
                    raise RuntimeError("Expected L27 pre-MLP activation")
                for doc in activations.split([len(row) for row in batch]):
                    values, features = sae.encoder(doc).relu_().topk(32, dim=-1, sorted=False)
                    counts.append(np.bincount(features[values > 0].numpy(), minlength=FEATURES).astype(np.int16))
                if len(counts) % 128 == 0:
                    print(f"E16 labeled documents encoded: {len(counts)}/{len(entries)}", flush=True)
    finally:
        hook.remove()
    np.savez_compressed(out / "hifer_arxiv_feature_counts.npz", counts=np.array(counts), lengths=lengths,
                        ids=[row["sample_id"] for row in entries], categories=categories,
                        labels=[categories.index(row["category"]) for row in entries],
                        split=[row["split"] for row in entries], source_sha256=input_sha)
    print("E16 labeled document counts saved", flush=True)


def strata(x, bins):
    return np.searchsorted(np.quantile(x, np.linspace(0, 1, bins + 1))[1:-1], x, side="right")


def profiles(matrix, labels, multiplicities=None):
    identity = np.eye(8)[labels]
    if multiplicities is not None:
        identity = identity * multiplicities[:, None]
    return (matrix.T @ (identity / identity.sum(axis=0))).T


def purity(fit_profile, test_profile):
    dominant = fit_profile.argmax(axis=0)
    i = np.arange(fit_profile.shape[1])
    total = test_profile.sum(axis=0)
    score = np.divide(test_profile[dominant, i], total, where=total > 0, out=np.zeros_like(total))
    # A feature with no activity in that test draw contributes chance; avoid a moving feature denominator.
    score[total == 0] = 1 / 8
    return score, dominant, total


def summarize(out):
    from plot_narrow896_losses import sha256, verify

    rng = np.random.default_rng(SEED)
    entries, categories, origin = panel()
    with np.load(out / "hifer_arxiv_feature_counts.npz") as source:
        assert str(source["source_sha256"]) == origin
        assert source["ids"].tolist() == [row["sample_id"] for row in entries]
        counts, lengths, labels, split = (source[key] for key in ("counts", "lengths", "labels", "split"))
    tree_summary = json.loads(TREE.with_name("tree-summary.json").read_text())
    verify(TREE, tree_summary["tree_sha256"])
    with np.load(TREE) as tree:
        depth, train_support = tree["depth"], tree["fit_count"]
    edges = np.loadtxt(TREE.with_name("feature-edges.csv"), delimiter=",", skiprows=1, usecols=(0, 1), dtype=int)
    depth[~np.isin(np.arange(FEATURES), np.unique(edges))] = -1

    tr, te = split == "fit", split == "test"
    documentary_support = (counts[tr] > 0).sum(0)
    eligible = documentary_support >= MIN_FIT_DOCS
    matrix = sparse.csr_matrix(counts[:, eligible] / lengths[:, None])
    fit, test = matrix[tr], matrix[te]
    tr_label, te_label = labels[tr], labels[te]
    fit_profile, te_profile = profiles(fit, tr_label), profiles(test, te_label)
    observed, preferred_domain, total = purity(fit_profile, te_profile)
    groups = depth[eligible]
    rows = list(range(-1, 5))
    group_masks = [groups == row for row in rows]
    assert all(mask.any() for mask in group_masks)
    topic_groups = {(category, row): (preferred_domain == category) & mask
                    for category in range(8) for row, mask in zip(rows, group_masks)}
    topic_boot = {key: np.empty(1000) for key, mask in topic_groups.items() if mask.any()}

    # Preserve every document's feature vector, label counts, and each feature's global positive support.
    label_null = np.empty((128, len(rows)))
    for i in range(len(label_null)):
        control, _, _ = purity(profiles(fit, rng.permutation(tr_label)), profiles(test, rng.permutation(te_label)))
        label_null[i] = [control[mask].mean() for mask in group_masks]

    # Shuffle depth across features matched on independent DCLM fit frequency and arXiv fit document support.
    match_id = 8 * strata(train_support[eligible], 8) + strata(documentary_support[eligible], 8)
    match_sets = [np.flatnonzero(match_id == j) for j in np.unique(match_id)]
    depth_null = np.empty((1000, len(rows)))
    for i in range(len(depth_null)):
        alternate = groups.copy()
        for indices in match_sets:
            alternate[indices] = rng.permutation(alternate[indices])
        depth_null[i] = [observed[alternate == row].mean() for row in rows]

    # Resample independent source records within each held-out category, preserving label balance.
    draws = np.zeros((1000, len(te_label)), dtype=np.int16)
    for category in range(8):
        where = np.flatnonzero(te_label == category)
        draws[:, where] = rng.multinomial(len(where), np.ones(len(where)) / len(where), size=len(draws))
    boot = np.empty((len(draws), len(rows)))
    for k, draw in enumerate(draws):
        result, _, _ = purity(fit_profile, profiles(test, te_label, draw))
        boot[k] = [result[mask].mean() for mask in group_masks]
        for key, samples in topic_boot.items():
            samples[k] = result[topic_groups[key]].mean()

    topic_rows = []
    for (category, depth), mask in topic_groups.items():
        fields = {"arxiv_topic": categories[category], "depth": depth,
                  "original_level": 5 - depth if depth >= 0 else None, "eligible_fit_nodes": int(mask.sum()),
                  "positive_test_nodes": int(np.count_nonzero(total[mask])), "test_records_for_topic": 64}
        if mask.any():
            low, high = np.quantile(topic_boot[category, depth], [.025, .975])
            fields.update(test_purity=float(observed[mask].mean()), ci_low=float(low), ci_high=float(high))
        else:
            fields.update(test_purity=None, ci_low=None, ci_high=None)
        topic_rows.append(fields)
    with (out / "hifer_arxiv_purity_by_topic.csv").open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(topic_rows[0]))
        writer.writeheader()
        writer.writerows(topic_rows)

    feature_count = np.flatnonzero(eligible)
    np.savez_compressed(out / "hifer_arxiv_feature_purity.npz",
                        feature=feature_count, source_train_support=train_support[eligible],
                        domain_fit_doc_support=documentary_support[eligible], depth=groups,
                        test_purity=observed, fit_dominant_domain=preferred_domain,
                        test_prevalence_sum=total, bootstrap=boot, labels_null=label_null, depth_null=depth_null)
    levels = []
    for i, row in enumerate(rows):
        mask = group_masks[i]
        depth_controls = depth_null[:, i]
        labels_controls = label_null[:, i]
        value = observed[mask].mean()
        levels.append(dict(depth=row, original_level=5 - row if row >= 0 else None, all_nodes=int(np.count_nonzero(depth == row)),
                           eligible_fit_nodes=int(mask.sum()), positive_test_nodes=int(np.count_nonzero(total[mask])),
                           fit_doc_support_median=float(np.median(documentary_support[eligible][mask])),
                           test_purity=float(value), test_ci=np.quantile(boot[:, i], [.025, .975]).tolist(),
                           shuffled_domain_labels=float(labels_controls.mean()), shuffled_domain_ci=np.quantile(labels_controls, [.025, .975]).tolist(),
                           matched_shuffled_depth=float(depth_controls.mean()), matched_shuffled_depth_ci=np.quantile(depth_controls, [.025, .975]).tolist(),
                           matched_excess=float(value - depth_controls.mean())))
    measured = dict(source_panel=str(PANEL), source_panel_sha256=origin, prefix_cap=PREFIX, categories=categories,
                    documents_per_category_per_split=64, paper_identity="source record IDs verified disjoint; paper IDs unavailable",
                    scored_tokens={name: int(lengths[split == name].sum()) for name in ("fit", "test")},
                    e16_teacher=json.loads(E16.read_text())["teacher"], graph_sha256=sha256(TREE), minimum_fit_documents=MIN_FIT_DOCS,
                    purity="Dominant category maximizes mean per-document positive event fraction on fit; on test measure its share of eight equal-category mean firing rates. Equal weight per fixed eligible feature; 1/8 if no test support in a draw.",
                    null_label="128 independent fit/test label permutations preserving class counts and the document-feature matrix; refit preferred category each draw",
                    null_depth="1000 depth permutations within joint 8x8 strata of HIFER train fit frequency and labeled fit document support; preserves level sizes and support strata",
                    bootstraps="1000 test document resamples, stratified by eight category labels; fitted domains and eligible features fixed",
                    levels=levels)
    (out / "hifer_arxiv_purity.json").write_text(json.dumps(measured, indent=2) + "\n")
    print(json.dumps(levels, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        encode(args.out, args.threads)
    summarize(args.out)


if __name__ == "__main__":
    main()
