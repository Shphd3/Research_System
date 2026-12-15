"""Apply the frozen HIFER E16 DAG to held-out activations and matched student loss."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from conditional_capacity_e16 import DATA, DICTIONARY, EXP, SEQ, SEQS_PER_SHARD, TREE, data
from plot_narrow896_losses import CANDIDATE_RUN, load_position_losses, sha256, verify


HIFER = EXP / "1123_hifer_pretrain"
GROUP_COUNT = 6
FOLDS = 8
EOS = 151645
SEED = 112953
N = 1024 * SEQ


def count_by_group(ids, vals, depth):
    layers = depth[ids] + 1
    active = vals > 0
    count = np.stack([(active & (layers == i)).sum(axis=1) for i in range(GROUP_COUNT)], axis=1).astype(np.uint8)
    energy = np.bincount(layers[active], weights=np.square(vals[active].astype(np.float64)), minlength=GROUP_COUNT)
    np.testing.assert_array_equal(count.sum(axis=1), active.sum(axis=1))
    return count, energy


def hierarchy():
    tree = HIFER / "tree/tree.npz"
    meta = json.loads(tree.with_name("tree-summary.json").read_text())
    verify(tree, meta["tree_sha256"])
    edge_file = tree.with_name("feature-edges.csv")
    with edge_file.open() as source:
        edges = list(csv.DictReader(source))
    children = np.array([int(row["composite"]) for row in edges])
    parents = np.array([int(row["constituent"]) for row in edges])
    with np.load(tree) as src:
        depth, fitted_count = src["depth"], src["fit_count"]
    depth[~np.isin(np.arange(DICTIONARY), np.unique(np.r_[children, parents]))] = -1
    for row, child, parent in zip(edges, children, parents):
        assert depth[child] > depth[parent]
        assert fitted_count[child] == int(row["composite_fit_hits"])
        assert fitted_count[parent] == int(row["constituent_fit_hits"])
    assert len(edges) == meta["reduced_edges"] and int(depth.max()) == meta["max_graph_depth"]
    original = json.loads((HIFER / "analysis/full-feature-hierarchy/counts.json").read_text())
    for level in original["levels_bottom_to_top"]:
        assert int(np.count_nonzero(depth == 5 - level["level"])) == level["nodes"]
    assert int(np.count_nonzero(depth < 0)) == original["unlinked"]
    identity = {"tree": str(tree), "tree_sha256": meta["tree_sha256"], "feature_edges_sha256": sha256(edge_file),
                "fitted_graph": meta, "original_drawing_counts": original}
    return depth, fitted_count, children, parents, identity


def validate_shards(split, depth, children, parents, graph_manifest, out):
    token_source = DATA / f"{split}_tokens.npy"
    verify(token_source, graph_manifest[f"{split.lower()}_tokens_sha256"])
    source_tokens = np.load(token_source, mmap_mode="r")
    assert len(source_tokens) == N + 1
    document_end = np.flatnonzero(source_tokens[:N] == EOS)
    doc_index = np.searchsorted(document_end, np.arange(N))
    lengths = np.bincount(doc_index)
    doc_fold = np.random.default_rng(SEED).permutation(len(lengths)) % FOLDS
    token_fold = doc_fold[doc_index]
    fold_tokens = np.bincount(token_fold, minlength=FOLDS)
    document_fold_indicator = np.eye(FOLDS, dtype=np.int64)[doc_fold]

    shard_len = SEQS_PER_SHARD * SEQ
    feature_events = np.zeros(DICTIONARY, dtype=np.int64)
    counts = np.empty((N, GROUP_COUNT), dtype=np.uint8)
    energy = np.zeros(GROUP_COUNT)
    doc_events = None
    edge_observed_fold = np.zeros((len(children), FOLDS), dtype=np.int64)
    for shard in range(32):
        ids, vals = data(split, shard)
        start = shard * shard_len
        stop = start + shard_len
        count, energy_shard = count_by_group(ids, vals, depth)
        counts[start:stop] = count
        energy += energy_shard
        positions, slots = np.nonzero(vals > 0)
        features = ids[positions, slots]
        feature_events += np.bincount(features, minlength=DICTIONARY)
        active = sparse.csc_matrix((np.ones(len(positions), dtype=np.int32), (positions, features)),
                                   shape=(shard_len, DICTIONARY))
        assert active.nnz == len(positions)
        by_document = sparse.csc_matrix((np.ones(len(positions), dtype=np.int32),
                                        (doc_index[start + positions], features)),
                                       shape=(len(lengths), DICTIONARY))
        doc_events = by_document if doc_events is None else doc_events + by_document
        fold = np.eye(FOLDS, dtype=np.int32)[token_fold[start:stop]]
        for i in range(0, len(children), 1024):
            dest = slice(i, i + 1024)
            joint = active[:, children[dest]].multiply(active[:, parents[dest]])
            edge_observed_fold[dest] += joint.T @ fold
        if (shard + 1) % 8 == 0:
            print(f"{split}: {shard + 1}/32 E16 shards", flush=True)
    assert np.array_equal(np.asarray(doc_events.sum(0)).ravel(), feature_events)
    feat_by_fold = doc_events.T @ document_fold_indicator
    edge_null_fold = np.empty_like(edge_observed_fold, dtype=np.float64)
    reciprocal_doc_weight = document_fold_indicator / lengths[:, None]
    for i in range(0, len(children), 1024):
        dest = slice(i, i + 1024)
        joint = doc_events[:, children[dest]].astype(np.float64).multiply(doc_events[:, parents[dest]])
        edge_null_fold[dest] = joint.T @ reciprocal_doc_weight

    by_document_sum = np.stack([np.bincount(doc_index, weights=counts[:, i]) for i in range(GROUP_COUNT)], axis=1)
    present = counts[:, 1:] > 0
    presence_by_document = np.stack([np.bincount(doc_index, weights=present[:, i]) for i in range(GROUP_COUNT - 1)], axis=1)
    independent_all = float(np.average(np.prod(presence_by_document / lengths[:, None], axis=1), weights=lengths))
    cross_present = present.astype(np.float64)
    observed_overlap = cross_present.T @ cross_present / N
    independent_overlap = (presence_by_document.T @ (presence_by_document / lengths[:, None])) / N
    np.fill_diagonal(independent_overlap, np.nan)
    means = counts.mean(0)
    observed_cov = np.cov(counts, rowvar=False, ddof=0)
    expected_cov = by_document_sum.T @ (by_document_sum / lengths[:, None]) / N - np.outer(means, means)

    histograms = []
    for i, d in enumerate(range(-1, 5)):
        dist = np.bincount(counts[:, i], minlength=33)
        nodes = depth == d
        events = int(dist @ np.arange(33))
        assert events == feature_events[nodes].sum()
        histograms.append({"depth": d, "original_level": 5 - d if d >= 0 else None, "graph_nodes": int(nodes.sum()),
                           "features_with_positive_support": int(np.count_nonzero(feature_events[nodes])),
                           "activation_events": events, "event_fraction": events / feature_events.sum(),
                           "energy_fraction": float(energy[i] / energy.sum()), "mean_count": float(means[i]),
                           "p0": float(dist[0] / N), "p1": float(dist[1] / N), "p2_or_more": float(dist[2:].sum() / N),
                           "histogram_0_to_32": dist.tolist(),
                           "active_tokens_with_level": int(N - dist[0])})
    cs, ps = feat_by_fold[children], feat_by_fold[parents]
    edge_values = {"child": children, "parent": parents, "child_fold_hits": cs, "parent_fold_hits": ps,
                   "observed_fold_joint": edge_observed_fold, "within_document_independence_expected_fold_joint": edge_null_fold,
                   "tokens_by_fold": fold_tokens}
    summary = {"token_source": str(token_source), "sequences": 1024, "tokens": N,
               "document_blocks_including_terminal_fragment": len(lengths),
               "document_fold_sizes_tokens": fold_tokens.tolist(),
               "active_features": int(np.count_nonzero(feature_events)), "total_positive_events": int(feature_events.sum()),
               "any_linked": float(present.any(1).mean()), "all_five_levels": float(present.all(1).mean()),
               "all_five_levels_independent_within_document": independent_all,
               "levels": histograms,
               "observed_level_presence_joint_depths_0_to_4": observed_overlap.tolist(),
               "marginal_preserving_within_doc_expected_joint_depths_0_to_4":
                   [[None if i == j else float(v) for j, v in enumerate(row)] for i, row in enumerate(independent_overlap)],
               "count_covariance_iso_then_depth0_to4": observed_cov.tolist(),
               "count_covariance_independent_within_document_off_diagonal":
                   [[None if i == j else float(v) for j, v in enumerate(row)] for i, row in enumerate(expected_cov)]}
    np.savez_compressed(out / f"hifer_{split.lower()}_position_level_counts.npz",
                        counts_iso_then_depth0_to4=counts.reshape(1024, SEQ, GROUP_COUNT),
                        feature_positive_hits=feature_events, **edge_values)
    return summary, edge_values, counts.reshape(1024, SEQ, GROUP_COUNT), feature_events


def relation_summary(values, depth):
    c, p = values["child_fold_hits"], values["parent_fold_hits"]
    joint = values["observed_fold_joint"]
    null = values["within_document_independence_expected_fold_joint"]
    n = values["tokens_by_fold"][None]
    support = c >= 16
    condition = (joint >= .55 * c) & (joint <= .5 * p) & (p >= 2 * c)
    relative_lift = (joint * n >= 2. * c * p) & (joint > 0)
    folds_evaluable, folds_reproduced = support.sum(axis=1), (support & condition).sum(axis=1)
    total_c, total_p, total_joint, total_null = (v.sum(1) for v in (c, p, joint, null))
    full_eligible = total_c >= 16
    full_reproduced = full_eligible & (total_joint >= .55 * total_c) & (total_joint <= .5 * total_p) & (total_p >= 2 * total_c)
    total_source_depth = depth[values["child"]]
    result = {}
    for name, mask in (("all_edges", np.ones(len(c), dtype=bool)),
                       *((f"child_depth_{d}", total_source_depth == d) for d in range(1, 5))):
        eligible = mask & full_eligible
        several = mask & (folds_evaluable >= 4)
        result[name] = dict(edges=int(mask.sum()), evaluable_edges=int(eligible.sum()),
                            reproduced_edges=int((mask & full_reproduced).sum()),
                            reproduced_with_global_lift_ge_2=int((mask & full_reproduced &
                                (total_joint * n.sum() >= 2. * total_c * total_p)).sum()),
                            real_joint=int(total_joint[eligible].sum()), expected_within_doc_joint=float(total_null[eligible].sum()),
                            pooled_observed_p_parent_given_child=float(total_joint[eligible].sum() / total_c[eligible].sum()),
                            pooled_doc_marginal_null_p_parent_given_child=float(total_null[eligible].sum() / total_c[eligible].sum()),
                            evaluable_in_minimum_four_disjoint_document_folds=int(several.sum()),
                            replicated_in_at_least_three_quarters_of_evaluable_folds=int((several & (
                                4 * folds_reproduced >= 3 * folds_evaluable)).sum()),
                            fold_level_test_rows=int(support[mask].sum()),
                            fold_level_reproduced_rows=int((support & condition)[mask].sum()),
                            fold_level_reproduced_rows_with_population_lift_ge_2=int((support & condition & relative_lift)[mask].sum()))
    return result


def native_losses(counts, out):
    draws = np.random.default_rng(SEED).multinomial(1024, np.ones(1024) / 1024, size=4000)
    denominators = counts.sum(axis=1, dtype=np.int64)
    totals = denominators.sum(axis=0)
    boot_denominators = draws @ denominators.astype(np.float64)
    records, sources = [], []
    for path in sorted(CANDIDATE_RUN.glob("eval_*.json")):
        receipt = json.loads(path.read_text())
        paired = receipt["paired_a0"]
        if paired["status"] != "PAIRED":
            continue
        a0 = load_position_losses(Path(paired["position_file"]), paired["position_sha256"])
        narrow = load_position_losses(Path(receipt["position_file"]), receipt["position_sha256"])
        expected = json.loads((TREE / "e16_tree_manifest.json").read_text())["eval_tokens_sha256"]
        assert receipt["eval_token_sha256"] == expected
        a0_weighted = np.einsum("ij,ijk->ik", a0, counts, dtype=np.float64)
        narrow_weighted = np.einsum("ij,ijk->ik", narrow, counts, dtype=np.float64)
        deltas = narrow_weighted - a0_weighted
        intervals = np.quantile((draws @ deltas) / boot_denominators, [.025, .975], axis=0)
        for i, depth in enumerate(range(-1, 5)):
            records.append({"effective_tokens": receipt["tokens"], "depth": depth,
                            "original_level": 5 - depth if depth >= 0 else None, "activation_events": int(totals[i]),
                            "scoreable_sequences": int(np.count_nonzero(denominators[:, i])),
                            "a0_nll": float(a0_weighted[:, i].sum() / totals[i]),
                            "narrow896_nll": float(narrow_weighted[:, i].sum() / totals[i]),
                            "delta_nll": float(deltas[:, i].sum() / totals[i]), "ci_low": float(intervals[0, i]),
                            "ci_high": float(intervals[1, i])})
        sources.append({"matched_token_milestone": receipt["tokens"], "a0_positions": paired["position_file"],
                        "a0_sha256": paired["position_sha256"], "narrow896_positions": receipt["position_file"],
                        "narrow896_sha256": receipt["position_sha256"]})
    with (out / "hifer_native_nll_by_level.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return records, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    depth, fit, children, parents, identity = hierarchy()
    graph_manifest = json.loads((TREE / "e16_tree_manifest.json").read_text())
    report = {"graph": identity, "dictionary": graph_manifest["teacher"],
              "positive_only": True, "depth_definition": "Longest composite-to-constituent path; depth 0 base constituent, original level 5. Degree-zero nodes are isolated.",
              "marginal_null": "independent position alignment within each actual EVAL/DEV EOS-delimited document block; preserves every feature's per-document counts and every depth's per-document count distribution in expectation calculation",
              "replication_definition": "child has at least 16 positive hits in a doc fold, >=.55 P(parent|child), <=.50 P(child|parent), and parent frequency >= 2x child. Lift>=2 reported separately.",
              "nll_definition": "mean per-position native NLL weighted by count of positive E16 activation events at depth; every event has one graph depth, a prediction position can enter multiple depths.",
              "nll_bootstrap": "4,000 paired whole-EVAL-sequence resamples; pointwise 95% intervals"}
    feature_support = {"graph_fit": fit}
    for split in ("EVAL", "DEV"):
        coverage, values, counts, support = validate_shards(split, depth, children, parents, graph_manifest, args.out)
        relations = relation_summary(values, depth)
        report[split] = {"coverage": coverage, "edge_replication": relations}
        feature_support[split] = support
        if split == "EVAL":
            report["native_nll"], report["native_nll_sources"] = native_losses(counts, args.out)
        (args.out / "hifer_overlap_and_native_nll.json").write_text(json.dumps(report, indent=2) + "\n")
        print(split, json.dumps(relations["all_edges"]), flush=True)
    np.savez_compressed(args.out / "hifer_full_dictionary_support.npz", depth=depth, **feature_support)


if __name__ == "__main__":
    main()
