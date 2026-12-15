"""Summarize audience union inflation and observed cross-group geometry."""
import argparse
import csv

import numpy as np
from scipy import sparse as sp
from threadpoolctl import threadpool_limits

from structure_audience import supports
from structure_io import MODELS, ROOT, as_batch, binary, load_events, round_directory, save_csv
from structure_pca import randomized_partition


def join_rank_and_coverage(directory, model, scale, method, groups, status):
    pca = directory / f"{model}_pca_{method}_groups.csv"
    coverage = ROOT / "routing" / scale / f"{model}_group_coverage.csv"
    if not pca.exists() or not coverage.exists():
        return
    with pca.open() as f:
        rows = [row for row in csv.DictReader(f) if row["rank"] == "128"]
    with coverage.open() as f:
        routed = {int(row["group_id"]): row for row in csv.DictReader(f)
                  if row["method"] == method and row["tail_set"] == "refit" and row["k"] == "2"}
    probabilities = status.mean(axis=0)
    rank = np.argsort(np.argsort(probabilities, kind="stable"), kind="stable") + 1
    merged = []
    for g, p, r in zip(groups, probabilities, rank):
        at_group = [row for row in rows if int(row["group"]) == g]
        if not at_group or g not in routed:
            continue
        actual = next(row for row in at_group if row["branch"] == "observed")
        null = [float(row["captured"])/float(row["centered_energy"])
                for row in at_group if row["branch"] != "observed"]
        ratio = float(actual["captured"]) / float(actual["centered_energy"])
        coverage_g = routed[g]
        merged.append(dict(model=model, scale=scale, method=method, group=g,
                           hit_rate=p, rank_from_rarest=r, nonempty_groups=len(groups),
                           rank128_fraction=ratio, rank128_random=float(np.mean(null)),
                           rank128_gain=ratio-np.mean(null),
                           top2_tail_coverage=coverage_g["hidden_coverage"],
                           refit_tail_energy=coverage_g["tail_energy"]))
    if merged:
        save_csv(directory / f"{model}_joined_rank128_tail_top2_{method}.csv", merged)


def summarize(model, scale, method):
    directory = ROOT / "structure" / scale
    width = np.load(ROOT / f"{model}_decoder.npy", mmap_mode="r").shape[0]
    with np.load(ROOT / "routing" / scale / f"{model}_labels.npz") as z:
        labels, bdocs, fdocs = (z[key] for key in (method, "discovery_docs", "holdout_docs"))
    build, b_ids, bseq = load_events(round_directory(scale), model, "build", width)
    heldout, f_ids, fseq = load_events(round_directory(scale), model, "fresh", width)
    build = as_batch(build, b_ids, bseq, bdocs)
    heldout = binary(as_batch(heldout, f_ids, fseq, fdocs))
    labels_by_class = {"observed": labels}
    for i in range(8):
        labels_by_class[f"random_{i}"] = randomized_partition(labels, build, 2525 + i)
    records = []
    for src in sorted(directory.glob(f"{model}_audience_128_*.npz")):
        z = np.load(src)
        feat, counts = z["features"], z["counts"]
        occupancy = z["contexts_per_doc"].sum(axis=0)
        for norm in ("context_rate", "token_events"):
            masks, size = supports(counts, occupancy, .8, norm)
            for variant, a in labels_by_class.items():
                for g in np.unique(a[a >= 0]):
                    keep = a[feat] == g
                    if not np.any(keep):
                        continue
                    selected = masks[keep]
                    active_counts = counts[keep].sum(axis=1)
                    union = np.any(selected, axis=0)
                    support_mean = np.average(size[keep], weights=active_counts)
                    nr = np.count_nonzero(union)
                    records.append(dict(model=model, scale=scale, method=method, norm=norm,
                                        half_seed=src.stem.split("_")[-1], variant=variant,
                                        group=int(g), sampled_members=int(keep.sum()),
                                        all_members=int((a == g).sum()), observed_events=active_counts.sum(),
                                        context_bins=len(occupancy), context_count_in_union=nr,
                                        context_fraction_in_union=float(union.mean()),
                                        feature_weighted_mean_support=support_mean,
                                        expansion=nr / support_mean,
                                        share_tokens_in_union=float(occupancy[union].sum()/occupancy.sum())))
    if records:
        save_csv(directory / f"{model}_union_{method}.csv", records)
    g_ids = np.unique(labels[labels>=0])
    rows = np.flatnonzero(labels >= 0)
    group_index = np.searchsorted(g_ids, labels[rows])
    membership = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, group_index)),
                               shape=(len(labels), len(g_ids)))
    active = np.asarray((heldout @ membership).toarray())
    doc_hits = np.stack([(np.count_nonzero(active > 0, axis=1) == k).reshape(-1, fseq).sum(axis=1)
                         for k in range(len(g_ids)+1)], axis=1)
    statuses = active>0
    join_rank_and_coverage(directory, model, scale, method, g_ids, statuses)
    np.savez_compressed(directory / f"{model}_coactivation_{method}.npz", doc=fdocs, groups=g_ids,
                        document_multiplicity=doc_hits, group_context_count_array=active)
    token_n = heldout.shape[0]
    save_csv(directory / f"{model}_token_multiplicity_{method}.csv",
             [dict(model=model, scale=scale, method=method, simultaneous_group_count=k,
                   fraction=v/token_n, total_tokens=token_n, count=v)
              for k, v in enumerate(doc_hits.sum(axis=0))])
    pair_data = directory / f"{model}_pca_{method}_rank16_coordinates.npz"
    if pair_data.exists():
        z = np.load(pair_data)
        bb = z["basis"]
        co = z["coordinates"].astype(np.float64)
        g = z["active"]
        fit_groups = z["groups"] if "groups" in z else g_ids
        if len(fit_groups) != len(bb):
            raise ValueError("Some groups have insufficient calibration support for coordinates")
        pairs = []
        for i, a in enumerate(bb):
            for j,b in enumerate(bb[:i]):
                dims = min(np.linalg.norm(a, axis=0).astype(bool).sum(), np.linalg.norm(b, axis=0).astype(bool).sum())
                principal = np.linalg.svd(a.T @ b, compute_uv=False)
                same_docs = g[i] & g[j]
                ci, cj = co[[i,j]]
                raw_cross = np.linalg.norm(ci.T @ cj)
                scale_norm = np.sqrt(np.linalg.norm(ci.T @ ci) * np.linalg.norm(cj.T @ cj))
                pairs.append(dict(model=model, scale=scale, method=method,
                                  group1=fit_groups[i], group2=fit_groups[j], comparable_rank=dims,
                                  max_cos=principal[0], normalized_trace=float(principal@principal/dims),
                                  both_active=int(same_docs.sum()), p_both_active=float(same_docs.mean()),
                                  p_group1=float(g[i].mean()), p_group2=float(g[j].mean()),
                                  off_block_frobenius=raw_cross/scale_norm))
        save_csv(directory / f"{model}_subspace_pairs_{method}.csv", pairs)
    shares = np.sort(statuses.mean(axis=0))
    print(f"{model}/{scale}: active groups per token {statuses.sum(axis=1).mean():.4f}, marginal min/max={shares[0]:.4f}/{shares[-1]:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scale")
    p.add_argument("--method", default="token_ppmi_doc")
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    a = p.parse_args()
    with threadpool_limits(limits=2):
        for m in a.models:
            summarize(m, a.scale, a.method)
