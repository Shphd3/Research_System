"""Select positive-activation HIFER pairs and frequency-matched controls."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from conditional_capacity_e16 import DICTIONARY, EXP, SEQ, data, digest
from conditional_capacity_hifer_layers import hierarchy

N = 1024 * SEQ
SEED = 20261129
CAP = 512
SUPPORT = 128
CACHE = EXP / "1129_narrow896_shared_fine/analysis_readout_hifer"


def index_positions(split, stride=1):
    """Compressed position lists of positive Top32 hits for each feature."""
    counts = np.zeros(DICTIONARY, dtype=np.int64)
    events = []
    for shard in range(32):
        ids, vals = data(split, shard)
        pos, slot = np.nonzero(vals[::stride] > 0)
        features = ids[::stride][pos, slot]
        counts += np.bincount(features, minlength=DICTIONARY)
        mat = sparse.coo_matrix((np.ones(len(pos), dtype=np.int32), (features, pos)),
                                shape=(DICTIONARY, len(ids) // stride)).tocsr()
        assert mat.nnz == len(pos)
        events.append(mat)
    return sparse.hstack(events, format="csr"), counts


def joint_hits(events, a, b):
    measured = np.empty(len(a), dtype=np.int64)
    for start in range(0, len(a), 256):
        sl = slice(start, start + 256)
        measured[sl] = np.asarray(events[a[sl]].multiply(events[b[sl]]).sum(axis=1)).ravel()
    return measured


def sample_rows(a, b, joints, max_rows, rng, max_reuse=4):
    used = Counter()
    indices = []
    for j in rng.permutation(len(a)):
        x, y = int(a[j]), int(b[j])
        if used[x] >= max_reuse or used[y] >= max_reuse:
            continue
        used.update((x, y))
        indices.append(j)
        if len(indices) == max_rows:
            break
    take = np.asarray(indices, dtype=int)
    return a[take], b[take], joints[take], take


def cross_branch_candidates(events, counts, leaf):
    left = np.flatnonzero((leaf >= 0) & (leaf < 3) & (counts >= 12))
    right = np.flatnonzero((leaf >= 3) & (counts >= 12))
    x, y = events[left], events[right].T.tocsr()
    candidates = []
    for start in range(0, len(left), 128):
        c = (x[start:start + 128] @ y).tocoo()
        a, b, joint = left[c.row + start], right[c.col], c.data
        # DEV screen only. EVAL confirms the two conditional probabilities.
        keep = (joint >= 6) & (joint >= .15 * np.maximum(counts[a], counts[b]))
        candidates.extend(zip(a[keep], b[keep]))
    return np.asarray(candidates, dtype=np.int64).reshape(-1, 2)


def sibling_candidates(children, parents, depth, counts, edge_keys, rng):
    order = np.argsort(parents, kind="stable")
    splits = np.split(order, np.flatnonzero(np.diff(parents[order])) + 1)
    pairs = {}
    for indices in splits:
        parent = int(parents[indices[0]])
        children_here = children[indices]
        children_here = children_here[counts[children_here] >= SUPPORT]
        for d in np.unique(depth[children_here]):
            siblings = children_here[depth[children_here] == d]
            for i, x in enumerate(siblings[:-1]):
                partners = siblings[i + 1:]
                if len(partners) > 10:
                    partners = rng.choice(partners, 10, replace=False)
                for y in partners:
                    key = tuple(sorted((int(x), int(y))))
                    if key not in edge_keys:
                        pairs.setdefault(key, parent)
    return pairs


def root_ancestry(child, parent, depth):
    upstream = {}
    for a, b in zip(child, parent):
        upstream.setdefault(int(a), []).append(int(b))
    origins = [set() for _ in range(DICTIONARY)]
    for f in np.argsort(depth, kind="stable"):
        if depth[f] == -1:
            continue
        parents = upstream.get(f)
        origins[f] = set().union(*(origins[x] for x in parents)) if parents else {int(f)}
    return origins


def match_controls(rows, counts, excluded, rng, endpoint_eligible=None):
    if endpoint_eligible is None:
        features = np.flatnonzero(counts >= SUPPORT)
        endpoint_eligible = (features, features)
    sorted_features = [pool[np.argsort(counts[pool], kind="stable")] for pool in endpoint_eligible]
    used = Counter()
    pairs = []
    for row in rows:
        a, b = row["feature_a"], row["feature_b"]
        allowed = []
        for x, features in zip((a, b), sorted_features):
            freq = counts[features]
            target = counts[x]
            lo, hi = np.searchsorted(freq, [target / 1.10, target * 1.10 + 1e-6])
            nearby = features[lo:hi]
            if len(nearby) < 12:
                closest = np.searchsorted(freq, target)
                nearby = features[max(0, closest - 20):closest + 20]
            allowed.append(nearby)
        possible = [(int(x), int(y)) for x, y in zip(rng.choice(allowed[0], size=512),
                    rng.choice(allowed[1], size=512)) if x != y and x not in (a, b) and y not in (a, b)]
        possible = [(x, y) for x, y in possible if tuple(sorted((x, y))) not in excluded]
        if not possible:
            raise ValueError("Unable to match pair frequency")
        def distance(pair):
            x, y = pair
            frequency_cost = abs(np.log(counts[x] / counts[a])) + abs(np.log(counts[y] / counts[b]))
            return frequency_cost + .10 * (used[x] + used[y])
        x, y = min(possible, key=distance)
        used.update((x, y))
        excluded.add(tuple(sorted((x, y))))
        pairs.append((x, y))
    return np.array(pairs, dtype=np.int64).T


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def select(out):
    rng = np.random.default_rng(SEED)
    depth, fit_counts, child, parent, graph = hierarchy()
    with np.load(graph["tree"]) as tree:
        leaf = tree["leaf"]
        train_full = tree["full_train_count"]
    origins = root_ancestry(child, parent, depth)
    edges = {tuple(sorted((int(a), int(b)))) for a, b in zip(child, parent)}
    event, counts = index_positions("EVAL")
    with np.load(CACHE / "hifer_eval_position_level_counts.npz") as eval_cache:
        np.testing.assert_array_equal(counts, eval_cache["feature_positive_hits"])
        np.testing.assert_array_equal(child, eval_cache["child"])
        np.testing.assert_array_equal(parent, eval_cache["parent"])
        known_joint = eval_cache["observed_fold_joint"].sum(axis=1)
    direct = counts[child] >= SUPPORT
    direct &= (known_joint >= .55 * counts[child]) & (known_joint <= .50 * counts[parent])
    direct &= (counts[parent] >= 2 * counts[child]) & (known_joint * N >= 2. * counts[parent] * counts[child])
    a, b, j, _ = sample_rows(child[direct], parent[direct], known_joint[direct], CAP, rng)
    np.testing.assert_array_equal(j, joint_hits(event, a, b))
    selected = {"A": (a, b, j, np.full(len(a), -1))}
    print(f"A qualified edges {direct.sum()}, sampled {len(a)}", flush=True)

    sib = sibling_candidates(child, parent, depth, counts, edges, rng)
    b_pool = np.asarray(list(sib), dtype=np.int64)
    bj = joint_hits(event, *b_pool.T)
    low = bj <= .10 * np.minimum(counts[b_pool[:, 0]], counts[b_pool[:, 1]])
    a, b, j, _ = sample_rows(*b_pool[low].T, bj[low], CAP, rng)
    selected["B"] = (a, b, j, np.array([sib[x, y] for x, y in zip(a, b)]))
    print(f"B qualified pairs {low.sum()}, sampled {len(a)}", flush=True)

    dev_event, dev_counts = index_positions("DEV", stride=8)
    c_pool = cross_branch_candidates(dev_event, dev_counts, leaf)
    del dev_event
    c_pool = np.asarray([p for p in c_pool if tuple(sorted(p)) not in edges], dtype=np.int64).reshape(-1, 2)
    cj = joint_hits(event, *c_pool.T)
    enough = np.minimum(counts[c_pool[:, 0]], counts[c_pool[:, 1]]) >= SUPPORT
    both = cj / np.maximum(counts[c_pool[:, 0]], counts[c_pool[:, 1]])
    c_diagnostics = {str(t): int((enough & (both >= t)).sum()) for t in (.20, .35, .45, .50, .55)}
    cosine = cj / np.sqrt(counts[c_pool[:, 0]] * counts[c_pool[:, 1]])
    c_eligible = enough & (cj >= 32)
    cosine_cut = float(np.quantile(cosine[c_eligible], .75))
    high = c_eligible & (cosine >= cosine_cut)
    a, b, j, _ = sample_rows(*c_pool[high].T, cj[high], CAP, rng, max_reuse=8)
    selected["C"] = (a, b, j, np.full(len(a), -1))
    print(f"C DEV-screened {len(c_pool)}, EVAL symmetric counts {c_diagnostics}, sampled {len(a)} "
          f"above eligible C cosine p75={cosine_cut:.4f}", flush=True)
    if min(len(x[0]) for x in selected.values()) < 200:
        raise ValueError("At least one structural pair group has fewer than 200 qualifying pairs")

    def record(group, x, y, joint, sibling_parent, source=None):
        nx, ny = int(counts[x]), int(counts[y])
        return {
            "pair_id": f"{group}-{x}-{y}", "group": group, "feature_a": int(x), "feature_b": int(y),
            "depth_a": int(depth[x]), "depth_b": int(depth[y]), "depth_diff": int(depth[y] - depth[x]),
            "absolute_depth_diff": int(abs(depth[y] - depth[x])), "leaf_a": int(leaf[x]), "leaf_b": int(leaf[y]),
            "root_ancestry_a": " ".join(map(str, sorted(origins[x]))),
            "root_ancestry_b": " ".join(map(str, sorted(origins[y]))),
            "shared_root_ancestry_count": len(origins[x] & origins[y]),
            "same_origin": bool(origins[x] & origins[y]),
            "sibling_shared_parent": int(sibling_parent), "count_a": nx, "count_b": ny, "joint": int(joint),
            "frequency_a": nx / N, "frequency_b": ny / N, "frequency_ratio_b_over_a": ny / nx,
            "frequency_ratio_max_min": max(nx, ny) / min(nx, ny),
            "p_b_given_a": int(joint) / nx, "p_a_given_b": int(joint) / ny,
            "lift": int(joint) * N / (nx * ny), "activation_cosine": int(joint) / np.sqrt(nx * ny),
            "fit_count_a": int(fit_counts[x]), "fit_count_b": int(fit_counts[y]),
            "full_train_count_a": int(train_full[x]), "full_train_count_b": int(train_full[y]),
            "source": {"A": "TRAIN reduced HIFER child→parent confirmed on EVAL",
                       "B": "TRAIN HIFER same-depth direct siblings, both in the bottom EVAL frequency 30%",
                       "C": "opposite TRAIN HIFER root branches, DEV screen and EVAL high symmetric coactivation",
                       "D": "random frequency-matched EVAL reference, excluding HIFER direct edges",
                       "random": "uniform without replacement from all positive EVAL bottom30 × top10 pairs"}[group],
            "matched_pair_id": "" if source is None else source["pair_id"],
            "matched_group": "" if source is None else source["group"],
        }

    rows = [record(g, x, y, j, common) for g, arrays in selected.items() for x, y, j, common in zip(*arrays)]
    excluded = edges | {tuple(sorted((x["feature_a"], x["feature_b"]))) for x in rows}
    a, b = match_controls(rows, counts, excluded, rng)
    d = [record("D", x, y, j, -1, source) for x, y, j, source in zip(a, b, joint_hits(event, a, b), rows)]
    if not (out / "pair_selection_initial.csv").exists():
        initial_rows = [
            {**r, "source": "TRAIN HIFER same-depth direct siblings with EVAL low coactivation"} if r["group"] == "B" else r
            for r in rows
        ]
        save_csv(out / "pair_selection_initial.csv", initial_rows + d)
    rows = [r for r in rows if r["group"] != "B"]
    d = [r for r in d if r["matched_group"] != "B"]
    b_freq_max = int(np.quantile(counts[counts > 0], .30))
    b_rare = np.maximum(counts[b_pool[:, 0]], counts[b_pool[:, 1]]) <= b_freq_max
    b_low_rng = np.random.default_rng(SEED + 2)
    a, b, j, _ = sample_rows(*b_pool[b_rare].T, bj[b_rare], CAP, b_low_rng)
    if len(a) < 200:
        raise ValueError("Fewer than 200 sufficiently supported low-frequency sibling pairs")
    corrected = [record("B", x, y, j0, sib[x, y]) for x, y, j0 in zip(a, b, j)]
    excluded = edges | {tuple(sorted((r["feature_a"], r["feature_b"]))) for r in rows + d + corrected}
    da, db = match_controls(corrected, counts, excluded, b_low_rng)
    d.extend(record("D", x, y, j, -1, source) for x, y, j, source in
             zip(da, db, joint_hits(event, da, db), corrected))
    rows = sorted(rows + corrected, key=lambda row: row["group"])
    print(f"B bottom-frequency 30% eligible {b_rare.sum()}, sampled {len(a)}, maximum hits {b_freq_max}", flush=True)
    save_csv(out / "pair_selection.csv", rows + d)

    high_freq_min = int(np.ceil(np.quantile(counts[counts > 0], .90)))
    high_low = direct & (counts[child] <= b_freq_max) & (counts[parent] >= high_freq_min)
    hl_rng = np.random.default_rng(SEED + 3)
    ha, hb, hj, _ = sample_rows(child[high_low], parent[high_low], known_joint[high_low], CAP, hl_rng)
    if len(ha) < 200:
        raise ValueError("Fewer than 200 selected high-low directed HIFER pairs")
    hl_rows = [record("A", x, y, j, -1) for x, y, j in zip(ha, hb, hj)]
    excluded_high_low = edges | {tuple(sorted((r["feature_a"], r["feature_b"]))) for r in hl_rows}
    suitable = (np.flatnonzero((counts >= SUPPORT) & (counts <= b_freq_max)), np.flatnonzero(counts >= high_freq_min))
    hda, hdb = match_controls(hl_rows, counts, excluded_high_low, hl_rng, endpoint_eligible=suitable)
    hl_matched = [record("D", x, y, j, -1, source) for x, y, j, source in
                  zip(hda, hdb, joint_hits(event, hda, hdb), hl_rows)]
    rare_all = np.flatnonzero((counts > 0) & (counts <= b_freq_max))
    common_all = np.flatnonzero(counts >= high_freq_min)
    random_population = len(rare_all) * len(common_all)
    indices = hl_rng.choice(random_population, 3000, replace=False)
    pa, pb = rare_all[indices // len(common_all)], common_all[indices % len(common_all)]
    hl_population = [record("random", x, y, j, -1) for x, y, j in zip(pa, pb, joint_hits(event, pa, pb))]
    save_csv(out / "high_low_selection.csv", hl_rows + hl_matched + hl_population)
    print(f"Directed high-low eligible {high_low.sum()}, sampled {len(ha)} and {len(hl_matched)} matched controls", flush=True)

    report = dict(seed=SEED, eval_positions=N, dev_screen_stride=8, capped_per_structural_group=CAP,
                  total_pair_rows=len(rows) + len(d), minimum_feature_eval_hits=SUPPORT,
                  group_counts=dict(Counter(x["group"] for x in rows + d)), A_eligible=int(direct.sum()),
                  A_selector={"p_b_given_a_min": .55, "p_a_given_b_max": .50, "frequency_b_over_a_min": 2,
                              "lift_min": 2, "direct_train_hifer_edge": True},
                  B_eligible=int(b_rare.sum()), B_screen_candidates=len(b_pool),
                  B_frequency_max_hits=b_freq_max, B_frequency_quantile=.30,
                  B_frequency_reference="all positive EVAL features",
                  B_same_depth_and_shared_direct_parent=True, B_coactivation_filter=None,
                  initial_B_diagnostic_eligible=int(low.sum()),
                  high_low_cutoffs={"rare_max_hits": b_freq_max, "common_min_hits": high_freq_min,
                                    "reference": "positive EVAL features, quantiles .30 and .90"},
                  high_low_direct_eligible=int(high_low.sum()), high_low_direct_sampled=len(ha),
                  high_low_random_draws=len(pa), high_low_random_pair_population=random_population,
                  high_low_random_rares=len(rare_all), high_low_random_commons=len(common_all),
                  high_low_random_never_active_excluded=int((counts == 0).sum()),
                  same_origin_definition="at least one common root reached by following the frozen HIFER DAG child→parent edges",
                  depth_diff_definition="depth_b minus depth_a; isolated features have depth -1",
                  C_screen_candidates=len(c_pool), C_symmetric_eval_eligible=c_diagnostics,
                  C_dev_max_marginal_conditional_min=.15, C_dev_joint_min=6,
                  C_eval_joint_min=32, C_eligible=int(c_eligible.sum()),
                  C_symmetric_eval_quantile=.75, C_symmetric_eval_cosine_cut=cosine_cut,
                  C_in_hifer_opposite_root_branches=True,
                  C_direct_hifer_edges_excluded=True, graph=graph,
                  eval_activation_cache=str(CACHE / "hifer_eval_position_level_counts.npz"),
                  eval_activation_cache_sha256=digest(CACHE / "hifer_eval_position_level_counts.npz"))
    (out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["group_counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    select(parser.parse_args().out)
