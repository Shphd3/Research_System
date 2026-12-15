"""Finite-step cross-feature transfer for one frozen Qwen3-0.6B/E16 readout."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import optimize, sparse, special
import torch


EXP = Path("/data/250010109/MoE_Router/experiments")
TREE = EXP / "1113_hd4/e16_tree"
DATA = EXP / "20261109_atom_concentration_regularizer/data"
UNIGRAM = EXP / "1118_narrow_expert_train/1118-training-unigram.npz"
SEQ, SEQS_PER_SHARD, DICTIONARY = 2048, 32, 30000
ASSETS = ["analysis_hd4_e16_tree_20261113", "model_qwen3_0p6b_base_official_a5",
          "sae_qwen3_0p6b_e16_layer27_final_1b", "dataset_teacher_routing_dev_eval_20261109",
          "analysis_v62_a0_frequency_baseline_20261126"]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def data(split, index):
    path = TREE / "shards" / f"{split}_{index:02}.npz"
    with np.load(path) as shard:
        assert int(shard["row_start"]) == index * SEQS_PER_SHARD
        assert int(shard["row_stop"]) == (index + 1) * SEQS_PER_SHARD
        assert str(shard["precision"]) == "qwen_bf16_sae_fp32"
        ids, values = shard["indices"], shard["values"]
    assert ids.shape == values.shape == (SEQ * SEQS_PER_SHARD, 32)
    assert ids.min() >= 0 and ids.max() < DICTIONARY and np.isfinite(values).all() and (values >= 0).all()
    return ids, values


def rare_word_flags():
    history = json.loads(UNIGRAM.with_suffix(".json").read_text())
    assert digest(UNIGRAM) == history["sha256"]
    with np.load(UNIGRAM) as file:
        count = file["counts"]
    order = np.lexsort((np.arange(len(count)), -count))
    midpoint = (np.cumsum(count[order]) - .5 * count[order]) / count.sum()
    mask = np.zeros(len(count), dtype=bool)
    mask[order] = midpoint >= .80
    return mask


def leaf_masses(leaf_assignments, codes, values):
    positions = np.arange(len(codes), dtype=np.int64)[:, None]
    offsets = positions * 16 + leaf_assignments[codes]
    return np.bincount(offsets.ravel(), weights=values.ravel(), minlength=len(codes) * 16).reshape(-1, 16)


def design(ids, values, mapping, scale):
    features = mapping[ids]
    selected = (features >= 0) & (values > 0)
    row, col = np.nonzero(selected)
    chosen = features[row, col]
    return sparse.csr_matrix((values[row, col] / scale[chosen], (row, chosen)), shape=(len(ids), len(scale)))


def fit_readout(target):
    count = np.zeros(DICTIONARY)
    raw = []
    for index in range(8):
        ids, values = data("DEV", index)
        count += np.bincount(ids[values > 0], minlength=DICTIONARY)
        raw.append((ids, values))
    keep = np.argsort(-count, kind="stable")[:256]
    mapping = np.full(DICTIONARY, -1, dtype=np.int32)
    mapping[keep] = np.arange(len(keep))
    scale = np.ones(len(keep))
    matrix = sparse.vstack([design(ids, values, mapping, scale) for ids, values in raw], format="csr")
    scale = np.sqrt(np.asarray(matrix.power(2).mean(0)).ravel()).clip(.03)
    matrix = matrix.multiply(1 / scale).tocsr()
    y = target[:matrix.shape[0]].astype(np.float64)

    def objective(q):
        logits = matrix @ q[1:] + q[0]
        residual = special.expit(logits) - y
        loss = (np.logaddexp(0, logits) - y * logits).mean() + .0005 * (q[1:] @ q[1:])
        gradient = np.r_[residual.mean(), (matrix.T @ residual) / len(y) + .001 * q[1:]]
        return loss, gradient

    initial = np.r_[special.logit(y.mean()), np.zeros(len(keep))]
    result = optimize.minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    if not result.success:
        raise RuntimeError(result.message)
    moments = dict(fit_targets=len(y), rare_targets=int(y.sum()), readout_dim=len(keep),
                   fit_objective=float(result.fun), fit_iterations=result.nit, features=keep.tolist())
    return result.x, mapping, scale, count, moments


def freeze_features(leaf, weights, current_rare, count_fit):
    count = np.zeros(DICTIONARY)
    prefix_rare_count = np.zeros(DICTIONARY)
    parent_hits = np.zeros(DICTIONARY)
    num_tokens = SEQ * SEQS_PER_SHARD
    parent = leaf // 4
    for index in range(8, 16):
        i, v = data("DEV", index)
        active = v > 0
        top_parent = leaf_masses(leaf, i, v * weights[i]).reshape(-1, 4, 4).sum(2).argmax(1)
        rare = current_rare[index * num_tokens:(index + 1) * num_tokens]
        count += np.bincount(i[active], minlength=DICTIONARY)
        prefix_rare_count += np.bincount(i[active & rare[:, None]], minlength=DICTIONARY)
        parent_hits += np.bincount(i[active & (parent[i] == top_parent[:, None])], minlength=DICTIONARY)
    median = np.median(count_fit[count_fit >= 20])
    pool = np.flatnonzero((count_fit >= 100) & (count_fit <= median) & (count >= 100))
    assert len(pool) > 20
    # The highest-support eligible tail atom maximizes precision without examining any next-token outcome.
    b = int(pool[np.argmax(count[pool])])
    p_rare = prefix_rare_count / count.clip(1)
    receipt = parent_hits / count.clip(1)
    distance = (np.abs(np.log(count.clip(1) / count[b])) + 4 * np.abs(p_rare - p_rare[b]) +
                2 * np.abs(receipt - receipt[b]))
    ordered = [int(i) for i in pool[np.argsort(distance[pool], kind="stable")] if i != b]
    same = next(i for i in ordered if parent[i] == parent[b] and leaf[i] != leaf[b])
    across = next(i for i in ordered if parent[i] != parent[b])
    candidates = [i for i in ordered if i not in (same, across)][:20]
    random = int(np.random.default_rng(112903).choice(candidates))
    selected = {"B": b, "A_same_parent": same, "A_cross_parent": across, "A_matched_random": random}
    return selected, {name: dict(feature=i, leaf=int(leaf[i]), parent=int(parent[i]), fit_count=int(count_fit[i]),
                                 selection_count=int(count[i]), next_token_unused=True,
                                 prefix_rare_fraction=float(p_rare[i]), parent_receipt=float(receipt[i]),
                                 matching_distance=float(distance[i])) for name, i in selected.items()}, median


def selected_data(split, shard_ids, selected, target, mapping, scale):
    n = SEQS_PER_SHARD * SEQ
    matrices = {name: [] for name in selected}
    outcomes = {name: [] for name in selected}
    sequence_ids = {name: [] for name in selected}
    for shard in shard_ids:
        ids, values = data(split, shard)
        for name, feature in selected.items():
            positions = np.flatnonzero(((ids == feature) & (values > 0)).any(1))
            matrices[name].append(design(ids[positions], values[positions], mapping, scale))
            outcomes[name].append(target[shard * n + positions])
            sequence_ids[name].append(shard * SEQS_PER_SHARD + positions // SEQ)
    return {name: (sparse.vstack(matrices[name], format="csr"), np.concatenate(outcomes[name]),
                   np.concatenate(sequence_ids[name])) for name in selected}


def finite_transfer(initial, train, test, selected):
    directions = {}
    sizes = {}
    intercept, weights = initial[0], initial[1:]
    for name, (x, y, seq) in train.items():
        error = special.expit(x @ weights + intercept) - y
        gradient = (x.T @ error) / len(y)
        assert 0 < np.linalg.norm(gradient) and len(np.unique(seq)) >= 30, name
        directions[name] = -gradient / np.linalg.norm(gradient)
        sizes[name] = dict(targets=len(y), rare_targets=int(y.sum()), sequences=len(np.unique(seq)))
    pairs = [("B", "B")]
    pairs += [(source, target) for a in selected if a != "B" for source, target in ((a, "B"), ("B", a), (a, a))]
    rng = np.random.default_rng(19)
    drawings = rng.multinomial(1024, np.full(1024, 1 / 1024), size=4000)
    results = []
    paired_on_b = {}
    for source, target in pairs:
        x, y, seq = test[target]
        logits = x @ weights + intercept
        reference = np.logaddexp(0, logits) - y * logits
        denominator = np.bincount(seq, minlength=1024)
        assert np.count_nonzero(denominator) >= 30, target
        per_case = []
        for step in (0, .025, .05):
            new = logits + step * (x @ directions[source])
            delta = reference - (np.logaddexp(0, new) - y * new)
            by_sequence = np.bincount(seq, weights=delta, minlength=1024)
            low, high = np.quantile((drawings @ by_sequence) / (drawings @ denominator), [.025, .975])
            if target == "B":
                paired_on_b[source, step] = by_sequence, denominator
            per_case.append(dict(pair=f"{source}→{target}", source=source, target=target, parameter_l2=step,
                                 gain=float(delta.mean()), low=float(low), high=float(high), targets=len(y),
                                 rare_targets=int(y.sum()), eligible_sequences=int(np.count_nonzero(denominator)),
                                 original_ce=float(reference.mean())))
        assert per_case[0]["gain"] == 0
        results.extend(per_case)
    contrasts = []
    for step in (.025, .05):
        cross, denominator = paired_on_b["A_cross_parent", step]
        shuffled, _ = paired_on_b["A_matched_random", step]
        difference = cross - shuffled
        low, high = np.quantile((drawings @ difference) / (drawings @ denominator), [.025, .975])
        contrasts.append(dict(contrast="A_cross_parent→B minus A_matched_random→B", parameter_l2=step,
                              mean=float(difference.sum() / denominator.sum()), low=float(low), high=float(high),
                              targets=int(denominator.sum()), eligible_sequences=int(np.count_nonzero(denominator))))
    return results, sizes, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((TREE / "e16_tree_manifest.json").read_text())
    assert digest(TREE / "e16_tree.pt") == manifest["sha256"]
    tree = torch.load(TREE / "e16_tree.pt", map_location="cpu", weights_only=True)
    leaf, weight = tree["leaf"].numpy(), tree["weight"].numpy()
    assert (leaf >= 0).all() and (leaf < 16).all()
    tokens = {}
    for split in ("DEV", "EVAL"):
        path = DATA / f"{split}_tokens.npy"
        assert digest(path) == manifest[f"{split.lower()}_tokens_sha256"]
        tokens[split] = np.load(path, mmap_mode="r")
    flag = rare_word_flags()
    target_dev, target_eval = (flag[tokens[split][1:]] for split in ("DEV", "EVAL"))
    assert target_eval.sum() == 428_104
    initial, mapping, scale, fit_count, fit_info = fit_readout(target_dev)
    selected, choices, cutoff = freeze_features(leaf, weight, flag[tokens["DEV"][:-1]], fit_count)
    frozen_choice = dict(selected=choices, tail_median_fit_count=cutoff, fit=fit_info,
                         split=dict(fit="DEV shards 00–07", choose="DEV shards 08–15 (current prefix only)",
                                    update="DEV shards 16–31", evaluate="EVAL shards 00–31"))
    (args.out / "e16_frozen_feature_choice.json").write_text(json.dumps(frozen_choice, indent=2) + "\n")
    train = selected_data("DEV", range(16, 32), selected, target_dev, mapping, scale)
    test = selected_data("EVAL", range(32), selected, target_eval, mapping, scale)
    result, training_sizes, contrasts = finite_transfer(initial, train, test, selected)
    payload = dict(source_assets=ASSETS, teacher=manifest["teacher"], token_hashes={
        split: manifest[f"{split.lower()}_tokens_sha256"] for split in ("DEV", "EVAL")},
        scope="frozen E16 activations, linear readout for binary rare next-token event; no teacher or student weight update",
        score="original minus updated actual binary log loss on EVAL", bootstrap_unit="2048-position sequence",
        feature_choice=frozen_choice, train_group_support=training_sizes,
        full_step=[row for row in result if row["parameter_l2"] == .05], all_steps=result,
        paired_cross_minus_random_on_b=contrasts)
    (args.out / "e16_finite_transfer.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
