"""Controlled held-out next-two-token readout at fixed current/next-token pairs."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from frozen import KDATA, cpu, interval, k1_load, put, sha256, tensor, unique_document_rows


def ce(y, p):
    a = p.clip(1e-7, 1 - 1e-7)
    return -np.where(y, np.log(a), np.log1p(-a))


def grouped(values, rows):
    _, ind = np.unique(rows, return_inverse=True)
    groups = [values[ind == n] for n in range(ind.max() + 1)]
    width = max(map(len, groups))
    filled = np.zeros((len(groups), width))
    keep = np.zeros_like(filled, dtype=bool)
    for i, g in enumerate(groups):
        filled[i, :len(g)] = g
        keep[i, :len(g)] = True
    return interval(filled, keep)


def fit_probe(train, a, test):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.015, max_iter=500))
    model.fit(train, a)
    return model.predict_proba(test)[:, 1]


def permute_within_keys(keys, values, seed):
    rng = np.random.default_rng(seed)
    result = values.copy()
    for key in np.unique(keys):
        matches = np.flatnonzero(keys == key)
        result[matches] = values[rng.permutation(matches)]
    return result


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows", default=896, type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    clock = time.monotonic()
    model, state = k1_load(args.checkpoint)
    val = np.load(KDATA / "val.npy", mmap_mode="r")
    ds = np.load(KDATA / "val_doc_ids.npy", mmap_mode="r")
    groups = np.load(KDATA / "tok_bucket.npy")
    ids = unique_document_rows(val, ds, args.rows)
    ids = ids[:len(ids) // 2 * 2]
    take = len(ids) // 2
    a, docs = np.asarray(val[ids, :128]).astype(np.int64), np.asarray(ds[ids, :128])
    word_pair = a[:, :-2] * 65536 + a[:, 1:-1]
    valid = (docs[:, :-2] == docs[:, 2:]) & (a[:, :-2] > 0) & (a[:, 1:-1] > 0) & (a[:, 2:] > 0)
    valid[:, :8] = False
    keys, counts = np.unique(word_pair[:take][valid[:take]], return_counts=True)
    most = np.argsort(-counts, kind="stable")[:48]
    allowed = keys[most[counts[most] >= 20]]
    use = valid & np.isin(word_pair, allowed)
    labels = groups[a[:, 2:]] >= 3
    loops = (0, 3, 6, 9)
    saved = defaultdict(list)
    per_dataset = []
    native_log_odds = []
    rare_vocabulary = torch.from_numpy(groups >= 3).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(ids), 16):
            tokens = a[start:start + 16]
            if not use[start:start + len(tokens)].any():
                continue
            mask = torch.from_numpy(use[start:start + len(tokens)]).to("cuda")
            def observer(event, loop, **info):
                if event == "state" and loop in loops:
                    saved[loop].append(cpu(info["after_ffn"][:, :mask.shape[1]][mask]))
            model.observer = observer
            h, _, memory = model.forward_body(tensor(tokens))
            model.observer = None
            z = model._read_only_pass(h + model.ahead_emb.weight[1].view(1, 1, model.d), memory)
            logits = model.head(model.nf(z[:, :mask.shape[1]][mask])).float()
            odds = logits[:, rare_vocabulary].logsumexp(-1) - logits[:, ~rare_vocabulary].logsumexp(-1)
            native_log_odds.append(cpu(odds))
            if start % 128 == 0:
                print("next-two", start, "/", len(ids), flush=True)
    fit_row, test_row = np.nonzero(use[:take])[0], np.nonzero(use[take:])[0]
    fid, tid = word_pair[:take][use[:take]], word_pair[take:][use[take:]]
    y, target = labels[:take][use[:take]], labels[take:][use[take:]]
    assert len(set(target)) == len(set(y)) == 2
    cfit = (fid[:, None] == allowed).astype(np.float32)
    ctest = (tid[:, None] == allowed).astype(np.float32)
    base = fit_probe(cfit, y, ctest)
    loss0 = ce(target, base)
    def stats(p):
        return {"ce": float(ce(target, p).mean()), "auc": float(roc_auc_score(target, p)),
                "acc": float(((p >= .5) == target).mean()), "delta_ce": grouped(ce(target, p) - loss0, test_row)}
    result = {"baseline_pair_only": stats(base), "fit_positions": len(y), "test_positions": len(target),
              "fit_positives": int(y.sum()), "test_positives": int(target.sum()),
              "fit_document_rows": len(set(fit_row)), "test_document_rows": len(set(test_row)),
              "fit_rows": ids[:take].tolist(), "test_rows": ids[take:].tolist(),
              "allowed_word_pairs": allowed.tolist(), "target": "bucket 3 or 4",
              "by_loop": [], "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": sha256(args.checkpoint), "code_sha256": sha256(__file__),
              "step": state["step"], "device": torch.cuda.get_device_name()}
    for loop in loops:
        features = np.concatenate(saved[loop])
        v = features[len(y):]
        f = np.concatenate([cfit, features[:len(y)]], axis=-1)
        p = fit_probe(f, y, np.concatenate([ctest, v], axis=-1))
        null = fit_probe(f, y, np.concatenate([ctest, permute_within_keys(tid, v, loop + 914)], axis=-1))
        result["by_loop"].append({"loop": loop, "real": stats(p), "shuffled_same_pair": stats(null),
                                  "improvement_over_shuffle": grouped(ce(target, p) - ce(target, null), test_row)})
        per_dataset.append(p)
    native = np.concatenate(native_log_odds)
    nfit, ntest = native[:len(y), None], native[len(y):, None]
    joined = np.concatenate([cfit, nfit], axis=1)
    calibrated = fit_probe(joined, y, np.concatenate([ctest, ntest], axis=1))
    disordered = fit_probe(joined, y, np.concatenate([ctest, permute_within_keys(tid, ntest, 342)], axis=1))
    result["trained_two_ahead_head"] = {
        "native_uncalibrated": stats(1 / (1 + np.exp(-ntest.ravel().clip(-30, 30)))),
        "conditional_calibrated": stats(calibrated), "same_pair_shuffled": stats(disordered),
        "improvement_over_shuffle": grouped(ce(target, calibrated) - ce(target, disordered), test_row)}
    np.savez_compressed(args.output / "by_test_position.npz", row=ids[test_row + take],
                        target=target, pair=tid, baseline=base, augmented=np.stack(per_dataset),
                        native=ntest.ravel(), calibrated=calibrated, shuffled_native=disordered)
    put(args.output / "H08_fixed_pair.json", {**result, "seconds": time.monotonic() - clock, "completed": True})
    print("next-two complete", flush=True)


if __name__ == "__main__":
    main()
