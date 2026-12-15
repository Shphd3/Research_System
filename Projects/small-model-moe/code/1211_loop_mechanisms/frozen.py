"""Natural-text probes and paired interventions at frozen K1 and R4 weights."""
import argparse
from contextlib import contextmanager
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "1211_history_readout_routing"))
sys.path.insert(0, str(CODE / "1205_looped_layer_exp1"))
from diagnose_panels import SUFFIXES, load_encoder, prefix_pairs, topic_panels, unique_document_rows
from experiment1 import Config, LoopedTransformer, TokenSequences, build_attention_mask, document_ids_and_positions


DEVICE = "cuda"
EXPERIMENTS = Path("/data/250010109/MoE_Router/experiments")
KDATA = EXPERIMENTS / "1211_history_readout_routing/data"
RDATA = EXPERIMENTS / "1205_looped_layer_exp1/input/bins"
N8 = EXPERIMENTS / "20260920_sae_representation_21b_audit/data/N8_v1"


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))


def tensor(x):
    return torch.as_tensor(np.array(x, dtype=np.int64, copy=True), device=DEVICE)


def cpu(x):
    return x.detach().float().cpu().numpy()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def interval(delta, mask=None):
    delta = np.asarray(delta)
    if delta.ndim == 1:
        delta = delta[:, None]
    mask = np.ones_like(delta, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    totals = np.where(mask, delta, 0).sum(1)
    den = mask.sum(1)
    active = den > 0
    if not active.any():
        return {"n": 0, "rows": 0, "mean": None, "ci95": None}
    totals, den = totals[active], den[active]
    n = len(totals)
    draw = np.random.default_rng(1211).integers(n, size=(2000, n))
    res = totals[draw].sum(1) / den[draw].sum(1)
    return {"n": int(den.sum()), "rows": n, "mean": float(totals.sum() / den.sum()),
            "ci95": np.quantile(res, [.025, .975]).tolist()}


def logits_loss(logits, y):
    lp = logits.float().log_softmax(-1)
    ce = -lp.gather(-1, y[..., None]).squeeze(-1)
    return lp, ce


def probe(x, y, z, target):
    fit = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=450))
    fit.fit(x, y)
    return fit.predict(z)


def label_readouts(h, y, mask=None):
    n = len(h) // 2
    labels, counts = np.unique(y[:n], return_counts=True)
    labels = labels[np.argsort(counts)[-8:]]
    labels = np.sort(labels[labels != 0])
    use = np.isin(y, labels)
    if mask is not None:
        use &= mask
    f, t = use[:n], use[n:]
    if len(np.unique(y[:n][f])) < 2 or t.sum() == 0:
        return []
    out = []
    random = np.random.default_rng(58).permutation(y[:n][f])
    for l in range(h.shape[1]):
        a, b = h[:n, l], h[n:, l]
        dates = probe(a[f], y[:n][f], b[t], y[n:][t])
        null = probe(a[f], random, b[t], y[n:][t])
        hit = np.zeros(t.shape, dtype=bool)
        placebo = hit.copy()
        hit[t] = dates == y[n:][t]
        placebo[t] = null == y[n:][t]
        out.append({"loop": l, "fit_n": int(f.sum()), "test_n": int(t.sum()), "labels": labels.tolist(),
                    "accuracy": interval(hit.astype(float), t), "permuted_accuracy": float(placebo[t].mean())})
    return out


def r4_load(checkpoint):
    p = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model = LoopedTransformer(Config(**p["config"])).to(DEVICE).eval()
    model.load_state_dict(p["model"], strict=True)
    state = {k: v for k, v in p["state"].items() if isinstance(v, (int, float, str, bool))}
    return model, state


def k1_load(checkpoint):
    from model import build_model
    from model_upstream import configure_attention
    configure_attention(compiled=False)
    p = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model = build_model(p["cfg"], p["arm"], backend="reference").to(DEVICE).eval()
    model.load_state_dict(p["model"], strict=True)
    return model, {key: p[key] for key in ("arm", "cfg", "step", "valid_tokens", "input_tokens", "initial_sha256")}


def r4_prepare(model, ids):
    doc, pos = document_ids_and_positions(ids, model.cfg.eot_token)
    if not model.cfg.document_mask:
        pos = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
    h0 = model.tok_emb(ids) + model.pos_emb(pos)
    return h0, build_attention_mask(doc, model.cfg.document_mask), doc


def r4_finish(model, h, attention):
    layer = model.layer
    h = h + layer.w_o(attention)
    return h + layer.w_2(F.gelu(layer.w_1(layer.ln_m(h))))


def r4_snapshots(model, ids, loops=4):
    h, mask, _ = r4_prepare(model, ids)
    data = []
    for _ in range(loops):
        hidden = model.layer.ln_a(h)
        q, k, v = [op(hidden).unsqueeze(1) for op in (model.layer.w_q, model.layer.w_k, model.layer.w_v)]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).squeeze(1)
        update = r4_finish(model, h, out)
        data.append((h, q, k, v, update))
        h = update
    return data, mask


def k1_ce(model, ids, positions):
    h, _, info = model.forward_body(ids)
    z = model._read_only_pass(h + model.ahead_emb.weight[0].view(1, 1, model.d), info)
    return model.head(model.nf(z))[:, positions]


def joint_score(q, key, bias, mask=None):
    length = q.size(-2)
    score = torch.stack([(q @ k.transpose(-1, -2)).float() / math.sqrt(q.size(-1))
                         for k in key], dim=-2)
    if bias is not None:
        score = score + bias.float().unsqueeze(-1)
    if mask is None:
        mask = torch.ones((length, length), device=q.device, dtype=torch.bool).tril()
    keep = mask.to(torch.bool)
    return score.masked_fill(~keep.unsqueeze(-2), -torch.inf)


@contextmanager
def k1_last_change(model, mode, gate_mean=None):
    from model import sdpa_joint_slots
    namespace = model.forward_body.__func__.__globals__
    n_joint = 0
    n_raw = 0
    n_gate = 0
    n_out = 0
    current_loop, n_sdpa = -1, 0
    original_sdpa = F.scaled_dot_product_attention
    saved_q = model._proj_q
    last = model.n_loops - model.joint_start_loop
    read_gate = model.og_read
    check = {}

    def patched(q, keys, values, bias, mask):
        nonlocal n_joint
        n_joint += 1
        if n_joint != last or mode not in ("joint_explicit", "logZ", "uniform", "bias_only"):
            return sdpa_joint_slots(q, keys, values, bias, mask)
        score = joint_score(q, keys, bias, mask)
        local = (score - score.logsumexp(-1, keepdim=True)).exp()
        exact_weight = score.logsumexp(-1).softmax(-1)
        if mode == "joint_explicit":
            p = score.flatten(-2).softmax(-1).view_as(score)
            with torch.autocast("cuda", enabled=False):
                out = sum(p[..., i, :] @ v.float() for i, v in enumerate(values))
                p_factor = local * exact_weight.unsqueeze(-1)
                mathematical = sum(p_factor[..., i, :] @ v.float() for i, v in enumerate(values))
            check["fp32_decomposition_max_abs"] = float((out - mathematical).abs().max())
            check["fp32_prob_max_abs"] = float((p - p_factor).abs().max())
            weight = p.sum(-1)
        else:
            if mode == "bias_only":
                weight = bias.float().softmax(-1)
            elif mode == "uniform":
                weight = torch.full_like(exact_weight, 1 / len(keys))
            else:
                weight = exact_weight
            y = torch.stack([local[..., i, :].to(v.dtype) @ v for i, v in enumerate(values)], dim=-2)
            out = (y * weight.to(y.dtype).unsqueeze(-1)).sum(-2)
        if mode in ("joint_explicit", "logZ"):
            native, _ = sdpa_joint_slots(q, keys, values, bias, mask)
            check["kernel_max_abs"] = float((out - native.float()).abs().max())
            check["kernel_relative_rms"] = float((out.float() - native.float()).norm() / native.float().norm())
        return out.to(q.dtype), weight.to(q.dtype)

    def q_change(xn, cos, sin, wq_lin, loop_t, role="body"):
        nonlocal current_loop, n_sdpa
        current_loop, n_sdpa = loop_t, 0
        if loop_t == 9 and mode in ("body_q", "body_qo"):
            wq_lin = model.attn_body.wq
        return saved_q(xn, cos, sin, wq_lin, loop_t=loop_t, role=role)

    def raw_value_change(q, k, v, *args, **kwargs):
        nonlocal n_sdpa
        n_sdpa += 1
        if mode == "raw_value_donor" and current_loop == 9 and n_sdpa == 1:
            v = v.roll(len(v) // 2, dims=0)
            check["intervened"] = True
        return original_sdpa(q, k, v, *args, **kwargs)

    def o_change(_module, inputs, output):
        nonlocal n_out
        n_out += 1
        if n_out != last or mode not in ("body_o", "body_qo", "body_o_equal_norm"):
            return output
        replaced = model.attn_body.o(inputs[0])
        if mode == "body_o_equal_norm":
            gain = output.float().norm(dim=-1, keepdim=True) / replaced.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            replaced = (replaced.float() * gain).to(output.dtype)
        return replaced

    def raw_change(_module, _inputs, output):
        nonlocal n_raw
        n_raw += 1
        if n_raw == model.n_loops - 1:
            if mode == "raw_zero":
                return torch.zeros_like(output)
            if mode == "raw_donor":
                return output.roll(len(output) // 2, dims=0)
        return output

    def gate_change(_module, _inputs, output):
        nonlocal n_gate
        n_gate += 1
        if n_gate == last:
            if mode == "gate_identity":
                return torch.full_like(output, 16)
            if mode == "gate_mean":
                return torch.logit(gate_mean.clamp(1e-5, 1 - 1e-5)).view(1, 1, -1).expand_as(output)
        return output

    namespace["sdpa_joint_slots"] = patched
    h1 = model.yn_raw.register_forward_hook(raw_change)
    h2 = read_gate.register_forward_hook(gate_change)
    h3 = model.extra_wo[-1].register_forward_hook(o_change)
    try:
        with patch.object(model, "_proj_q", q_change), patch.object(F, "scaled_dot_product_attention", raw_value_change):
            yield check
    finally:
        h3.remove()
        h2.remove()
        h1.remove()
        namespace["sdpa_joint_slots"] = sdpa_joint_slots


def attention_stats(data, positions, mask, focal=None, softcap=None):
    q, keys, bias = data
    score = joint_score(q, keys, bias, mask).index_select(-3, positions)
    if softcap:
        hot = softcap * torch.tanh(score / softcap)
        score = torch.where(score.isfinite(), hot, score)
    p = score.flatten(-2).softmax(-1)
    entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
    support = score.isfinite().sum((-1, -2))
    support_tokens = support / len(keys)
    distance = (positions[:, None] - torch.arange(q.size(-2), device=q.device)[None]).clamp_min(0)
    time_prob = p.reshape_as(score).sum(-2)
    time_entropy = -(time_prob * time_prob.clamp_min(1e-30).log()).sum(-1)
    return [float(entropy.mean()), float((entropy / support.clamp_min(2).log()).mean()),
            float((time_prob * distance).sum(-1).mean()),
            float((time_prob / time_prob.amax(-1, keepdim=True).clamp_min(1e-9)).sum(-1).mean()),
            float(support_tokens.float().mean()), float((time_entropy / support_tokens.clamp_min(2).log()).mean()), float(focal.float().mean()) if focal is not None else None]


def batch_exits_and_states(h, get_logits, target, native):
    prev_h, prev_p = None, None
    views = []
    for s in [*h, None]:
        if s is None:
            logits = native
            stable = l2 = np.full(target.shape, np.nan, dtype=np.float32)
        else:
            logits = get_logits(s)
            stable = cpu(F.cosine_similarity(s, prev_h, dim=-1)) if prev_h is not None else np.full(target.shape, np.nan)
            l2 = cpu(-(s - prev_h).norm(dim=-1) / prev_h.norm(dim=-1).clamp_min(1e-8)) if prev_h is not None else np.full(target.shape, np.nan)
        lp, loss = logits_loss(logits, target)
        p = lp.exp()
        variation = cpu(-.5 * (p - prev_p).abs().sum(-1)) if prev_p is not None else np.full(target.shape, np.nan)
        views.append({"correct": cpu(lp.argmax(-1).eq(target)), "nll": cpu(loss), "confidence": cpu(p.amax(-1)),
                      "cosine": stable, "relative_l2": l2, "negative_tv": variation})
        prev_h, prev_p = s, p
    return views


def exit_results(history, band, valid, which):
    n = len(valid) // 2
    end = history[-1]
    early = history[which]
    test = valid[n:]
    final_correct = end["correct"][n:]
    final_ce = end["nll"][n:]
    results = {"loop_zero_based": which, "heldout_n": int(test.sum()), "final_accuracy": float(final_correct[test].mean()),
               "final_ce": float(final_ce[test].mean()), "comparisons": []}
    prng = np.random.default_rng(319)
    random_dev = prng.uniform(size=valid[:n].shape)
    random_test = prng.uniform(size=test.shape)
    for metric in ("cosine", "relative_l2", "confidence", "negative_tv", "random", "forced"):
        dev = early[metric][:n] if metric in early else random_dev
        score = early[metric][n:] if metric in early else random_test
        for objective in ((1.,) if metric == "forced" else (.25, .5)):
            threshold = np.quantile(dev[valid[:n]], 1 - objective)
            budget = np.zeros_like(test)
            flat = np.flatnonzero(test)
            best = flat[np.argsort(-score[test], kind="stable")[:round(objective * test.sum())]]
            budget.flat[best] = True
            assert budget.sum() == len(best)
            selected = test if metric == "forced" else (score >= threshold) & test
            tail = test & (band[n:] == band.max())
            for policy, pick in (("development_threshold", selected), ("exact_budget", budget)):
                results["comparisons"].append({
                    "metric": metric, "policy": policy, "target_coverage": objective, "threshold": float(threshold),
                    "exit_n": int(pick.sum()), "coverage": float(pick.sum() / test.sum()),
                    "exit_wrong": int((pick & (early["correct"][n:] == 0)).sum()),
                    "exit_wrong_final_right": int((pick & (early["correct"][n:] == 0) & (final_correct == 1)).sum()),
                    "exit_disagree_in_correctness": int((pick & (early["correct"][n:] != final_correct)).sum()),
                    "change_accuracy": interval(pick * (early["correct"][n:] - final_correct), test),
                    "change_ce": interval(pick * (early["nll"][n:] - final_ce), test),
                    "change_ce_tail": interval(pick * (early["nll"][n:] - final_ce), tail),
                })
    return results


def topic_probe(model, kind, batches, output):
    if kind == "K1":
        panel, info = topic_panels(N8, KDATA, per_category=32, length=128)
    else:
        from tokenizers import Tokenizer
        enc = Tokenizer.from_file("/data/share/gpt2/gpt2tokenizer.json")
        panel, info = {}, {"splits": {}}
        for part in ("fit", "test"):
            lines = [json.loads(l) for l in (N8 / (part + ".jsonl")).open()]
            classes = sorted({v["category"] for v in lines})
            ids, found, group, samples = [], [], set(), []
            tail = enc.encode(SUFFIXES[part][0]).ids
            for label, cls in enumerate(classes):
                pool = [v for v in lines if v["category"] == cls]
                n = 0
                for item in pool:
                    gid = item["source_group_id"]
                    body = enc.encode(item["text"]).ids[:128 - len(tail)]
                    if len(body) != 128 - len(tail) or gid in group:
                        continue
                    n += 1
                    ids.append(body + tail)
                    found.append(label)
                    samples.append(item["sample_id"])
                    group.add(gid)
                    if n == 32:
                        break
            panel[part] = {"matched": np.asarray(ids), "matched_label": np.asarray(found)}
            info["splits"][part] = {"sample_ids": samples, "source_groups": sorted(group)}
        assert not set(info["splits"]["fit"]["source_groups"]) & set(info["splits"]["test"]["source_groups"])
        info["categories"] = classes
    if not panel:
        raise RuntimeError(info)
    put(output / "topic_panel.json", info)
    features = {}
    for part in ("fit", "test"):
        h = []
        data = panel[part]["matched"]
        for start in range(0, len(data), batches):
            ids = tensor(data[start:start + batches])
            if kind == "K1":
                tmp = {}
                def obs(event, loop, **v):
                    if event == "state":
                        tmp[loop] = v["after_ffn"][:, -2]
                model.observer = obs
                model.forward_body(ids)
                model.observer = None
                h.append(cpu(torch.stack(list(tmp.values()), dim=1)))
            else:
                snaps, _ = r4_snapshots(model, ids)
                h.append(cpu(torch.stack([s[-1][:, -2] for s in snaps], dim=1)))
        features[part] = np.concatenate(h)
    train, test = features["fit"], features["test"]
    a, b = [panel[p]["matched_label"] for p in ("fit", "test")]
    permutations = [np.random.default_rng(550 + j).permutation(a) for j in range(8)]
    table, predictions = [], []
    for t in range(train.shape[1]):
        predicted = probe(train[:, t], a, test[:, t], b)
        null = [float((probe(train[:, t], perm, test[:, t], b) == b).mean()) for perm in permutations]
        predictions.append(predicted)
        table.append({"loop": t, "accuracy": interval((predicted == b).astype(float)),
                      "permuted": float(np.mean(null)), "permuted_range": [min(null), max(null)],
                      "gain_from_loop0": interval((predicted == b).astype(float) - (predictions[0] == b)),
                      "fit_n": len(a), "test_n": len(b)})
    put(output / "H01_topic.json", table)
    np.savez_compressed(output / "topic_predictions.npz", fit=a, label=b,
                        pred=np.stack(predictions))
    print(kind, "topic panel complete", len(a), len(b), flush=True)


def second_target(h, ids, pos, band_ids, valid):
    half = len(ids) // 2
    pair = ids[:, pos] * 65536 + ids[:, pos + 1]
    train_counts = np.unique(pair[:half][valid[:half]], return_counts=True)
    keep = train_counts[0][np.argsort(train_counts[1])[-24:]]
    use = np.isin(pair, keep) & valid
    target = band_ids[ids[:, pos + 2]]
    target = (target == band_ids.max()).astype(int)
    a, b = use[:half], use[half:]
    if a.sum() < 40 or b.sum() < 40 or len(np.unique(target[:half][a])) < 2:
        return {"status": "insufficient", "fit_n": int(a.sum()), "test_n": int(b.sum())}
    nuisance = np.eye(len(keep), dtype=np.float32)[(pair[..., None] == keep).argmax(-1)]
    y1, y2 = target[:half][a], target[half:][b]
    null = probe(nuisance[:half][a], y1, nuisance[half:][b], y2)
    results = {"fit_n": int(a.sum()), "test_n": int(b.sum()), "test_tail_prevalence": float(y2.mean()),
               "token_pair_only": float((null == y2).mean()), "by_loop": []}
    for i in range(h.shape[1]):
        f = np.concatenate([nuisance, h[:, i]], -1)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.015, max_iter=350))
        model.fit(f[:half][a], y1)
        hit = model.predict(f[half:][b])
        acc = np.zeros_like(b, dtype=float)
        acc[b] = (hit == y2).astype(float) - (null == y2).astype(float)
        p = model.predict_proba(f[half:][b])[:, 1].clip(1e-9, 1 - 1e-9)
        from sklearn.metrics import roc_auc_score
        results["by_loop"].append({"loop": i, "accuracy": float((hit == y2).mean()),
                                   "increment": interval(acc, b),
                                   "auc": float(roc_auc_score(y2, p)) if len(np.unique(y2)) == 2 else None})
    return results


def routing_prefix(model, data, docs, output, batch):
    pairs, meta = prefix_pairs(data[:, :128], docs[:, :128], 64, suffix=24)
    measures = defaultdict(list)
    for start in range(0, len(pairs), batch):
        ids = tensor(pairs[start:start + batch])
        results = {}
        def recorder(event, loop, **v):
            if event == "route" and loop in (6, 9):
                shape = (len(ids), ids.shape[-1], -1)
                probs = v["probs"].reshape(shape)[:, -2]
                idx = v["idx"].reshape(shape)[:, -2]
                c = v["history_context"][:, -2]
                results[loop] = probs, idx, c
        model.observer = recorder
        model.forward_body(ids)
        model.observer = None
        for t, (p, idx, context) in results.items():
            overlap = idx[::2, :, None].eq(idx[1::2, None, :]).any(-1).float().mean(-1)
            values = torch.stack((.5 * (p[::2] - p[1::2]).abs().sum(-1), overlap,
                                  F.cosine_similarity(context[::2], context[1::2], -1)), dim=-1)
            measures[t].append(cpu(values))
    put(output / "H05_prefix.json", {"panel": meta, "measures": {
        t: dict(zip(("route_total_variation", "top4_overlap", "history_cosine"),
                    [interval(col) for col in np.concatenate(values).T]))
        for t, values in measures.items()}})
    np.savez_compressed(output / "prefix_by_pair.npz",
                        **{f"L{t}": np.concatenate(values) for t, values in measures.items()})


def natural(model, kind, output, rows, batch):
    n = 128
    if kind == "K1":
        source = np.load(KDATA / "val.npy", mmap_mode="r")
        doc_ids = np.load(KDATA / "val_doc_ids.npy", mmap_mode="r")
        row_ids = unique_document_rows(source, doc_ids, rows)
        data = np.asarray(source[row_ids][:, :n])
        bands = np.load(KDATA / "tok_bucket.npy")
        routing_prefix(model, source, doc_ids, output, batch)
        valid_all = data > 0
        # Correct for constructed stream boundaries without changing K1's native mask.
        sampled_docs = np.asarray(doc_ids[row_ids][:, :n])
    else:
        sequences = TokenSequences(str(RDATA), "heldout", 4096)
        row_ids = np.linspace(0, len(sequences) - 1, num=rows, dtype=int)
        data = sequences.get(row_ids)[:, :n].numpy()
        bands = np.asarray([4, 2, 0, -1, -2])[np.load(RDATA / "target_groups.npy")]
        valid_all = data != model.cfg.eot_token
        sampled_docs = np.cumsum(data == model.cfg.eot_token, axis=1)
    rows = len(data)
    assert rows % 2 == 0
    pos = np.arange(19, 123, 5)
    pt = tensor(pos)
    y = data[:, pos + 1]
    b = bands[y]
    valid = valid_all[:, pos + 1] & (sampled_docs[:, pos] == sampled_docs[:, pos + 1])
    valid2 = valid & valid_all[:, pos + 2] & (sampled_docs[:, pos] == sampled_docs[:, pos + 2])
    views = defaultdict(lambda: defaultdict(list))
    states, attn, neighbors = [], defaultdict(list), defaultdict(list)
    alternatives = defaultdict(list)
    parity = []
    gate_mean = None
    # A separate development subset defines the constant gate.
    if kind == "K1":
        gates = []
        def observe_gate(event, loop, **v):
            if event == "kv" and loop == 9:
                gates.append(v["semantic_gate"].mean((0, 1)))
        model.observer = observe_gate
        for start in range(0, min(rows // 2, 64), batch):
            model.forward_body(tensor(data[start:start + batch]))
        model.observer = None
        gate_mean = torch.stack(gates).mean(0)
        np.save(output / "gate_development_mean.npy", cpu(gate_mean))

    for start in range(0, rows, batch):
        ids = tensor(data[start:start + batch])
        target = ids[:, pt + 1]
        if kind == "R4":
            s, mask = r4_snapshots(model, ids)
            h = [x[-1] for x in s]
            decode = lambda z: model.head(model.ln_o(z))
            native = decode(h[-1][:, pt])
            if start == 0:
                parity.append(float((native - model(ids, 4)[:, pt]).abs().max()))
            s_end, q, k, v, _ = s[-1]
            for name, k_new, v_new in (("previous_key", s[-2][2], v), ("previous_value", k, s[-2][3]),
                                       ("previous_both", s[-2][2], s[-2][3]), ("entry_value", k, s[0][3])):
                altered = F.scaled_dot_product_attention(q, k_new, v_new, attn_mask=mask).squeeze(1)
                result = decode(r4_finish(model, s_end, altered)[:, pt])
                alternatives[name].append(cpu(logits_loss(result, target)[1]))
            for t, (_, q, k, _, _) in enumerate(s):
                attn[t].append(attention_stats((q, [k], None), pt, mask))
        else:
            state = {}
            def observer(event, loop, **v):
                if event == "state":
                    state[loop] = v["after_ffn"]
                elif event == "kv":
                    attn[loop].append(attention_stats((v["query"], v["keys"], v["bias"]), pt,
                        v["mask"], v["focal_scale"], model.l0_softcap if loop == 0 else None))
            model.observer = observer
            native = k1_ce(model, ids, pt)
            model.observer = None
            h = list(state.values())
            decode = lambda z: model.head(model.nf(z))
            if start == 0:
                parity.append(float((native - model(ids)[0][:, pt]).abs().max()))
            for name in ("raw_zero", "raw_donor", "uniform", "bias_only", "gate_identity", "gate_mean",
                         "joint_explicit", "logZ", "body_q", "body_o", "body_qo", "body_o_equal_norm"):
                if name in ("joint_explicit", "logZ") and start != 0:
                    continue
                with k1_last_change(model, name, gate_mean) as checks:
                    result = k1_ce(model, ids, pt)
                if name in ("joint_explicit", "logZ"):
                    parity.append({name: {**checks, "logit_max_abs": float((result - native).abs().max())}})
                else:
                    alternatives[name].append(cpu(logits_loss(result, target)[1]))
        for t, z in enumerate(h):
            neighbors[t].append(cpu(F.cosine_similarity(z[:, pt], z[:, pt + 4], dim=-1)))
        thin = [z[:, pt] for z in h]
        states.append(cpu(torch.stack(thin, dim=1)))
        for t, d in enumerate(batch_exits_and_states(thin, decode, target, native)):
            for metric, values in d.items():
                views[t][metric].append(values)
        if start % (batch * 6) == 0:
            print(kind, "natural rows", start + len(ids), "/", rows, flush=True)
    h = np.concatenate(states)
    history = [{metric: np.concatenate(v) for metric, v in record.items()} for _, record in sorted(views.items())]
    base = history[-1]["nll"]
    rest = {name: np.concatenate(v) for name, v in alternatives.items()}
    summary = {}
    for name, values in rest.items():
        summary[name] = {"all": interval(values - base, valid),
                         "least_frequent": interval(values - base, valid & (b == b.max())),
                         "most_frequent": interval(values - base, valid & (b == 0))}
    if kind == "R4":
        summary["KV_interaction"] = interval(rest["previous_both"] - rest["previous_key"] - rest["previous_value"] + base, valid)
    if kind == "K1":
        summary["QO_interaction"] = interval(rest["body_qo"] - rest["body_q"] - rest["body_o"] + base, valid)
        summary["QO_weight_cosine"] = {
            tag: float(F.cosine_similarity(early.weight.flatten(), late.weight.flatten(), dim=0))
            for tag, early, late in (("Q", model.attn_body.wq, model.extra_wq[-1]),
                                     ("O", model.attn_body.o, model.extra_wo[-1]))}
    focus = [{"loop": t, **dict(zip(("entropy", "normalized_entropy", "distance", "inverse_max_at_position",
                                   "allowed_positions", "normalized_position_entropy", "focal_scale"),
                                  [float(np.mean(x)) if x[0] is not None else None for x in zip(*v)]))}
             for t, v in sorted(attn.items())]
    put(output / "natural_receipt.json", {"indices": row_ids.tolist(), "observed_positions": pos.tolist(),
        "parity": parity, "data": str(KDATA if kind == "K1" else RDATA), "lowest_band": int(b.max()),
        "highest_measured_band": 0, "valid_targets": int(valid.sum())})
    put(output / "H01_natural.json", {"focus": focus,
        "neighbors_lag4": [interval(np.concatenate(v), sampled_docs[:, pos] == sampled_docs[:, pos + 4])
                           for _, v in sorted(neighbors.items())],
        "current": label_readouts(h, data[:, pos]),
        "previous": label_readouts(h, data[:, pos - 1], sampled_docs[:, pos] == sampled_docs[:, pos - 1])})
    put(output / "H02_H04_H11.json", summary)
    put(output / "H09_early_exit.json", exit_results(history, b, valid, which=5 if kind == "K1" else 1))
    put(output / "H08_two_ahead.json", second_target(h, data, pos, bands, valid2))
    np.savez_compressed(output / "natural_scores.npz", base=base, final_correct=history[-1]["correct"], targets=y, target_band=b, valid=valid,
        **rest, **{f"early_{metric}": values for metric, values in history[5 if kind == "K1" else 1].items()})
    print(kind, "natural complete", flush=True)


def raw_value_donor(model, output, batch):
    base_output = np.load(output.parent / "frozen_k1_review/natural_scores.npz")
    recorded = json.loads((output.parent / "frozen_k1_review/natural_receipt.json").read_text())
    val = np.load(KDATA / "val.npy", mmap_mode="r")
    data = np.asarray(val[recorded["indices"], :128])
    pt = tensor(recorded["observed_positions"])
    valid = base_output["valid"]
    band = base_output["target_band"]
    variables = defaultdict(list)
    replay = {}
    for start in range(0, len(data), batch):
        ids = tensor(data[start:start + batch])
        target = ids[:, pt + 1]
        if start == 0:
            stock_a = model(ids)[0][:, pt]
            stock_b = model(ids)[0][:, pt]
            clean = k1_ce(model, ids, pt)
            replay = {"stock_repeat_logit_max": float((stock_a - stock_b).abs().max()),
                      "stock_vs_probe_logit_max": float((stock_a - clean).abs().max()),
                      "stock_repeat_nll_mean_abs": float((logits_loss(stock_a, target)[1] -
                                                         logits_loss(stock_b, target)[1]).abs().mean()),
                      "stock_vs_probe_nll_mean_abs": float((logits_loss(stock_a, target)[1] -
                                                          logits_loss(clean, target)[1]).abs().mean())}
        for mode in ("clean", "raw_zero", "raw_donor", "raw_value_donor"):
            with k1_last_change(model, mode) as check:
                result = k1_ce(model, ids, pt)
            if mode == "raw_value_donor" and not check.get("intervened"):
                raise RuntimeError("raw Value intervention not called")
            variables[mode].append(cpu(logits_loss(result, target)[1]))
    actual = {k: np.concatenate(v) for k, v in variables.items()}
    raw = actual["clean"]
    report = {"repeated_baseline": replay, "conditions": {}}
    for name, values in actual.items():
        report["conditions"][name] = {"all": interval(values - raw, valid),
                                     "least_frequent": interval(values - raw, valid & (band == band.max())),
                                     "most_frequent": interval(values - raw, valid & (band == 0))}
    put(output / "H02_value_donor.json", report)
    np.savez_compressed(output / "by_position.npz", **actual)
    print("K1 direct Value donor complete", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("K1", "R4"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=192)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--panel", choices=("all", "natural", "topic", "value_donor"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model, state = (k1_load if args.kind == "K1" else r4_load)(args.checkpoint)
    receipt = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "state": state, "kind": args.kind, "batch": args.batch, "rows_requested": args.rows,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "precision": "bfloat16 autocast with fp32 probabilities/CE", "completed": False}
    put(args.output / "receipt.json", receipt)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if args.panel == "value_donor":
            if args.kind != "K1":
                raise ValueError("the direct Value donor requires the K1 raw path")
            raw_value_donor(model, args.output, args.batch)
        if args.panel in ("all", "natural"):
            natural(model, args.kind, args.output, args.rows, args.batch)
        if args.panel in ("all", "topic"):
            topic_probe(model, args.kind, args.batch, args.output)
    put(args.output / "receipt.json", {**receipt, "completed": True, "seconds": time.monotonic() - start,
                                       "source_sha256": sha256(__file__)})


if __name__ == "__main__":
    main()
