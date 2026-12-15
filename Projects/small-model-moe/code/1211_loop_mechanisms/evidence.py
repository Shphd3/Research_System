"""Read and perturb causal Loop memory on order-swapped Wikipedia evidence pairs."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from frozen import (DEVICE, EXPERIMENTS, KDATA, cpu, interval, k1_ce, k1_load,
                    load_encoder, put, r4_finish, r4_load, r4_snapshots, sha256, tensor)

SOURCE = EXPERIMENTS / "1210_common_tail_attention_overlap/panel/panel.jsonl"
_NATIVE_SDPA = F.scaled_dot_product_attention
ARMS = ("identity", "deep_past_k", "deep_past_kv", "deep_norm_k", "shuffled_deep_k",
        "mapped_deep_k", "without_common", "without_random", "without_matched_random")


def copy_source():
    rng = np.random.default_rng(2106)
    names = ["Alice", "Bob", "John", "Mary", "Peter", "Sarah", "Tom", "David", "Frank", "Lucy"]
    labels = [("red", "blue", "green", "white", "black", "yellow", "silver", "gold"),
              ("Paris", "London", "Rome", "Berlin", "Boston", "Tokyo", "Madrid", "Chicago")]
    templates = ("{name}'s favorite color is{answer}", "{name} lives in{answer}")
    filler = " The museum opened last spring. Several visitors walked through the garden. The lights went out before midnight."
    seen = set()
    for split, total, long in (("common_fit", 96, False), ("common_eval", 128, False), ("tail_eval", 128, True)):
        i = 0
        while i < total:
            prop = int(rng.integers(2))
            n1, n2 = rng.choice(names, 2, replace=False).tolist()
            a1, a2 = rng.choice(labels[prop], 2, replace=False).tolist()
            key = prop, tuple(sorted((n1, n2))), tuple(sorted((a1, a2)))
            if key in seen:
                continue
            seen.add(key)
            first = templates[prop].format(name=n1, answer=" " + a1) + "."
            second = templates[prop].format(name=n2, answer=" " + a2) + "."
            query = templates[prop].format(name=n1, answer="")
            fact = f"{split}:{i}"
            for order in (0, 1):
                left, right = (second, first) if order else (first, second)
                mid = filler if long else ""
                prompt = left + mid + " " + right + " " + query
                def item(name, sentence, answer, offset):
                    at = sentence.rindex(answer)
                    return {"subject": name, "sentence": sentence, "answer": answer,
                            "span": [at, at + len(answer)], "question": query, "page_id": f"{fact}/{offset}"}
                yield {"prompt": prompt, "fact": fact, "group": fact, "stratum": prop, "split": split,
                       "order": order, "target": item(n1, first, a1, 1), "competitor": item(n2, second, a2, 2)}
            i += 1


def make_panel(kind, task='answer'):
    if kind == "K1":
        tokenizer, remap = load_encoder(KDATA)
        pad = 0
    else:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file("/data/share/gpt2/gpt2tokenizer.json")
        remap = np.arange(50257)
        pad = 50256
    dropped = Counter()
    parsed = {}
    def original():
        with SOURCE.open() as stream:
            yield from (json.loads(line) for line in stream)
    for row in copy_source() if task == "copy" else original():
        prompt = row["prompt"]
        if task == "passage":
            first_text, second_text = [row[field]["sentence"] for field in (
                ("competitor", "target") if row["order"] else ("target", "competitor"))]
            prompt = (f"Passage A: {first_text}\nPassage B: {second_text}\n"
                      f"Question: {row['target']['question']}\nThe passage containing the answer is Passage")
            target_code = "B" if row["order"] else "A"
        else:
            target_code = None
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        ids = np.asarray(prefix.ids)
        first = len(ids)
        if first > 240:
            dropped["prefix_longer_than_240"] += 1
            continue
        answers, evidence = [], []
        for candidate, field in enumerate(("target", "competitor")):
            text = row[field]
            loc = prompt.index(text["sentence"])
            start, end = [loc + i for i in text["span"]]
            evidence.append([i for i, (lo, hi) in enumerate(prefix.offsets) if hi > start and lo < end])
            answer = text["answer"] if target_code is None else (target_code if candidate == 0 else (
                "B" if target_code == "A" else "A"))
            whole = np.asarray(tokenizer.encode(prompt + " " + answer, add_special_tokens=False).ids)
            if not np.array_equal(whole[:first], ids) or len(whole) <= first or not evidence[-1]:
                break
            answers.append(remap[whole])
        if len(answers) != 2:
            dropped["tokenization_boundary"] += 1
            continue
        if any(np.any(ids_[first:] == pad) for ids_ in answers):
            dropped["answer_compact_unk"] += 1
            continue
        if np.array_equal(answers[0][first:], answers[1][first:]):
            dropped["identical_candidates"] += 1
            continue
        row["tokens"] = answers
        row["anchor"] = first - 1
        row["regions"] = evidence
        parsed[row["fact"], row["order"]] = row
    pairs = []
    for (fact, order), row in parsed.items():
        if order == 0 and (fact, 1) in parsed:
            pairs.extend((row, parsed[(fact, 1)]))
    dropped["other_order_absent"] = len(parsed) - len(pairs)
    return pairs, pad, dict(dropped)


def make_batch(panel, pad, labels=2):
    rows = [(row, row["tokens"][i]) for row in panel for i in range(labels)]
    length = max(len(x) for _, x in rows)
    ids = np.full((len(rows), length), pad, dtype=np.int64)
    use = np.zeros((len(rows), length), dtype=bool)
    anchor, cuts = [], []
    for i, (record, x) in enumerate(rows):
        ids[i, :len(x)] = x
        anchor.append(record["anchor"])
        cuts.append(record["regions"])
        use[i, record["anchor"]:len(x) - 1] = True
    return tensor(ids), tensor(anchor), torch.as_tensor(use, device=DEVICE), cuts


def k1_snapshots(model, ids):
    items = {}
    def observe(event, loop, **values):
        if event == "kv" and loop in (1, 9):
            items[loop] = values
    model.observer = observe
    try:
        model.forward_body(ids)
    finally:
        model.observer = None
    a, b = items[1], items[9]
    return a["query"], a["keys"][0], a["values"][0], b["query"], b["bank_keys"][-1], b["bank_values"][-1]


def fit_geometry(model, kind, panel, pad, batch):
    fit = [row for row in panel if row["split"] == "common_fit" and row["order"] == 0]
    banks, later, relevant = [], [], []
    for start in range(0, len(fit), batch):
        ids, anchors, _, cuts = make_batch(fit[start:start + batch], pad, labels=1)
        if kind == "K1":
            _, k, _, _, k_late, _ = k1_snapshots(model, ids)
        else:
            snapshots, _ = r4_snapshots(model, ids)
            k, k_late = snapshots[1][2], snapshots[-1][2]
        for i, (a, spans) in enumerate(zip(anchors.tolist(), cuts)):
            ix = np.arange(1, a, 3, dtype=int).tolist()
            banks.append(k[i, :, ix].float())
            later.append(k_late[i, :, ix].float())
            relevant.append(k[i, :, spans[0]].mean(-2).float())
    with torch.autocast("cuda", enabled=False):
        early = torch.cat(banks, dim=1)
        deep = torch.cat(later, dim=1)
        gram = deep.transpose(-1, -2) @ deep
        d = gram.size(-1)
        eye = torch.eye(d, device=DEVICE)
        lam = gram.diagonal(dim1=-1, dim2=-2).mean(-1) * .02
        maps = torch.linalg.solve(gram + lam[:, None, None] * eye,
                                  deep.transpose(-1, -2) @ early)
        err = (deep @ maps - early).square().mean().sqrt()
        relative = err / early.square().mean().sqrt()
        fit_basis = torch.stack(relevant, dim=1)
        _, sv, vh = torch.linalg.svd(fit_basis, full_matrices=False)
        basis = vh[:, :8].transpose(-1, -2).contiguous()
        g = torch.Generator(device=DEVICE).manual_seed(337)
        random = torch.randn(basis.shape, generator=g, device=DEVICE)
        random, _ = torch.linalg.qr(random, mode="reduced")
    return {"map": maps, "common": basis, "random": random, "fit": len(fit), "tokens": early.size(1),
            "relative_fit_error": float(relative), "common_top8_energy": (sv[:, :8].square().sum(-1) /
            sv.square().sum(-1)).tolist()}


def dot(q, k):
    return q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.size(-1))


def collect_regions(score, prob, anchors, regions):
    stats = []
    for i, p in enumerate(anchors.tolist()):
        target, other = regions[i]
        s = score[i, :, p]
        q = prob[i, :, p]
        stats.append(torch.stack(((s[:, target].mean() - s[:, other].mean()),
                                  q[:, target].sum(-1).mean() - q[:, other].sum(-1).mean(),
                                  q[:, target].sum(-1).mean(), q[:, other].sum(-1).mean())))
    return torch.stack(stats)


def attention(q, k, v, bank, arm, anchors, geometry, mask, regions):
    lateq, latek, latev = bank
    native_mask = mask
    t = k.shape[-2]
    if mask is None:
        mask = torch.ones((1, 1, t, t), device=DEVICE, dtype=torch.bool).tril()
    with torch.autocast("cuda", enabled=False):
        score0 = dot(q, k)
        square = torch.eye(t, device=DEVICE, dtype=torch.bool)
        past = mask & ~square
        row = torch.arange(t, device=DEVICE).view(1, 1, t, 1)
        used = (row >= anchors.view(-1, 1, 1, 1))
        score = score0
        proj = geometry["common"]
        common = dot(q.float() @ proj, k.float() @ proj)
        normal = latek.float() * k.float().norm(dim=-1, keepdim=True) / latek.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if arm in ("deep_past_k", "deep_past_kv"):
            alternate = dot(q, latek)
            score = torch.where(past & used, alternate, score0)
        elif arm in ("deep_norm_k", "mapped_deep_k", "shuffled_deep_k"):
            if arm == "mapped_deep_k":
                substitute = latek.float() @ geometry["map"]
            elif arm == "shuffled_deep_k":
                stream = torch.arange(t, device=DEVICE).expand(len(k), -1)
                move = (stream + anchors[:, None] // 2) % anchors[:, None].clamp_min(1)
                order = torch.where(stream < anchors[:, None], move, stream)
                substitute = latek.gather(2, order[:, None, :, None].expand_as(latek))
            else:
                substitute = normal
            score = torch.where(past & used, dot(q, substitute), score0)
        elif arm == "without_common":
            score = torch.where(past & used, score0 - common, score0)
        elif arm in ("without_random", "without_matched_random"):
            proj = geometry["random"]
            random = dot(q.float() @ proj, k.float() @ proj)
            if arm == "without_matched_random":
                common_norm = torch.where(past, common, 0).norm(dim=-1, keepdim=True)
                random_norm = torch.where(past, random, 0).norm(dim=-1, keepdim=True)
                random = random * (common_norm / random_norm.clamp_min(1e-8))
            score = torch.where(past & used, score0 - random, score0)
        p = score.masked_fill(~mask, -torch.inf).softmax(-1)
        if arm == "deep_past_kv":
            altered = torch.where(past, p, 0) @ latev.float() + torch.where(past, 0, p) @ v.float()
            out = torch.where(used, altered, p @ v.float())
        else:
            out = p @ v.float()
        diagnostics = collect_regions(score, p, anchors, regions)
        aux = None
        if arm == "identity":
            deep_score = dot(lateq, latek)
            p_deep = deep_score.masked_fill(~mask, -torch.inf).softmax(-1)
            base_extra = collect_regions(common, p, anchors, regions)[:, 0]
            deep_extra = collect_regions(deep_score, p_deep, anchors, regions)
            aux = torch.cat((base_extra.unsqueeze(-1), deep_extra), -1)
    native = _NATIVE_SDPA(q, k, v, attn_mask=native_mask, is_causal=native_mask is None)
    out = torch.where(used, out.to(v.dtype), native)
    return out, diagnostics, aux


def score_r4(model, ids, mask, snapshots, arm, anchors, geometry, regions, predict):
    q1, k1, v1 = snapshots[1][1:4]
    bank = snapshots[-1][1:4]
    altered, diag, aux = attention(q1, k1, v1, bank, arm, anchors, geometry, mask, regions)
    start = snapshots[1][0]
    out = r4_finish(model, start, altered.squeeze(1))
    out = model.layer(out, mask)
    out = model.layer(out, mask)
    logits = model.head(model.ln_o(out[predict]))
    return logits, diag, aux


def score_k1(model, ids, snapshots, arm, anchors, geometry, regions, predict):
    native = F.scaled_dot_product_attention
    last_loop, calls = -1, 0
    diagnostics = None
    old = model._proj_q

    def keep_loop(xn, cos, sin, proj, loop_t, role="body"):
        nonlocal last_loop, calls
        last_loop, calls = loop_t, 0
        return old(xn, cos, sin, proj, loop_t=loop_t, role=role)

    def alteration(q, k, v, *args, **kwargs):
        nonlocal calls, diagnostics
        calls += 1
        if last_loop == 1 and calls == 2:
            out, d, a = attention(q, k, v, snapshots[3:], arm, anchors, geometry,
                                   kwargs.get("attn_mask"), regions)
            diagnostics = d, a
            return out
        return native(q, k, v, *args, **kwargs)

    with patch.object(model, "_proj_q", keep_loop), patch.object(F, "scaled_dot_product_attention", alteration):
        h, _, info = model.forward_body(ids)
        z = model._read_only_pass(h + model.ahead_emb.weight[0].view(1, 1, model.d), info)
        logits = model.head(model.nf(z[predict]))
    if diagnostics is None:
        raise ValueError("Failed to intercept the early semantic path")
    return logits, *diagnostics


def collect_ce(logits, ids, use):
    rows, cols = use.nonzero(as_tuple=True)
    targets = ids[rows, cols + 1]
    token_loss = F.cross_entropy(logits.float(), targets, reduction="none")
    loss = token_loss.new_zeros(len(ids)).scatter_add_(0, rows, token_loss)
    count = use.sum(1)
    first = use & (use.int().cumsum(-1) == 1)
    first_by_row = F.cross_entropy(logits[(first[rows, cols])].float(), ids[rows[first[rows, cols]], cols[first[rows, cols]] + 1], reduction="none")
    return cpu(torch.stack((loss, loss / count, first_by_row), -1))


def paired_summary(meta, results):
    lookup = defaultdict(list)
    for i, item in enumerate(meta):
        cluster = item["group"]
        lookup[cluster].append(i)
    selected = {part: [np.array(rows, dtype=int) for rows in lookup.values()
                       if any(meta[i]["split"] == part for i in rows)]
                for part in ("tail_eval", "common_eval")}
    a = results["identity"][:, 0, len(RESULT_FIELDS) - 5]
    reports = {}
    for arm, tensor_ in results.items():
        correct, wrong = tensor_[:, 0], tensor_[:, 1]
        base = results["identity"]
        margin = wrong[:, 0] - correct[:, 0]
        mean_margin = wrong[:, 1] - correct[:, 1]
        first_margin = wrong[:, 2] - correct[:, 2]
        base_margin = base[:, 1, 0] - base[:, 0, 0]
        base_mean = base[:, 1, 1] - base[:, 0, 1]
        reports[arm] = {}
        for part, groups in selected.items():
            rows = [g[np.asarray([meta[i]["split"] == part for i in g])] for g in groups]
            ix = np.concatenate(rows)
            def stat(values, condition=None):
                groups_ = [g if condition is None else g[condition[g]] for g in rows]
                groups_ = [g for g in groups_ if len(g)]
                if not groups_:
                    return interval(np.array([]))
                padded = np.zeros((len(groups_), max(map(len, groups_))))
                valid = np.zeros_like(padded, dtype=bool)
                for i, g in enumerate(groups_):
                    padded[i, :len(g)] = values[g]
                    valid[i, :len(g)] = True
                return interval(padded, valid)
            reports[arm][part] = {"prompts": len(ix), "paired_facts": len(ix) // 2,
                "margin": stat(margin), "mean_token_margin": stat(mean_margin),
                "delta_margin": stat(margin - base_margin), "delta_mean_token_margin": stat(mean_margin - base_mean),
                "first_token_accuracy": stat((first_margin > 0).astype(float)),
                "full_answer_accuracy": stat((margin > 0).astype(float)),
                "delta_full_answer_accuracy": stat((margin > 0).astype(float) - (base_margin > 0)),
                "correct_nll_delta": stat(correct[:, 0] - base[:, 0, 0]),
                "evidence_mass_margin": stat(correct[:, 4]), "evidence_mass_margin_change": stat(correct[:, 4] - base[:, 0, 4]),
                "evidence_score_margin": stat(correct[:, 3]),
                "a_positive": stat((a > 0).astype(float)),
                "a_mean": stat(a), "deep_native_score": stat(base[:, 0, 8]),
                "deep_native_mass_margin": stat(base[:, 0, 9]),
                "delta_margin_given_a_positive": stat(margin - base_margin, a > 0),
                "delta_margin_given_a_negative": stat(margin - base_margin, a < 0)}
    return reports


RESULT_FIELDS = ("total_ce", "mean_ce", "first_ce", "evidence_logit_difference", "evidence_mass_difference",
                 "true_evidence_mass", "false_evidence_mass", "A_true_minus_distractor",
                 "late_native_logit_difference", "late_native_mass_difference",
                 "late_native_true_mass", "late_native_false_mass")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("K1", "R4"), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--task", choices=("answer", "passage", "copy"), default="answer")
    args = ap.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model, state = (k1_load if args.kind == "K1" else r4_load)(args.checkpoint)
    all_rows, pad, dropped = make_panel(args.kind, args.task)
    rows = [r for r in all_rows if r["split"].endswith("_eval")]
    assert not {r["target"]["page_id"] for r in rows} & {
        r["target"]["page_id"] for r in all_rows if r["split"].endswith("_fit")}
    put(args.output / "panel.json", [{k: row[k] for k in ("fact", "group", "order", "split", "stratum",
                                                        "target", "competitor", "anchor", "regions")} for row in rows])
    result = defaultdict(list)
    stock_first = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fit = fit_geometry(model, args.kind, all_rows, pad, args.batch)
        put(args.output / "fit.json", {k: v for k, v in fit.items() if k not in ("map", "common", "random")})
        np.savez_compressed(args.output / "fit_arrays.npz", **{k: cpu(fit[k]) for k in ("map", "common", "random")})
        for start_row in range(0, len(rows), args.batch):
            ids, anchors, use, regions = make_batch(rows[start_row:start_row + args.batch], pad)
            if args.kind == "R4":
                bank, mask = r4_snapshots(model, ids)
            else:
                bank = k1_snapshots(model, ids)
            for arm in ARMS:
                if args.kind == "R4":
                    logits, diag, aux = score_r4(model, ids, mask, bank, arm, anchors, fit, regions, use)
                else:
                    logits, diag, aux = score_k1(model, ids, bank, arm, anchors, fit, regions, use)
                if start_row == 0 and arm == "identity":
                    native = model(ids, 4)[use] if args.kind == "R4" else model(ids)[0][use]
                    stock_first = {"logit_max_abs": float((native - logits).abs().max()),
                                   "loss_mean_abs": float(np.abs(collect_ce(native, ids, use) - collect_ce(logits, ids, use)).mean())}
                ce = collect_ce(logits, ids, use)
                extra = cpu(aux) if aux is not None else np.zeros((len(ids), 5))
                metrics = np.concatenate((ce, cpu(diag), extra), -1)
                result[arm].append(metrics.reshape(-1, 2, len(RESULT_FIELDS)))
            if start_row % (args.batch * 8) == 0:
                print(args.kind, "scored", start_row, "/", len(rows), flush=True)
    final = {key: np.concatenate(values) for key, values in result.items()}
    np.savez_compressed(args.output / "evidence_by_prompt.npz", **final)
    put(args.output / "metrics.json", paired_summary(rows, final))
    put(args.output / "receipt.json", {"checkpoint": str(args.checkpoint), "checkpoint_state": state,
        "checkpoint_sha256": sha256(args.checkpoint), "panel_sha256": sha256(SOURCE) if args.task != "copy" else sha256(args.output / "panel.json"),
        "source_sha256": sha256(__file__), "dropped_rows": dropped, "stock_parity": stock_first,
        "task": args.task, "test_prompts": len(rows), "columns": RESULT_FIELDS, "kind": args.kind, "batch": args.batch,
        "seconds": time.monotonic() - start, "precision": "bf16 body with fp32 attention replay",
        "device": torch.cuda.get_device_name(), "completed": True})
    print(args.kind, "evidence complete", flush=True)


if __name__ == "__main__":
    main()
