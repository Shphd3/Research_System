"""Extract verified contextual examples from frozen native token IDs and SAE activations.

Requires numpy and tokenizers. On the analysis host, supply the installed CPU
tokenizers package via PYTHONPATH=/data/250010109/dependency_packages/hf_transformers_qwen3.
"""
import argparse
import csv
import hashlib
import html
import re
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


EXPERIMENT = Path("/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis")
MODELS = {
    "qwen3": ("Qwen3-0.6B", Path("/data/250010109/model_cache/Qwen3-0.6B-Base-official/tokenizer.json")),
    "qwen35": ("Qwen3.5-2B", Path("/data/250010109/MoE_Router/experiments/1127_hier_teacher_50b/runtime/model/tokenizer.json")),
}
RANKS_LOW = (29, 30, 31, 32)
RANKS_HIGH = (1, 2)
SENSITIVE = re.compile(
    r"@|https?://|www\.|\b(?:\d{1,3}\.){3}\d{1,3}\b|\b\d{3}[ -]\d{3}[ -]\d{4}\b|"
    r"\b\d{5,}\b|\b\d+\s+(?:[\w'-]+\s+){1,4}(?:Street|Road|Avenue|Drive|Lane|Blvd)\b|"
    r"\b(?:phone|contact|address|email|tel|copyright|gender)\s*:|©",
    re.I,
)
NON_LATIN = re.compile(r"[\u0370-\u052f\u0590-\u08ff\u0900-\u0dff\u1100-\u11ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
TAG = re.compile(r"</?[A-Za-z]+[\w-]*(?:\s[^>]*|/?)>|\b(?:def|return|function|const)\s+\w+|=>|==|\*/")
LIST = re.compile(r"(?:^|\n)\s*(?:[•*–-]|\d+[.)])\s+|[^\n]*\|[^\n]*\|")
FORMAT = re.compile(r"\n\s*\n|[!?./_#~*=—-]{3,}|\n\s*(?:[A-Z][A-Z ]{6,})(?:\n|$)|\t")
FORMULA = re.compile(r"\d\s*[-+×÷=/^]\s*\d|[%$£€]\s*\d|\d\s*[%$£€]|\b\d+(?:,\d{3}|\.\d+)\b")
MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE = re.compile(
    rf"\b{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b|\b\d{{1,2}}(?:st|nd|rd|th)?[\s.-]+{MONTH}\b|"
    r"(?<!\d)\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?!\d)|"
    r"(?<!\d)\d{1,2}:\d{2}(?!\d)|\d+\s*[年月]\s*\d+|"
    r"\b(?:date|posted)\s*:\s*\d{4}\b|\b\d+\s+(?:minutes?|hours?|days?|weeks?|months?|years?)\s+ago\b",
    re.I,
)
BYLINE = re.compile(
    rf"(?m)\b(?:by|author:)\s+[A-Za-z][^\n,]{{1,55}}\s+{MONTH}\s+\d|"
    rf"\b[A-Z][a-z]{{2,}}\s+[A-Z][a-z]{{2,}}\s+{MONTH}\b|"
    r"(?:^|\n)\s*[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\s*\n|"
    r"\b[A-Z][a-z]+\s+[A-Z]\.\s+(?:[A-Z]{2,}|[A-Z][a-z]+)\b|"
    r"\b\d{4}/\d{1,2}/\d{1,2}\s+[A-Z][a-z]+\s+[A-Z][a-z]+\s*:|"
    r"\b[Ii]nterview [Bb]y\s+|\basked [A-Z][a-z]+\s+[A-Z][a-z]+\b",
    re.ASCII,
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def find_rank_groups(path, arm):
    ranked = [(int(row["build_rank"]), int(row["group_id"])) for row in read_csv(path)
              if row["model"] == arm and int(row["group_count"]) == 32 and row["definition"] == "energy10"]
    assert sorted(rank for rank, _ in ranked) == list(range(1, 33)), (arm, ranked)
    return dict(ranked)


def make_candidates(root, arm, groups, docs):
    with np.load(root / "routing" / "groups32" / f"{arm}_labels.npz") as source:
        labels, eligible, shared = (source[key] for key in ("token_ppmi", "eligible", "shared"))
        assert np.array_equal(source["holdout_docs"], docs)
    assert np.array_equal(labels >= 0, eligible) and not np.any(eligible & shared)
    with np.load(root / f"{arm}_fresh.npz") as source:
        assert np.array_equal(source["docs"], docs)
        features, coefficients = source["j"], source["v"]
    n_positions = features.shape[0] * features.shape[1]
    assert features.shape == coefficients.shape and features.shape[:2] == (len(docs), 64)
    share = np.zeros((n_positions, 6), dtype=np.float64)
    query_groups = [groups[rank] for rank in (*RANKS_LOW, *RANKS_HIGH)]
    for start in range(0, len(docs), 256):
        stop = min(start + 256, len(docs))
        j = features[start:stop].reshape(-1, features.shape[-1])
        v = coefficients[start:stop].reshape(j.shape)
        energy = np.square(v, dtype=np.float64)
        noncommon = np.where(eligible[j] & (v > 0), energy, 0.0)
        denominator = noncommon.sum(axis=1)
        assigned = labels[j]
        for index, group in enumerate(query_groups):
            numerator = np.where(assigned == group, noncommon, 0.0).sum(axis=1)
            np.divide(numerator, denominator, out=share[start*64:stop*64, index], where=denominator > 0)
    low_count = (share[:, :4] >= 0.10).sum(axis=1)
    high_count = (share[:, 4:] >= 0.10).sum(axis=1)
    return share, low_count, high_count


def classify(text):
    if DATE.search(text):
        return "日期或时间"
    if NON_LATIN.search(text):
        return "非拉丁文字"
    if TAG.search(text):
        return "代码或标记"
    if LIST.search(text):
        return "列表或表格"
    if FORMULA.search(text):
        return "数字或运算"
    if FORMAT.search(text):
        return "换行或格式符号"
    if len(re.findall(r"\d+", text)) >= 2:
        return "数字混排"
    return "自然语言正文"


def example(tokenizer, tokens, position):
    start, stop = max(0, position - 8), min(64, position + 9)
    before = tokenizer.decode(tokens[start:position], skip_special_tokens=False)
    center = tokenizer.decode(tokens[position:position+1], skip_special_tokens=False)
    after = tokenizer.decode(tokens[position+1:stop], skip_special_tokens=False)
    whole = tokenizer.decode(tokens[start:stop], skip_special_tokens=False)
    if (not center or before + center + after != whole or "\ufffd" in whole
            or len(whole.strip()) < 15 or len(whole) > 180 or SENSITIVE.search(whole) or BYLINE.search(whole)
            or "<|" in whole or any(ord(ch) < 32 and ch not in "\r\n\t" for ch in whole)):
        return None
    return start, stop, before, center, after


def date_patterns(tokenizer, tokens, positions):
    windows = []
    for flat in positions:
        doc, pos = divmod(int(flat), 64)
        windows.append(tokens[doc, max(0, pos-8):min(64, pos+9)].tolist())
    decoded = tokenizer.decode_batch(windows, skip_special_tokens=False)
    return sum(DATE.search(example) is not None for example in decoded)


def tail_pair_lifts(share):
    hit = share[:, :4] >= 0.10
    count = hit.sum(axis=0)
    lifts = []
    for a, b in zip(*np.triu_indices(4, k=1)):
        pairs = np.count_nonzero(hit[:, a] & hit[:, b])
        lifts.append((pairs / len(hit)) / ((count[a] / len(hit)) * (count[b] / len(hit))))
    return min(lifts), max(lifts), sum(lift >= 2 for lift in lifts)


def choose_examples(arm, tokenizer, doc_index, tokens, group_map, share, count, kind, limit):
    rng = np.random.default_rng(120405 + (arm == "qwen35") * 10 + (kind == "high"))
    ranks = RANKS_LOW if kind == "low" else RANKS_HIGH
    columns = slice(0, 4) if kind == "low" else slice(4, 6)
    selected, seen_docs = [], set()
    combination_frequency, category_frequency = Counter(), Counter()
    cardinalities = (4, 3, 2) if kind == "low" else (2,)
    for h in cardinalities:
        candidates = rng.permutation(np.flatnonzero(count == h))
        pool = []
        for flat in candidates[:1500]:
            doc_row, pos = divmod(int(flat), 64)
            if doc_row in seen_docs:
                continue
            window = example(tokenizer, tokens[doc_row].tolist(), pos)
            if window is None:
                continue
            start, stop, before, center, after = window
            kind_name = classify(before + center + after)
            strengths = list(zip(ranks, share[flat, columns].tolist()))
            hits = tuple(rank for rank, value in strengths if value >= 0.10)
            assert len(hits) == h
            pool.append((doc_row, pos, start, stop, before, center, after, kind_name, strengths, hits))
        while len(selected) < limit:
            available = [record for record in pool if record[0] not in seen_docs]
            if not available:
                break
            record = min(available, key=lambda item: (combination_frequency[item[-1]],
                                                       category_frequency[item[-3]]))
            doc_row, pos, start, stop, before, center, after, kind_name, strengths, hits = record
            seen_docs.add(doc_row)
            combination_frequency[hits] += 1
            category_frequency[kind_name] += 1
            provenance = doc_index[doc_row]
            digest = hashlib.sha256(np.asarray(tokens[doc_row,:64], dtype="<i4").tobytes()).hexdigest()
            assert provenance[f"{arm}_sha256"] == digest
            selected.append(dict(model=arm, cohort=kind, doc=provenance["doc"], source=provenance["source"],
                                 source_line=provenance["raw_line"], text_sha256=provenance["text_sha256"],
                                 prefix_sha256=digest, token_position_zero_based=pos, native_token_id=int(tokens[doc_row,pos]),
                                 excerpt_start_position_zero_based=start, excerpt_stop_position_exclusive=stop,
                                 discovery_rank_hits=" ".join(str(x) for x in hits),
                                 group_ids=" ".join(str(group_map[rank]) for rank in hits),
                                 eligible_energy_shares=" ".join(f"{rank}={value:.10f}" for rank, value in strengths),
                                 category=kind_name, context_before=before, hit_token=center, context_after=after))
        if len(selected) == limit:
            break
    return selected


def md_text(value):
    return html.escape(value).replace("|", "&#124;").replace("\r", "").replace("\n", " ↵ ").replace("\t", " ⇥ ")


def write_outputs(out, records, supports, rank_maps):
    with (out / "low_freq_cluster_examples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "# 32 簇的低频共现词位样例",
        "",
        "用发现集的 **≥10% 能量命中频率** 固定排名。对留出词位，簇占 eligible 非 common 系数"
        "平方和至少 10% 即命中。低频例优先 rank 29–32 四组同现，其次三组或两组。高频例要求 rank 1 和 2 同现。",
        "",
        "每模型 16,384 篇独立留出，共 1,048,576 个词位。用已落盘的原生词元 ID 和原 tokenizer 解码，"
        "逐例核对 64 词元前缀 SHA256。每个条件用不同文档，尽量覆盖不同的簇组合和上下文形态。"
        "类别根据截取到的短片段标注。加粗为统计所在的词元，␠ 表示纯空格词元，↵ 表示换行。词位从零计数。",
        "",
        "| 模型 | 最低四组中恰好两组同现 | 恰好三组 | 四组 | 最低四组的两两 Lift | 最高两组同现 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, (name, _) in MODELS.items():
        cnt, high, _, _, (lo, hi, gt) = supports[arm]
        lines.append(f"| {name} | {cnt[2]:,} | {cnt[3]:,} | {cnt[4]:,} | {lo:.2f}–{hi:.2f}（{gt}/6 对 ≥2） | {high:,} |")
    lines.extend(["", "用相同的短窗口和简单正则查日期或时间样式。该标记覆盖月份加日期、三段式数字日期、"
                  "时分、相对时间及汉字年月等写法。计数针对完整候选词位，按词位计，同一文档可贡献多个词位。", "",
                  "| 模型 | 最低四组同时命中 | 最高两组同时命中 |",
                  "|---|---:|---:|"])
    for arm, (name, _) in MODELS.items():
        cnt, high, date_low, date_high, _ = supports[arm]
        lines.append(f"| {name} | {date_low:,} / {cnt[4]:,}（{date_low/cnt[4]:.1%}） | "
                     f"{date_high:,} / {high:,}（{date_high/high:.1%}） |")
    lines.extend(["", "**这四组同时命中时，两模型都常见日期、时间戳和数字格式。** "
                  "日期模式是表面文本的描述，适用范围是发现集排名 29–32 的这四组共同出现。"])
    for arm, (name, _) in MODELS.items():
        low_rank_map = "、".join(f"{r}→{rank_maps[arm][r]}" for r in RANKS_LOW)
        high_rank_map = "、".join(f"{r}→{rank_maps[arm][r]}" for r in RANKS_HIGH)
        lines.extend(["", f"## {name}", "",
                      f"发现集 rank→簇 ID。低频 {low_rank_map}。高频 {high_rank_map}。"])
        for kind, heading in (("low", "低频组"), ("high", "高频组")):
            part = [row for row in records if row["model"] == arm and row["cohort"] == kind]
            categories = Counter(row["category"] for row in part)
            census = "、".join(f"{label} {count} 条" for label, count in categories.items())
            lines.extend(["", f"### {heading}", "", f"以下样例包含{census}。", "",
                          "| 文档 / 词位 | 命中排名（各组能量份额） | 可见现象 | 上下文 |",
                          "|---|---|---|---|"])
            for row in part:
                ranks = set(row["discovery_rank_hits"].split())
                proportions = [piece.split("=") for piece in row["eligible_energy_shares"].split()]
                label = "、".join(f"{r}（{float(p):.1%}）" for r, p in proportions if r in ranks)
                token = md_text(row["hit_token"].strip()) or "␠"
                leading_ws = " " if row["hit_token"].startswith(" ") else ""
                trailing_ws = " " if row["hit_token"].endswith(" ") else ""
                context = f"{md_text(row['context_before'])}{leading_ws}<b>{token}</b>{trailing_ws}{md_text(row['context_after'])}"
                lines.append(f"| {row['doc']} / {row['token_position_zero_based']} | {label} | "
                             f"{row['category']} | {context} |")
    lines.extend(["", "同现样例展示了哪些词位同时动用了这些簇。某类文本对某个簇是否富集，要按该语域在完整留出中的基准来衡量。",
                  "", "[逐例数据与完整索引](low_freq_cluster_examples.csv)"])
    (out / "low_freq_cluster_examples_cn.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXPERIMENT)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root, out = args.input, args.out
    ranks_path = out / "04_frequency_by_cluster.csv"
    roster = [row for row in read_csv(root / "documents.csv") if row["split"] == "fresh"]
    roster.sort(key=lambda row: int(row["position"]))
    supports, rank_maps, records = {}, {}, []
    with np.load(root / "input_fresh.npz") as ids:
        docs = ids["docs"]
        assert np.array_equal(docs, np.array([int(row["doc"]) for row in roster]))
        native_hashes = (root / "actual_model_sha256.txt").read_text(encoding="utf-8")
        for arm, (_, tokenizer_path) in MODELS.items():
            assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() in native_hashes
            rank_maps[arm] = find_rank_groups(ranks_path, arm)
            share, low_count, high_count = make_candidates(root, arm, rank_maps[arm], docs)
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            saved_ids = ids[arm]
            date_low = date_patterns(tokenizer, saved_ids, np.flatnonzero(low_count == 4))
            date_high = date_patterns(tokenizer, saved_ids, np.flatnonzero(high_count == 2))
            counts_low = np.bincount(low_count, minlength=5)
            counts_high = int(np.count_nonzero(high_count == 2))
            lifts = tail_pair_lifts(share)
            supports[arm] = (counts_low, counts_high, date_low, date_high, lifts)
            for kind, counts, limit in (("low", low_count, 9), ("high", high_count, 5)):
                chosen = choose_examples(arm, tokenizer, roster, saved_ids, rank_maps[arm], share, counts, kind, limit)
                print(arm, kind, len(chosen), flush=True)
                for example in chosen:
                    example.update(
                        full_cohort_positions=counts_low[4] if kind=="low" else counts_high,
                        full_cohort_date_like=date_low if kind=="low" else date_high,
                        full_cohort_definition="rank29–32 all" if kind=="low" else "rank1–2 both",
                    )
                records.extend(chosen)
    write_outputs(out, records, supports, rank_maps)
    print(supports)


if __name__ == "__main__":
    main()
