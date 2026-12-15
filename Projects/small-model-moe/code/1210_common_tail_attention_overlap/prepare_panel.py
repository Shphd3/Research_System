#!/usr/bin/env python3
"""Freeze real PopQA/Wikipedia sentence pairs before model measurement."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re


CUES = {
    "occupation": r"\b(?:is|was|became|works? as)\b",
    "place of birth": r"\b(?:born|birthplace)\b",
    "country": r"\b(?:located in|part of|country|municipality|city|village|town|district)\b",
    "genre": r"\b(?:genre|film|music|band|song|album|novel|series)\b",
    "director": r"\b(?:directed by|director)\b",
    "author": r"\b(?:written by|author|by)\b",
    "composer": r"\b(?:composed by|composer|music by)\b",
    "capital": r"\bcapital\b",
    "sport": r"\b(?:player|played|athlete|team|plays|compet(?:es|ed))\b",
    "religion": r"\b(?:religion|faith|converted|religious|member of|family)\b",
    "producer": r"\b(?:produced by|producer)\b",
    "screenwriter": r"\b(?:writ(?:ten|er)|screenplay)\b",
    "place of death": r"\b(?:died|death)\b",
    "color": r"\b(?:color|colour|colou?red)\b",
}
SENTENCES = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“])')


def digest(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def stable(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def match(text, name):
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE)


def sentence_for(row, article):
    subject = row["subj"].strip()
    answer = row["obj"].strip()
    name_options = {subject, article["title"].split(" (", 1)[0]}
    name_options.update(x for x in json.loads(row["s_aliases"]) if len(x) >= 5)
    name_options = [name for name in name_options if len(name) >= 3]
    if len(answer) < 2 or answer.casefold() == subject.casefold():
        return None
    for i, paragraph in enumerate(article["paragraphs"][:8]):
        for sentence in SENTENCES.split(re.sub(r"\s+", " ", paragraph.strip())):
            if not 38 <= len(sentence) <= 360:
                continue
            answer_hit = match(sentence, answer)
            if answer_hit is None or not re.search(CUES[row["prop"]], sentence, re.I):
                continue
            names = [hit for name in name_options if (hit := match(sentence, name))]
            if not names:
                continue
            if row["prop"] in {"place of birth", "place of death"}:
                cue = re.search(CUES[row["prop"]], sentence, re.I)
                if not 0 <= answer_hit.start() - cue.end() <= 90:
                    continue
            if any(hit.start() <= answer_hit.start() < hit.end() for hit in names):
                continue
            return {
                "fact": row["id"], "subject": subject, "prop": row["prop"],
                "popularity": int(row["s_pop"]), "page_id": article["page_id"],
                "revision_id": article["revision_id"], "url": article["url"],
                "paragraph_index": i, "sentence": sentence, "answer": answer_hit.group(),
                "span": [answer_hit.start(), answer_hit.end()], "question": row["question"],
                "obj_id": row["obj_id"],
            }
    return None


def encode_pair(pair, tokenizer, max_tokens, split_name):
    unit = stable("pair", *(sorted(row["fact"] for row in pair)))[:18]
    samples = []
    for index, target in enumerate(pair):
        competitor = pair[1 - index]
        for order, ordered in enumerate((pair, pair[::-1])):
            parts = ["Passages:\n"]
            spans = {}
            for source in ordered:
                offset = sum(map(len, parts))
                lo, hi = source["span"]
                spans[source["fact"]] = (offset + lo, offset + hi)
                parts.extend((source["sentence"], "\n"))
            parts.extend(("\nQuestion: ", target["question"], "\nAnswer:"))
            prompt = "".join(parts)
            enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
            if len(enc.input_ids) > max_tokens:
                return None
            target_tokens = []
            for row in (target, competitor):
                full = tokenizer(prompt + " " + row["answer"], add_special_tokens=False).input_ids
                if full[:len(enc.input_ids)] != enc.input_ids or len(full) == len(enc.input_ids):
                    return None
                target_tokens.append(full[len(enc.input_ids)])
            if target_tokens[0] == target_tokens[1]:
                return None

            def positions(fact):
                lo, hi = spans[fact]
                return [i for i, (a, b) in enumerate(enc.offset_mapping) if a < hi and b > lo]

            evidence, distractor = positions(target["fact"]), positions(competitor["fact"])
            if not evidence or not distractor:
                return None
            samples.append({
                "group": unit, "fact": target["fact"], "stratum": target["prop"],
                "split": split_name, "order": order, "prompt": prompt,
                "ids": enc.input_ids, "query": len(enc.input_ids) - 1,
                "evidence": evidence, "distractor": distractor,
                "target_id": target_tokens[0], "distractor_id": target_tokens[1],
                "target": target, "competitor": competitor,
            })
    return samples


def make_pairs(rows, tokenizer, max_tokens, split_name, seed):
    rows = sorted(rows, key=lambda row: stable(seed, row["fact"]))
    pairs = []
    while len(rows) > 1:
        left = rows.pop(0)
        possible = sorted(
            (i for i, right in enumerate(rows) if right["obj_id"] != left["obj_id"]),
            key=lambda i: abs(len(left["sentence"]) - len(rows[i]["sentence"])),
        )
        for index in possible[:12]:
            right = rows[index]
            if abs(len(left["sentence"]) - len(right["sentence"])) > 80:
                break
            pair = encode_pair([left, right], tokenizer, max_tokens, split_name)
            if pair:
                pairs.append(pair)
                rows.pop(index)
                break
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    settings = config["panel"]
    args.out.mkdir(parents=True, exist_ok=False)
    qa_path = args.source / "test.tsv"
    ctx_path = args.source / "popqa_contexts.jsonl.gz"
    upstream = json.loads((args.source / "upstream_manifest.json").read_text())
    ctx_sha = digest(ctx_path)
    if ctx_sha != upstream["corpus"]["sha256"]:
        raise ValueError("Upstream Wikipedia corpus SHA256 differs")

    with qa_path.open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    if [row["id"] for row in records] != upstream["dataset"]["selection"]["ordered_ids"]:
        raise ValueError("PopQA IDs/order differ from the linked Wikipedia snapshot")

    from transformers import AutoTokenizer
    tokenizer_path = Path(config["tokenizer"])
    if digest(tokenizer_path / "tokenizer.json") != config["tokenizer_sha256"]:
        raise ValueError("Tokenizer fingerprint differs")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)

    by_title = defaultdict(list)
    excluded = Counter()
    for row in records:
        if row["prop"] in CUES:
            by_title[row["s_wiki_title"]].append(row)
        else:
            excluded["relation_without_cue"] += 1
    eligible = defaultdict(list)
    with gzip.open(ctx_path, "rt") as f:
        for line in f:
            article = json.loads(line)
            if article["status"] != "ok":
                continue
            for row in by_title.get(article["requested_title"], []):
                found = sentence_for(row, article)
                if found is not None:
                    eligible[found["page_id"]].append(found)
                else:
                    excluded["no_exact_subject_relation_answer_sentence"] += 1

    by_relation = defaultdict(list)
    for variants in eligible.values():
        row = min(variants, key=lambda x: stable(config["seed"], x["fact"]))
        by_relation[row["prop"]].append(row)
    print("eligible_by_relation", {k: len(v) for k, v in sorted(by_relation.items())}, flush=True)
    cells = {}
    natural_counts = {}
    cutoffs = {}
    for relation, rows in by_relation.items():
        rows.sort(key=lambda row: (row["popularity"], stable(row["fact"])))
        count = len(rows) // 4
        if count < settings["min_pairs_per_cell"] * 2:
            continue
        low, high = rows[:count], rows[-count:]
        natural_counts[relation] = len(low)
        cutoffs[relation] = {"tail_max": low[-1]["popularity"], "common_min": high[0]["popularity"]}
        for tier, selected in (("tail", low), ("common", high)):
            for fold in ("fit", "eval"):
                subset = [
                    row for row in selected
                    if ("fit" if int(stable(config["seed"], "page", row["page_id"])[:8], 16) % 10 < 6
                        else "eval") == fold
                ]
                split_name = tier + "_" + fold
                cells[relation, split_name] = make_pairs(
                    subset, tokenizer, settings["max_prompt_tokens"], split_name, config["seed"]
                )

    splits = ("common_fit", "common_eval", "tail_fit", "tail_eval")
    counts = {r: {s: len(cells.get((r, s), [])) for s in splits} for r in natural_counts}
    qualified = sorted(
        (r for r, cell in counts.items() if min(cell.values()) >= settings["min_pairs_per_cell"]),
        key=lambda r: (-min(counts[r].values()), r),
    )[:settings["relation_limit"]]
    if len(qualified) < 2:
        raise ValueError(f"Insufficient relation strata for the registered panel: {counts}")

    rows = []
    for relation in qualified:
        for split_name in splits:
            cap = settings["common_candidate_pairs"] if split_name.startswith("common") else settings["tail_pairs"]
            for pair in cells[relation, split_name][:cap]:
                rows.extend(pair)
    with (args.out / "panel.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    selected_stats = Counter((x["split"], x["stratum"]) for x in rows)
    manifest = {
        "sources": {qa_path.name: digest(qa_path), ctx_path.name: ctx_sha},
        "tokenizer_sha256": config["tokenizer_sha256"],
        "weight_counts": {k: natural_counts[k] for k in qualified},
        "eligible_unique_pages": len(eligible),
        "eligible_by_relation": {k: len(v) for k, v in by_relation.items()},
        "exclusions": dict(excluded),
        "cutoffs": {k: cutoffs[k] for k in qualified},
        "pairs_available": counts,
        "selected_rows": {"/".join(k): v for k, v in sorted(selected_stats.items())},
        "panel_sha256": digest(args.out / "panel.jsonl"),
        "seed": config["seed"],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
