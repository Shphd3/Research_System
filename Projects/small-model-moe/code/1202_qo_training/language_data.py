"""Build E04's article-disjoint language retention panel from local M2D2 splits."""
import csv
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import sys
import tempfile
import unicodedata

import numpy as np
import torch

sys.path.append("/data/250010109/dependency_packages/hf_transformers_qwen3")
from tokenizers import Tokenizer

RUN = Path("/data/250010109/MoE_Router/experiments/1202_qo_training")
E03 = RUN.parent / "1202_entity_routing/results/qwen/experts_17/wikipedia.npz"
DATA = Path("/data/250010109/datasets/m2d2_wikipedia_3x3")
SOURCE = DATA / "processed/m2d2_3x3_seq256.pt"
TOKENIZER = Path("/data/250010109/model_cache/Qwen3-0.6B-Base-official/tokenizer.json")
SOURCE_SHA = "8cd04d99ad2576d8a149dc145c83b29d5a977178419304c4490cf8e10cba51a8"
WIDTH = 256
NGRAM = 32


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def ngrams(tokens):
    # Equal token n-grams always give equal values; hash collisions only exclude rows.
    h = np.zeros(len(tokens) - NGRAM + 1, np.uint64)
    for j in range(NGRAM):
        h = h * np.uint64(1000000007) + tokens[j:j + len(h)].astype(np.uint64)
    return set(h.tolist())


def normalized_title(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().replace("_", " ").split())


def chunk_title_body(raw):
    title, _, body = raw.strip().partition(b"\n\n")
    return title.decode().strip(), body.strip()


def title_hash(title):
    return sha256(normalized_title(title).encode()).digest()


def offsets(mm):
    pos = 0
    found = []
    while pos < len(mm):
        end = mm.find(b"\n\n\n", pos)
        if end < 0:
            end = len(mm)
        if end - pos >= 550:
            found.append((pos, end))
        pos = end + 3
    return found


def publish(src, target):
    if target.exists():
        if digest(src) != digest(target):
            raise ValueError(f"Existing immutable artifact differs: {target}")
    else:
        os.replace(src, target)


def main():
    source_hash = digest(SOURCE)
    assert source_hash == SOURCE_SHA
    tok = Tokenizer.from_file(str(TOKENIZER))
    source = torch.load(SOURCE, map_location="cpu", weights_only=False)["splits"]["confirmation"]
    with np.load(E03) as z:
        test_rows, test_cells = z["wiki_row"], z["wiki_domain"]
    _, cell = np.unique(np.stack([source["coarse"].numpy(), source["fine"].numpy()], 1),
                        axis=0, return_inverse=True)
    rng = np.random.default_rng(1201)
    expected = np.concatenate([rng.choice(np.flatnonzero(cell == d), 8, replace=False) for d in range(9)])
    assert np.array_equal(test_rows, expected) and np.array_equal(test_cells, cell[test_rows])
    dirs = sorted((DATA / "extracted").iterdir())
    assert len(dirs) == 9
    source_manifest = json.loads(SOURCE.with_suffix(".manifest.json").read_text())
    names = [d["coarse"] + "__" + d["fine"] for d in source_manifest["domains"] if d["split"] == "train"]
    assert [p.name for p in dirs] == names
    rows = {s: [] for s in ("train", "dev", "test")}
    arrays = {s: [] for s in rows}
    input_sha = {}
    used_titles, used_grams = set(), set()
    heldout_title_lines = set()
    for d, folder in enumerate(dirs):
        path = folder / "test.txt"
        input_sha[str(path)] = digest(path)
        co, fi = folder.name.split("__")
        # The legacy 256-token windows pack paragraphs from multiple articles.
        # Block every nonempty line in each complete raw testing file as a possible
        # title (a conservative superset), across all nine domains.
        with path.open(encoding="utf8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    heldout_title_lines.add(title_hash(stripped))
        for idx in test_rows[test_cells == d]:
            ids = source["input_ids"][idx].numpy().astype("int32")
            used_grams.update(ngrams(ids))
            rows["test"].append((len(rows["test"]), d, co, fi, "[packed window]", int(idx), source["row_id"][idx]))
            arrays["test"].append(ids)
    dropped = {}
    # Reserve dev first, then build train. Source file order never assigns a split.
    for split, filename, quota in (("dev", "valid.txt", 32), ("train", "train.txt", 512)):
        for d, folder in enumerate(dirs):
            co, fi = folder.name.split("__")
            path = folder / filename
            input_sha[str(path)] = digest(path)
            rng = np.random.default_rng(41090 + d + (100 if split == "dev" else 0))
            accepted = 0
            rejects = {"short": 0, "title": 0, "shingle": 0}
            with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                records = offsets(mm)
                for row in rng.permutation(len(records)):
                    left, right = records[row]
                    raw = mm[left:right].strip()
                    title, body = chunk_title_body(raw)
                    key = normalized_title(title)
                    if not key or key in used_titles or title_hash(title) in heldout_title_lines:
                        rejects["title"] += 1
                        continue
                    # Bound tokenization work on very large articles. The stored source_id
                    # fingerprints the entire raw article, including omitted suffixes.
                    text = body[:65536].decode("utf-8", errors="ignore")
                    ids = tok.encode(text, add_special_tokens=False).ids
                    if len(ids) < WIDTH:
                        rejects["short"] += 1
                        continue
                    start = int(rng.integers(len(ids) - WIDTH + 1))
                    window = np.array(ids[start:start + WIDTH], dtype=np.int32)
                    grams = ngrams(window)
                    if used_grams.intersection(grams):
                        rejects["shingle"] += 1
                        continue
                    used_titles.add(key)
                    used_grams.update(grams)
                    # source_row is a raw article byte offset for train/dev and the
                    # established frozen tensor index for test.
                    rows[split].append((len(rows[split]), d, co, fi, title, left, sha256(raw).hexdigest()))
                    arrays[split].append(window)
                    accepted += 1
                    if accepted == quota:
                        break
            if accepted != quota:
                raise ValueError(f"{split}/{fi}: only {accepted}/{quota} articles")
            dropped[f"{split}/{fi}"] = rejects
    results = RUN / "data"
    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=results) as tmp:
        stage = Path(tmp)
        for split, records in rows.items():
            a = np.stack(arrays[split])
            assert a.shape == (len(records), WIDTH)
            np.save(stage / f"language_{split}.npy", a, allow_pickle=False)
            with (stage / f"language_{split}_rows.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["row", "domain", "coarse", "fine", "title", "source_row", "source_id"])
                w.writerows(records)
        artifacts = {p.name: digest(p) for p in stage.iterdir()}
        seen_titles = {s: {normalized_title(row[4]) for row in rs} for s, rs in rows.items()}
        seen_titles["test"] = heldout_title_lines
        for s in ("train", "dev"):
            seen_titles[s] = {title_hash(row[4]) for row in rows[s]}
        seen_grams = {s: set().union(*(ngrams(a) for a in arrays[s])) for s in rows}
        audits = {}
        for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
            audits[a + "_" + b] = {"article_title_matches": len(seen_titles[a] & seen_titles[b]),
                                   "shared_exact_32_token_sequences_or_hash_collisions": len(seen_grams[a] & seen_grams[b])}
            assert max(audits[a + "_" + b].values()) == 0
        manifest = dict(source=str(DATA), reference=str(E03), reference_sha256=digest(E03),
                        source_sha256=source_hash, tokenizer_sha256=digest(TOKENIZER),
                        code_sha256=digest(Path(__file__)), raw_sources_sha256=input_sha,
                        splits={s:dict(rows=len(rs), tokens=len(rs)*WIDTH,
                                       distinct_titles=len(seen_titles[s]) if s != "test" else None, tokens_per_row=WIDTH)
                                for s,rs in rows.items()},
                        target_convention="Next-token language scores use labels at positions 64..255 (192 per row).",
                        heldout_title_candidate_lines=len(heldout_title_lines),
                        test_preservation="Same order, domains and tokens as the 72 legacy packed windows. Each may contain portions of multiple articles; the source has no article mapping for individual windows.",
                        input_split={"train":"train.txt", "dev":"valid.txt","test":"frozen E03 packed confirmation rows; exclude all title candidate lines in test.txt in nine domains"},
                        preprocessing="Train/dev sampled without replacement by raw article. One contiguous 256-token window per article from first 64 KiB of body, native tokenizer without special tokens.",
                        accept_order="Reserve every nonblank line of nine complete held-out raw files as a potential title and every 32-token shingle in E03 72 packed windows, then dev, then train; reject any previously used title or overlapping shingle.",
                        audits=audits, rejection_counts=dropped, payload_sha256=artifacts)
        (stage / "language_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        for f in sorted(stage.iterdir(), key=lambda p: p.name == "language_manifest.json"):
            publish(f, results / f.name)
    print(json.dumps({"splits": manifest["splits"], "overlaps": audits}, ensure_ascii=False))


if __name__ == "__main__":
    main()
