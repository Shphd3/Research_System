"""Audit labels by reading the Chinese prompt, without the generation rule."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import re

from roster import VALUES, make_board, examples


def parse(x):
    """Rule reader for solvability checks only. Never called by a model."""
    assert set(x) == {"question", "rows"}
    q, rows = x["question"], x["rows"]
    pieces = re.findall(r"(?:筛选条件是|只按|我要找的人需符合这些要求，)([^。]+?)(?:查值班人员)?。", q)
    assert len(pieces) == 1
    terms = pieces[0].split("、")
    assert len(set(terms)) == len(terms) in (1, 2)
    assert len(rows) == 16 and all(len(r) == 4 for r in rows)
    seen = []
    for c, col in enumerate(zip(*rows)):
        assert set(col) <= set(VALUES[c]) and sorted(Counter(col).values()) == [4] * 4
        matches = [v for v in VALUES[c] if v in q]
        assert len(matches) == 1 and matches[0] in col and q.count(matches[0]) == 1
        seen += matches
    assert set(terms) <= set(seen)
    selected = tuple(i for i, v in enumerate(seen) if v in terms)
    positions = [j for j, row in enumerate(rows, 1) if set(terms) <= set(row)]
    assert len(positions) == (4 if len(terms) == 1 else 1)
    return selected, positions, seen


def checked(data):
    by_board = defaultdict(dict)
    variants = defaultdict(dict)
    roster_hash = {}
    counts = Counter()
    for x, y in data:
        selected, pos, seen = parse(x)
        assert y["oracle"] == list(selected) and y["answers"] == pos
        group = (y["board"], y["view"])
        assert selected not in by_board[group]
        by_board[group][selected] = (x, y, seen)
        assert y["view"] not in variants[y["key"]]
        variants[y["key"]][y["view"]] = (x, y)
        signature = tuple(sorted(map(tuple, x["rows"])))
        assert roster_hash.setdefault(y["board"], signature) == signature
        if len(selected) == 1:
            assert y["random"] == y["oracle"]
        elif y["view"] == "original":
            counts["matched_routes"] += y["random"] == y["oracle"]
        counts["single" if len(selected) == 1 else "pair"] += 1
    assert len(set(roster_hash.values())) == len(roster_hash) > 0
    pairs = set(itertools.combinations(range(4), 2))
    for block in by_board.values():
        assert set(block) == pairs | {(i,) for i in range(4)}
        assert len({tuple(z) for x, y, z in block.values()}) == 1
        assert all(x["rows"] == block[(0,)][0]["rows"] for x, _, _ in block.values())
        assert len({block[s][1]["answers"][0] for s in pairs}) == 6
        assert {tuple(block[s][1]["random"]) for s in pairs} == pairs
        for a, b in pairs:
            rows = block[(0,)][0]["rows"]
            assert len({(r[a], r[b]) for r in rows}) == 16
            assert set(block[(a,)][1]["answers"]) & set(block[(b,)][1]["answers"]) == set(block[(a, b)][1]["answers"])
    for group in variants.values():
        assert set(group) == {"original", "reword", "reorder"}
        (x, y), (w, z), (u, v) = [group[k] for k in ("original", "reword", "reorder")]
        assert len({(k["board"], tuple(k["oracle"]), tuple(k["random"])) for _, k in group.values()}) == 1
        assert x["question"] != w["question"] and x["rows"] == w["rows"] and y["answers"] == z["answers"]
        assert x["question"] == u["question"] and y["answers"] != v["answers"]
        assert {tuple(x["rows"][i-1]) for i in y["answers"]} == {tuple(u["rows"][i-1]) for i in v["answers"]}
    return dict(boards=len(roster_hash), unique_items=len(variants), **counts)


def check_bands():
    """Exercise split logic on temporary examples in an engineering namespace."""
    observed = []
    signatures = set()
    for name, offsets in [("ordinary", set(range(6))), ("novel_dev", {6}), ("novel_test", {7})]:
        pairs = set()
        for i in range(96):
            b = make_board("engineering-" + name, 37, i, name)
            table = tuple(sorted(map(tuple, b["rows"])))
            assert table not in signatures
            signatures.add(table)
            for x, y in examples(b, 42):
                fields, pos, mentions = parse(x)
                assert tuple(y["oracle"]) == fields and y["answers"] == pos
                if fields == (0, 1):
                    a, b = [VALUES[j].index(mentions[j]) for j in (0, 1)]
                    assert (b - a) % 8 in offsets
                    pairs.add((a, b))
        assert not any(pairs & other for other in observed)
        observed.append(pairs)
    return len(signatures)


def read(out):
    return list(zip(*[[json.loads(s) for s in (out / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()]
                      for name in ("questions", "audit")], strict=True))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    records = read(p.parse_args().out)
    print(json.dumps(checked(records), sort_keys=True))
    print("extra engineering tables", check_bands())
    x, y = records[0]
    for bad_input, bad_key in [({**x, "oracle": y["oracle"]}, y), (x, {**y, "answers": []})]:
        try:
            checked([(bad_input, bad_key), *records[1:]])
        except AssertionError:
            continue
        raise RuntimeError("accepted corrupted fixture")
    print("rejected leaked label and altered answer")
