"""Construct synthetic tables. The command line emits review fixtures only."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

FIELDS = ("姓氏", "职业", "工作区", "班次")
VALUES = (
    tuple("姓" + x for x in "张王李赵周吴陈林"),
    ("外科医生", "麻醉医生", "检验师", "药师", "内科医生", "护士", "放射技师", "营养师"),
    ("东区", "南区", "西区", "北区", "一区", "二区", "三区", "四区"),
    ("早班", "中班", "晚班", "夜班", "白班", "机动班", "周末班", "备勤班"),
)
PAIRS = tuple(itertools.combinations(range(4), 2))
SETS = tuple((k,) for k in range(4)) + PAIRS
VIEWS = ("original", "reword", "reorder")
BANDS = {"ordinary": range(6), "novel_dev": (6,), "novel_test": (7,)}
# In GF(4), multiplication by alpha sends 0,1,alpha,alpha+1 to 0,alpha,alpha+1,1.
CELLS = tuple((i, j, i ^ j, i ^ (0, 2, 3, 1)[j])
              for i in range(4) for j in range(4))
# With no triple coincidence, the six pair intersections are distinct.
OPTIONS = tuple(t for t in itertools.product(range(4), repeat=4)
                if all(sum(x == y for x, y in zip(t, row)) < 3 for row in CELLS))


def digest(*key):
    return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()


def rng(*key):
    return random.Random(int(digest(*key), 16))


def random_pairs(opaque_ids, seed):
    """One fresh, balanced assignment per table. No labels, rows or answers."""
    if len(opaque_ids) != len(set(opaque_ids)) or len(opaque_ids) != 6:
        raise ValueError("need six distinct question keys")
    ordered = sorted(opaque_ids, key=lambda uid: digest("random", seed, uid))
    return dict(zip(ordered, PAIRS))


def make_board(namespace, seed, index, band="ordinary"):
    """Sample one table and a tuple of mentioned values. No answer positions in keys."""
    key = (namespace, seed, index)
    r = rng("board", *key)
    example = namespace == "review" and index == 0
    if example:
        if band != "ordinary":
            raise ValueError("the teaching case uses the ordinary band")
        values = [v[0] for v in VALUES]
    else:
        a = r.randrange(8)
        b = (a + r.choice(BANDS[band])) % 8
        values = [VALUES[0][a], VALUES[1][b], r.choice(VALUES[2]), r.choice(VALUES[3])]
    t = r.choice(OPTIONS)
    levels = []
    for k, v in enumerate(values):
        other = [x for x in VALUES[k] if x != v]
        col = r.sample(other[:3] if example else other, 3)
        col.insert(t[k], v)
        levels.append(col)
    rows = [[levels[k][s] for k, s in enumerate(cell)] for cell in CELLS]
    r.shuffle(rows)
    order = list(range(4))
    if not example:
        r.shuffle(order)
    return dict(key=key, rows=rows, values=values, order=order,
                style=0 if example else r.randrange(4))


def render(values, order, selected, style):
    chosen = "、".join(values[k] for k in order if k in selected)
    notes = "、".join(values[k] for k in order if k not in selected)
    return (
        f"请查一下值班名册。筛选条件是{chosen}。{notes}仅供参考。",
        f"{notes}仅供参考。请查一下值班名册。筛选条件是{chosen}。",
        f"只按{chosen}查值班人员。请忽略{notes}。",
        f"请忽略{notes}。只按{chosen}查值班人员。",
        f"备注里写了{notes}。我要找的人需符合这些要求，{chosen}。",
    )[style]


def examples(board, route_seed, view="original"):
    """Yield records and a separate grading key. Positions in the key start at 1."""
    if view not in VIEWS:
        raise ValueError(view)
    key, rows, values = board["key"], board["rows"], board["values"]
    if view == "reorder":
        rows = rows[5:] + rows[:5]
    style = 4 if view == "reword" else board["style"]
    question_keys = [digest("item", *key, n)[:20] for n in range(10)]
    assignment = random_pairs(question_keys[4:], route_seed)
    for uid, selected in zip(question_keys, SETS):
        text = render(values, board["order"], selected, style)
        x = {"question": text, "rows": rows}
        answers = [i for i, row in enumerate(rows, 1)
                   if all(row[k] == values[k] for k in selected)]
        y = {"key": uid, "board": key[2], "view": view, "oracle": list(selected),
             "random": list(assignment.get(uid, selected)), "answers": answers}
        yield x, y


def save_review(out, n=6, seed=1214):
    if n < 1:
        raise ValueError("need at least one table")
    out.mkdir(parents=True, exist_ok=True)
    data = [item for i in range(n) for view in VIEWS
            for item in examples(make_board("review", seed, i), seed + 1, view)]
    rng("line order", seed).shuffle(data)
    for name, col in (("questions", 0), ("audit", 1)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item[col], ensure_ascii=False) + "\n")
    return len(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    print("review items", save_review(p.parse_args().out))
