from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .util import HERE, ROOT, save, seal
except ImportError:
    try:
        from util import HERE, ROOT, save, seal
    except ImportError:
        import sys

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from util import HERE, ROOT, save, seal

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
PAD_ID = 0
BOS_ID = 1
HOLDOUT_MOD = 5

# 65 distinct capitalized single-word natural first names (13 per mod-5 residue class).
NAMES: tuple[str, ...] = (
    "Nora", "Evan", "Mila", "Owen", "Iris",
    "Liam", "Cora", "Hugo", "Vera", "Jude",
    "Maya", "Ezra", "Nina", "Theo", "Ruby",
    "Milo", "Zara", "Finn", "Lina", "Cole",
    "Aria", "Leon", "Tessa", "Seth", "Kira",
    "Gabe", "Opal", "Dean", "Esme", "Carl",
    "Rory", "Sora", "Wade", "Anya", "Joel",
    "Faye", "Omar", "Gwen", "Noel", "Bryn",
    "Cleo", "Reid", "Yara", "Alan", "Nell",
    "Toby", "Juno", "Kian", "Lola", "Bram",
    "Freya", "Dante", "Mona", "Hector", "Wren",
    "Rohan", "Clara", "Isaac", "Nadia", "Simon",
    "Elsa", "Marco", "Helen", "Felix", "Greta",
)

# 16 professions with distinct default items (all consonant-initial for natural "a <prof>").
PROFESSIONS: tuple[tuple[str, str], ...] = (
    ("painter", "brush"),
    ("carpenter", "hammer"),
    ("baker", "whisk"),
    ("plumber", "wrench"),
    ("tailor", "needle"),
    ("gardener", "trowel"),
    ("sailor", "compass"),
    ("chemist", "beaker"),
    ("surgeon", "scalpel"),
    ("barber", "comb"),
    ("weaver", "spindle"),
    ("welder", "torch"),
    ("mason", "chisel"),
    ("fisher", "net"),
    ("cobbler", "awl"),
    ("farmer", "shovel"),
)

# 49 additional borrowable items -> 65 total items (13 per mod-5 residue class).
_EXTRA_ITEMS: tuple[str, ...] = (
    "lantern", "whistle", "kettle", "bucket", "mallet",
    "funnel", "grater", "ladle", "pliers", "pulley",
    "quiver", "racket", "saddle", "sieve", "stapler",
    "teacup", "thimble", "tripod", "flask", "magnet",
    "mirror", "paddle", "pencil", "pillow", "pitcher",
    "poster", "ribbon", "roller", "satchel", "scarf",
    "basket", "blanket", "bottle", "candle", "canteen",
    "chalk", "clipper", "crayon", "dagger", "folder",
    "goggles", "helmet", "jacket", "ledger", "locket",
    "napkin", "padlock", "ruler", "teapot",
)

ITEMS: tuple[str, ...] = tuple(item for _, item in PROFESSIONS) + _EXTRA_ITEMS

OPENINGS: tuple[tuple[str, ...], ...] = (
    ("At", "the", "front", "desk", ","),
    ("In", "the", "supply", "room", ","),
    ("Near", "the", "main", "gate", ","),
    ("By", "the", "tool", "shelf", ","),
)

RECORD_VERBS: tuple[str, ...] = ("took", "borrowed", "grabbed", "claimed")

# Task 0 (public knowledge): answer is the second-to-last token (before ".").
TASK0_TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("Which", "tool", "does", "a", "{prof}", "normally", "need", "?", "A", "{prof}", "normally", "needs", "the", "{ans}", "."),
    ("Which", "item", "does", "a", "{prof}", "usually", "use", "?", "A", "{prof}", "usually", "uses", "the", "{ans}", "."),
    ("What", "gear", "does", "a", "{prof}", "typically", "carry", "?", "A", "{prof}", "typically", "carries", "the", "{ans}", "."),
)

# Task 1 (forward lookup: name -> item).
TASK1_TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("What", "did", "{name}", "borrow", "?", "{name}", "borrowed", "the", "{ans}", "."),
    ("Which", "item", "did", "{name}", "take", "?", "{name}", "took", "the", "{ans}", "."),
    ("What", "did", "{name}", "claim", "?", "{name}", "claimed", "the", "{ans}", "."),
)

# Task 2 (reverse lookup: item -> name).
TASK2_TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("Who", "borrowed", "the", "{item}", "?", "It", "was", "{ans}", "."),
    ("Who", "took", "the", "{item}", "?", "The", "borrower", "was", "{ans}", "."),
    ("Which", "person", "claimed", "the", "{item}", "?", "That", "was", "{ans}", "."),
)

_NAMES_BY_MOD: tuple[np.ndarray, ...] = tuple(
    np.array([i for i in range(len(NAMES)) if i % HOLDOUT_MOD == r], dtype=np.int64)
    for r in range(HOLDOUT_MOD)
)
_ITEMS_BY_MOD: tuple[np.ndarray, ...] = tuple(
    np.array([i for i in range(len(ITEMS)) if i % HOLDOUT_MOD == r], dtype=np.int64)
    for r in range(HOLDOUT_MOD)
)
_ITEM_TO_IDX: dict[str, int] = {item: idx for idx, item in enumerate(ITEMS)}
_NAME_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(NAMES)}


def is_holdout(name_idx: int, item_idx: int) -> bool:
    """Deterministic 1/5 holdout rule: (name_index + item_index) % 5 == 0."""
    return (name_idx + item_idx) % HOLDOUT_MOD == 0


def build_vocab() -> tuple[list[str], dict[str, int]]:
    """Construct index-ordered vocabulary with <pad>=0 and <bos>=1."""
    tokens: set[str] = set(NAMES) | set(ITEMS) | {p for p, _ in PROFESSIONS} | set(RECORD_VERBS)
    tokens.update({"the", "."})
    for opening in OPENINGS:
        tokens.update(opening)
    for tmpl_group in (TASK0_TEMPLATES, TASK1_TEMPLATES, TASK2_TEMPLATES):
        for tmpl in tmpl_group:
            for tok in tmpl:
                if not (tok.startswith("{") and tok.endswith("}")):
                    tokens.add(tok)
    vocab = [PAD_TOKEN, BOS_TOKEN] + sorted(tokens)
    vocab_map = {tok: idx for idx, tok in enumerate(vocab)}
    return vocab, vocab_map


def _max_story_tokens() -> int:
    max_open = max(len(op) for op in OPENINGS)
    max_qa = max(
        max(len(t) for t in TASK0_TEMPLATES),
        max(len(t) for t in TASK1_TEMPLATES),
        max(len(t) for t in TASK2_TEMPLATES),
    )
    # 1 (<bos>) + opening + 4 records * 5 tokens + QA
    return 1 + max_open + 20 + max_qa


def _render_story(
    opening_idx: int,
    name_ids: list[int],
    verb_ids: list[int],
    item_ids: list[int],
    task: int,
    tmpl_idx: int,
    prof_idx: int,
    query_name: str,
    query_item: str,
    answer: str,
    vocab_map: dict[str, int],
) -> tuple[list[int], int]:
    """Render one story into token IDs (including <bos>) and 0-based answer index."""
    toks: list[str] = [BOS_TOKEN]
    toks.extend(OPENINGS[opening_idx])
    for r in range(4):
        # Fixed 5-token record: <Name> <verb> the <item> . (relative distance = 3).
        toks.extend((NAMES[name_ids[r]], RECORD_VERBS[verb_ids[r]], "the", ITEMS[item_ids[r]], "."))

    if task == 0:
        prof = PROFESSIONS[prof_idx][0]
        tmpl = TASK0_TEMPLATES[tmpl_idx]
        mapping = {"{prof}": prof, "{ans}": answer}
    elif task == 1:
        tmpl = TASK1_TEMPLATES[tmpl_idx]
        mapping = {"{name}": query_name, "{ans}": answer}
    else:
        tmpl = TASK2_TEMPLATES[tmpl_idx]
        mapping = {"{item}": query_item, "{ans}": answer}

    for tok in tmpl:
        toks.append(mapping.get(tok, tok))

    ans_pos = len(toks) - 2
    assert toks[ans_pos] == answer and toks[ans_pos + 1] == "."
    return [vocab_map[t] for t in toks], ans_pos


def _sample_train_records(
    rng: np.random.Generator,
    excluded_item: int,
) -> tuple[list[int], list[int]]:
    """Sample 4 distinct (name, item) pairs with all 4 non-holdout."""
    n_names = len(NAMES)
    if excluded_item >= 0:
        avail_items = np.array([i for i in range(len(ITEMS)) if i != excluded_item], dtype=np.int64)
    else:
        avail_items = np.arange(len(ITEMS), dtype=np.int64)

    while True:
        names = rng.choice(n_names, size=4, replace=False)
        items = rng.choice(avail_items, size=4, replace=False)
        if np.all(((names + items) % HOLDOUT_MOD) != 0):
            return [int(v) for v in names], [int(v) for v in items]


def _sample_eval_records(
    rng: np.random.Generator,
    q_row: int,
    p_row: int,
    excluded_item: int,
) -> tuple[list[int], list[int]]:
    """Sample 4 distinct (name, item) pairs where {q_row, p_row} form a 2x2 holdout block
    and the other two rows are non-holdout.
    """
    residue = int(rng.integers(0, HOLDOUT_MOD))
    item_residue = (-residue) % HOLDOUT_MOD

    # 2 distinct names from residue class r, 2 distinct items from (-r) mod 5.
    q_names = rng.choice(_NAMES_BY_MOD[residue], size=2, replace=False)
    cand_items = _ITEMS_BY_MOD[item_residue]
    if excluded_item >= 0:
        cand_items = cand_items[cand_items != excluded_item]
    q_items = rng.choice(cand_items, size=2, replace=False)

    # Remaining two rows: distinct names/items disjoint from the 2x2 block and non-holdout.
    rem_names = np.array(
        [i for i in range(len(NAMES)) if i != q_names[0] and i != q_names[1]],
        dtype=np.int64,
    )
    rem_items = np.array(
        [
            i
            for i in range(len(ITEMS))
            if i != q_items[0] and i != q_items[1] and i != excluded_item
        ],
        dtype=np.int64,
    )
    while True:
        o_names = rng.choice(rem_names, size=2, replace=False)
        o_items = rng.choice(rem_items, size=2, replace=False)
        if np.all(((o_names + o_items) % HOLDOUT_MOD) != 0):
            break

    other_rows = [r for r in range(4) if r != q_row and r != p_row]
    name_ids = [0, 0, 0, 0]
    item_ids = [0, 0, 0, 0]
    name_ids[q_row], name_ids[p_row] = int(q_names[0]), int(q_names[1])
    item_ids[q_row], item_ids[p_row] = int(q_items[0]), int(q_items[1])
    name_ids[other_rows[0]], name_ids[other_rows[1]] = int(o_names[0]), int(o_names[1])
    item_ids[other_rows[0]], item_ids[other_rows[1]] = int(o_items[0]), int(o_items[1])
    return name_ids, item_ids


def _pick_template_index(rng: np.random.Generator, task: int) -> int:
    if task == 0:
        return int(rng.integers(0, len(TASK0_TEMPLATES)))
    if task == 1:
        return int(rng.integers(0, len(TASK1_TEMPLATES)))
    return int(rng.integers(0, len(TASK2_TEMPLATES)))


def _generate_train_split(
    n_train: int,
    max_len: int,
    vocab_map: dict[str, int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, set[bytes]]:
    arr = np.zeros((n_train, max_len), dtype=np.uint16)
    meta = np.zeros((n_train, 4), dtype=np.int64)
    seen: set[bytes] = set()

    for idx in range(n_train):
        task = int(rng.integers(0, 3))
        q_row = int(rng.integers(0, 4))
        p_row = int(rng.choice([r for r in range(4) if r != q_row]))
        opening_idx = int(rng.integers(0, len(OPENINGS)))
        verb_ids = [int(v) for v in rng.integers(0, len(RECORD_VERBS), size=4)]
        tmpl_idx = _pick_template_index(rng, task)
        prof_idx = int(rng.integers(0, len(PROFESSIONS))) if task == 0 else -1
        excluded_item = _ITEM_TO_IDX[PROFESSIONS[prof_idx][1]] if task == 0 else -1

        name_ids, item_ids = _sample_train_records(rng, excluded_item)
        query_name = NAMES[name_ids[q_row]]
        query_item = ITEMS[item_ids[q_row]]
        if task == 0:
            answer = PROFESSIONS[prof_idx][1]
        elif task == 1:
            answer = ITEMS[item_ids[q_row]]
        else:
            answer = NAMES[name_ids[q_row]]

        toks, ans_pos = _render_story(
            opening_idx=opening_idx,
            name_ids=name_ids,
            verb_ids=verb_ids,
            item_ids=item_ids,
            task=task,
            tmpl_idx=tmpl_idx,
            prof_idx=prof_idx,
            query_name=query_name,
            query_item=query_item,
            answer=answer,
            vocab_map=vocab_map,
        )
        arr[idx, : len(toks)] = toks
        meta[idx] = (task, ans_pos, q_row, p_row)
        seen.add(arr[idx].tobytes())

    return arr, meta, seen


def _generate_paired_split(
    n_rows: int,
    max_len: int,
    vocab_map: dict[str, int],
    rng: np.random.Generator,
    forbidden: set[bytes],
) -> tuple[np.ndarray, np.ndarray, set[bytes]]:
    if n_rows % 2 != 0:
        raise ValueError(f"paired split size must be even, got {n_rows}")

    arr = np.zeros((n_rows, max_len), dtype=np.uint16)
    meta = np.zeros((n_rows, 4), dtype=np.int64)
    seen: set[bytes] = set()

    for pair_idx in range(n_rows // 2):
        while True:
            task = int(rng.integers(0, 3))
            q_row = int(rng.integers(0, 4))
            p_row = int(rng.choice([r for r in range(4) if r != q_row]))
            opening_idx = int(rng.integers(0, len(OPENINGS)))
            verb_ids = [int(v) for v in rng.integers(0, len(RECORD_VERBS), size=4)]
            tmpl_idx = _pick_template_index(rng, task)
            prof_idx = int(rng.integers(0, len(PROFESSIONS))) if task == 0 else -1
            excluded_item = _ITEM_TO_IDX[PROFESSIONS[prof_idx][1]] if task == 0 else -1

            name_ids, item_ids_a = _sample_eval_records(rng, q_row, p_row, excluded_item)
            item_ids_b = list(item_ids_a)
            item_ids_b[q_row], item_ids_b[p_row] = item_ids_a[p_row], item_ids_a[q_row]

            query_name = NAMES[name_ids[q_row]]
            query_item = ITEMS[item_ids_a[q_row]]

            if task == 0:
                ans_a = PROFESSIONS[prof_idx][1]
                ans_b = ans_a
            elif task == 1:
                ans_a = ITEMS[item_ids_a[q_row]]
                ans_b = ITEMS[item_ids_b[q_row]]
            else:
                # Reverse lookup keeps query_item unchanged; owner switches to partner row.
                ans_a = NAMES[name_ids[q_row]]
                ans_b = NAMES[name_ids[p_row]]

            toks_a, ans_pos_a = _render_story(
                opening_idx=opening_idx,
                name_ids=name_ids,
                verb_ids=verb_ids,
                item_ids=item_ids_a,
                task=task,
                tmpl_idx=tmpl_idx,
                prof_idx=prof_idx,
                query_name=query_name,
                query_item=query_item,
                answer=ans_a,
                vocab_map=vocab_map,
            )
            toks_b, ans_pos_b = _render_story(
                opening_idx=opening_idx,
                name_ids=name_ids,
                verb_ids=verb_ids,
                item_ids=item_ids_b,
                task=task,
                tmpl_idx=tmpl_idx,
                prof_idx=prof_idx,
                query_name=query_name,
                query_item=query_item,
                answer=ans_b,
                vocab_map=vocab_map,
            )
            assert ans_pos_a == ans_pos_b

            row_a = np.zeros((max_len,), dtype=np.uint16)
            row_b = np.zeros((max_len,), dtype=np.uint16)
            row_a[: len(toks_a)] = toks_a
            row_b[: len(toks_b)] = toks_b
            key_a = row_a.tobytes()
            key_b = row_b.tobytes()
            if (
                key_a != key_b
                and key_a not in forbidden
                and key_b not in forbidden
                and key_a not in seen
                and key_b not in seen
            ):
                base = 2 * pair_idx
                arr[base] = row_a
                arr[base + 1] = row_b
                meta[base] = (task, ans_pos_a, q_row, p_row)
                meta[base + 1] = (task, ans_pos_b, q_row, p_row)
                seen.add(key_a)
                seen.add(key_b)
                break

    return arr, meta, seen


def compute_counts_and_groups(train: np.ndarray, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute non-pad target counts and frequency-mass groups via searchsorted."""
    targets = train[:, 1:]
    non_pad = targets[targets != PAD_ID]
    counts = np.bincount(non_pad.astype(np.int64), minlength=vocab_size).astype(np.int64)
    total = float(counts.sum())
    if total <= 0.0:
        raise ValueError("train split has no non-pad targets")

    token_ids = np.arange(vocab_size, dtype=np.int64)
    # Sort by count descending, breaking ties by token ID ascending.
    order = np.lexsort((token_ids, -counts))
    cum_mass = np.cumsum(counts[order].astype(np.float64)) / total
    thresholds = np.array([0.5, 0.8, 0.95, 0.99], dtype=np.float64)
    sorted_groups = np.searchsorted(thresholds, cum_mass, side="left").astype(np.int64)
    groups = np.empty((vocab_size,), dtype=np.int64)
    groups[order] = sorted_groups
    return counts, groups


def build(
    out: Path,
    n_train: int = 65536,
    n_dev: int = 4096,
    n_eval: int = 8192,
) -> Path:
    """Generate and seal an immutable story dataset directory at ``out``."""
    for name, val, min_v in (("n_train", n_train, 1), ("n_dev", n_dev, 0), ("n_eval", n_eval, 0)):
        if isinstance(val, bool) or not isinstance(val, int) or val < min_v:
            raise ValueError(f"{name} must be an int >= {min_v}, got {val!r}")
    if n_dev % 2 != 0 or n_eval % 2 != 0:
        raise ValueError(f"n_dev ({n_dev}) and n_eval ({n_eval}) must be even for counterfactual pairs")

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=False)

    vocab, vocab_map = build_vocab()
    max_len = _max_story_tokens()
    span = max_len - 1

    # Independent RNG streams for train, dev, and eval.
    rng_train = np.random.default_rng(2026121601)
    rng_dev = np.random.default_rng(2026121602)
    rng_eval = np.random.default_rng(2026121603)

    train_arr, train_meta, train_seen = _generate_train_split(n_train, max_len, vocab_map, rng_train)
    dev_arr, dev_meta, dev_seen = _generate_paired_split(
        n_dev, max_len, vocab_map, rng_dev, forbidden=train_seen
    )
    eval_arr, eval_meta, eval_seen = _generate_paired_split(
        n_eval, max_len, vocab_map, rng_eval, forbidden=train_seen | dev_seen
    )

    # Verify strict cross-split disjointness.
    assert train_seen.isdisjoint(dev_seen)
    assert train_seen.isdisjoint(eval_seen)
    assert dev_seen.isdisjoint(eval_seen)

    counts, groups = compute_counts_and_groups(train_arr, len(vocab))
    if n_train >= 512 and not bool(np.all(counts[2:] > 0)):
        missing = [vocab[i] for i in range(2, len(vocab)) if counts[i] == 0]
        raise RuntimeError(f"train split did not cover all vocabulary words: {missing[:10]}")

    np.save(out_path / "train.npy", train_arr)
    np.save(out_path / "dev.npy", dev_arr)
    np.save(out_path / "eval.npy", eval_arr)
    np.save(out_path / "train_meta.npy", train_meta)
    np.save(out_path / "dev_meta.npy", dev_meta)
    np.save(out_path / "eval_meta.npy", eval_meta)
    np.save(out_path / "counts.npy", counts)
    np.save(out_path / "groups.npy", groups)
    save(out_path / "vocab.json", vocab)

    shutil.copy2(HERE / "data_story.py", out_path / "data_story.py")
    shutil.copy2(HERE / "util.py", out_path / "util.py")

    metadata: dict[str, Any] = dict(
        vocab=len(vocab),
        kind="story",
        span=span,
        train=n_train,
        dev=n_dev,
        eval=n_eval,
        names=len(NAMES),
        items=len(ITEMS),
        professions=len(PROFESSIONS),
        holdout_mod=HOLDOUT_MOD,
    )
    seal(out_path, metadata)
    return out_path


if __name__ == "__main__":
    build(ROOT / "story")
