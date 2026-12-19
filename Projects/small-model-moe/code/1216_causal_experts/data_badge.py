"""Bag-of-words-invariant swapped-tool anomaly and dual-query English corpus."""
from __future__ import annotations

import hashlib
import random
import shutil
from pathlib import Path

import numpy as np

from util import HERE, ROOT, save, seal

PAD = "<pad>"
BOS = "<bos>"
PAD_ID = 0
BOS_ID = 1

# 16 professions with 2 fixed regular tools each (32 tools total, no weapons/projectiles).
PROFESSION_SPECS: tuple[tuple[str, tuple[str, str]], ...] = (
    ("painter", ("brush", "palette")),
    ("gardener", ("trowel", "rake")),
    ("baker", ("whisk", "sifter")),
    ("carpenter", ("ruler", "clamp")),
    ("tailor", ("needle", "thimble")),
    ("florist", ("ribbon", "basket")),
    ("potter", ("sponge", "scraper")),
    ("sailor", ("compass", "rope")),
    ("plumber", ("wrench", "plunger")),
    ("surveyor", ("tripod", "prism")),
    ("musician", ("flute", "tuner")),
    ("chemist", ("beaker", "funnel")),
    ("weaver", ("shuttle", "spindle")),
    ("librarian", ("stamp", "ledger")),
    ("watchmaker", ("loupe", "tweezers")),
    ("astronomer", ("lens", "chart")),
)

PROFESSIONS: tuple[str, ...] = tuple(p for p, _ in PROFESSION_SPECS)
PROFESSION_TOOLS: tuple[tuple[str, str], ...] = tuple(t for _, t in PROFESSION_SPECS)
TOOLS: tuple[str, ...] = tuple(tool for pair in PROFESSION_TOOLS for tool in pair)
TOOL_OWNER: dict[str, int] = {
    tool: prof_idx
    for prof_idx, pair in enumerate(PROFESSION_TOOLS)
    for tool in pair
}

# 32 exception animals shared across badge and flag mappings, plus 2 separate defaults.
ANIMALS: tuple[str, ...] = (
    "zebra", "otter", "falcon", "badger", "salmon", "monkey", "rabbit", "turtle",
    "donkey", "ferret", "walrus", "beaver", "gopher", "iguana", "jaguar", "alpaca",
    "marmot", "osprey", "puffin", "toucan", "weasel", "wombat", "bobcat", "coyote",
    "gibbon", "heron", "koala", "lemur", "magpie", "narwhal", "panda", "quail",
)
DEFAULT_ANIMALS: dict[str, str] = {
    "badge": "robin",
    "flag": "gecko",
}

OPENINGS: tuple[tuple[str, str, str, str], ...] = (
    ("At", "the", "fair", ","),
    ("At", "the", "hall", ","),
    ("At", "the", "pier", ","),
    ("At", "the", "yard", ","),
)
RECORD_VERBS: tuple[str, ...] = ("packed", "brought", "carried")
QUERY_FRAMES: tuple[tuple[str, str], ...] = (
    ("team", "showed"),
    ("group", "displayed"),
)
QUERIES: tuple[str, ...] = ("badge", "flag")

# Holdout deltas for (j - i) % 16 across splits.
DEV_DELTAS: tuple[int, ...] = (1, 2)
EVAL_DELTAS: tuple[int, ...] = (3, 4)
TRAIN_DELTAS: tuple[int, ...] = tuple(
    d for d in range(1, len(PROFESSIONS)) if d not in DEV_DELTAS and d not in EVAL_DELTAS
)

# Fixed 0-based token positions (including <bos> at 0).
# Layout: <bos> (1) + opening (4) + 4 records * 6 (24) + query (7) = 36.
RECORD_PROF_POS: tuple[int, ...] = (6, 12, 18, 24)
RECORD_TOOL_POS: tuple[int, ...] = (9, 15, 21, 27)
QUERY_POS = 31
ANS_POS = 34
SEQ_LEN = 36

_STRUCTURAL_TOKENS: tuple[str, ...] = (
    ",", ".", "At", "the", "The",
    "fair", "hall", "pier", "yard",
    *RECORD_VERBS,
    "team", "group", "showed", "displayed",
    *QUERIES,
)
VOCAB: list[str] = [
    PAD,
    BOS,
    *_STRUCTURAL_TOKENS,
    *PROFESSIONS,
    *TOOLS,
    *ANIMALS,
    DEFAULT_ANIMALS["badge"],
    DEFAULT_ANIMALS["flag"],
]
VOCAB_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}

# Static integrity checks on vocabulary and fixed domain rules.
assert len(PROFESSIONS) == 16
assert len(TOOLS) == 32
assert len(ANIMALS) == 32
assert VOCAB[PAD_ID] == PAD and VOCAB[BOS_ID] == BOS
assert len(VOCAB) == len(set(VOCAB)), "Vocabulary tokens must be unique."
assert all(tok and not any(ch.isspace() for ch in tok) for tok in VOCAB)
assert DEFAULT_ANIMALS["badge"] != DEFAULT_ANIMALS["flag"]
assert set(DEFAULT_ANIMALS.values()).isdisjoint(ANIMALS)
assert dict(PROFESSION_SPECS)["painter"] == ("brush", "palette")

# Precomputed ID tables for fast document rendering.
_OPENING_IDS: tuple[tuple[int, int, int, int], ...] = tuple(
    tuple(VOCAB_ID[w] for w in op) for op in OPENINGS
)
_VERB_IDS: tuple[int, ...] = tuple(VOCAB_ID[v] for v in RECORD_VERBS)
_QUERY_FRAME_IDS: tuple[tuple[int, int], ...] = tuple(
    (VOCAB_ID[noun], VOCAB_ID[verb]) for noun, verb in QUERY_FRAMES
)
_QUERY_IDS: tuple[int, int] = (VOCAB_ID["badge"], VOCAB_ID["flag"])
_PROF_IDS: tuple[int, ...] = tuple(VOCAB_ID[p] for p in PROFESSIONS)
_PROF_TOOL_IDX: tuple[tuple[int, int], ...] = tuple(
    (2 * i, 2 * i + 1) for i in range(len(PROFESSIONS))
)
_TOOL_IDS: tuple[int, ...] = tuple(VOCAB_ID[t] for t in TOOLS)
_ANIMAL_IDS: tuple[int, ...] = tuple(VOCAB_ID[a] for a in ANIMALS)
_DEFAULT_ANIMAL_IDS: tuple[int, int] = (
    VOCAB_ID[DEFAULT_ANIMALS["badge"]],
    VOCAB_ID[DEFAULT_ANIMALS["flag"]],
)
_THE_LOWER = VOCAB_ID["the"]
_THE_UPPER = VOCAB_ID["The"]
_PERIOD = VOCAB_ID["."]


def _stream_seed(world: int, tag: str) -> int:
    digest = hashlib.sha256(f"data_badge:world={world}:tag={tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "little")


def _sample_world_maps(world: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Sample world-dependent badge and flag tool->animal permutations with zero overlap."""
    rng = random.Random(_stream_seed(world, "maps"))
    n = len(TOOLS)
    badge_perm = list(range(n))
    rng.shuffle(badge_perm)

    flag_perm = list(range(n))
    for _ in range(1024):
        rng.shuffle(flag_perm)
        if all(b != f for b, f in zip(badge_perm, flag_perm)):
            return tuple(badge_perm), tuple(flag_perm)
    raise RuntimeError("Failed to sample deranged badge/flag permutations.")


def _render_doc(
    opening_idx: int,
    verb_idx: int,
    qframe_idx: int,
    query_idx: int,
    profs: tuple[int, int, int, int],
    tools: tuple[int, int, int, int],
    ans_id: int,
) -> tuple[int, ...]:
    op = _OPENING_IDS[opening_idx]
    verb = _VERB_IDS[verb_idx]
    qnoun, qverb = _QUERY_FRAME_IDS[qframe_idx]
    qtok = _QUERY_IDS[query_idx]
    return (
        BOS_ID,
        op[0], op[1], op[2], op[3],
        _THE_LOWER, _PROF_IDS[profs[0]], verb, _THE_LOWER, _TOOL_IDS[tools[0]], _PERIOD,
        _THE_UPPER, _PROF_IDS[profs[1]], verb, _THE_LOWER, _TOOL_IDS[tools[1]], _PERIOD,
        _THE_UPPER, _PROF_IDS[profs[2]], verb, _THE_LOWER, _TOOL_IDS[tools[2]], _PERIOD,
        _THE_UPPER, _PROF_IDS[profs[3]], verb, _THE_LOWER, _TOOL_IDS[tools[3]], _PERIOD,
        _THE_UPPER, qnoun, qtok, qverb, _THE_LOWER, ans_id, _PERIOD,
    )


def _sample_normal_sample(
    rng: random.Random,
    query_idx: int,
) -> tuple[int, int, int, tuple[int, int, int, int], tuple[int, int, int, int], int]:
    opening_idx = rng.randrange(len(OPENINGS))
    verb_idx = rng.randrange(len(RECORD_VERBS))
    qframe_idx = rng.randrange(len(QUERY_FRAMES))
    profs = tuple(rng.sample(range(len(PROFESSIONS)), 4))
    tools = tuple(_PROF_TOOL_IDX[p][rng.randrange(2)] for p in profs)
    ans_id = _DEFAULT_ANIMAL_IDS[query_idx]
    return opening_idx, verb_idx, qframe_idx, profs, tools, ans_id


def _sample_anomalous_sample(
    rng: random.Random,
    deltas: tuple[int, ...],
    query_idx: int,
    maps: tuple[tuple[int, ...], tuple[int, ...]],
) -> tuple[
    int,
    int,
    int,
    tuple[int, int, int, int],
    tuple[int, int, int, int],
    tuple[int, int, int, int],
    int,
    int,
    int,
    int,
]:
    n_prof = len(PROFESSIONS)
    i = rng.randrange(n_prof)
    delta = deltas[rng.randrange(len(deltas))]
    j = (i + delta) % n_prof
    others = [p for p in range(n_prof) if p != i and p != j]
    o1, o2 = rng.sample(others, 2)

    order = [0, 1, 2, 3]
    rng.shuffle(order)
    anom_row, donor_row, o1_row, o2_row = order

    profs_list = [0, 0, 0, 0]
    profs_list[anom_row] = i
    profs_list[donor_row] = j
    profs_list[o1_row] = o1
    profs_list[o2_row] = o2
    profs = (profs_list[0], profs_list[1], profs_list[2], profs_list[3])

    j_tools = _PROF_TOOL_IDX[j]
    pick = rng.randrange(2)
    k_a = j_tools[pick]
    k_b = j_tools[1 - pick]
    t_o1 = _PROF_TOOL_IDX[o1][rng.randrange(2)]
    t_o2 = _PROF_TOOL_IDX[o2][rng.randrange(2)]

    tools_a = [0, 0, 0, 0]
    tools_a[anom_row] = k_a
    tools_a[donor_row] = k_b
    tools_a[o1_row] = t_o1
    tools_a[o2_row] = t_o2

    tools_b = list(tools_a)
    tools_b[anom_row] = k_b
    tools_b[donor_row] = k_a

    opening_idx = rng.randrange(len(OPENINGS))
    verb_idx = rng.randrange(len(RECORD_VERBS))
    qframe_idx = rng.randrange(len(QUERY_FRAMES))
    qmap = maps[query_idx]
    ans_a = _ANIMAL_IDS[qmap[k_a]]
    ans_b = _ANIMAL_IDS[qmap[k_b]]
    return (
        opening_idx,
        verb_idx,
        qframe_idx,
        profs,
        (tools_a[0], tools_a[1], tools_a[2], tools_a[3]),
        (tools_b[0], tools_b[1], tools_b[2], tools_b[3]),
        ans_a,
        ans_b,
        anom_row,
        donor_row,
    )


def _generate_train(
    n_train: int,
    rng: random.Random,
    maps: tuple[tuple[int, ...], tuple[int, ...]],
    seen: set[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray]:
    n_anom = n_train // 4
    n_norm = n_train - n_anom
    n_norm_badge = n_norm // 2
    n_norm_flag = n_norm - n_norm_badge
    n_anom_badge = n_anom // 2
    n_anom_flag = n_anom - n_anom_badge

    # (task, query_idx): task 0 normal, 1 anomalous badge, 2 anomalous flag.
    plan: list[tuple[int, int]] = (
        [(0, 0)] * n_norm_badge
        + [(0, 1)] * n_norm_flag
        + [(1, 0)] * n_anom_badge
        + [(2, 1)] * n_anom_flag
    )
    rng.shuffle(plan)

    seqs: list[tuple[int, ...]] = []
    metas: list[tuple[int, int, int, int]] = []
    max_attempts = 1024

    for task, query_idx in plan:
        for _ in range(max_attempts):
            if task == 0:
                op, verb, qf, profs, tools, ans_id = _sample_normal_sample(rng, query_idx)
                seq = _render_doc(op, verb, qf, query_idx, profs, tools, ans_id)
                meta = (0, ANS_POS, -1, -1)
            else:
                op, verb, qf, profs, tools_a, _, ans_a, _, anom_row, donor_row = (
                    _sample_anomalous_sample(rng, TRAIN_DELTAS, query_idx, maps)
                )
                seq = _render_doc(op, verb, qf, query_idx, profs, tools_a, ans_a)
                meta = (task, ANS_POS, anom_row, donor_row)
            if seq not in seen:
                seen.add(seq)
                seqs.append(seq)
                metas.append(meta)
                break
        else:
            raise RuntimeError("Exceeded retry budget while generating unique train documents.")

    return np.asarray(seqs, dtype=np.uint16), np.asarray(metas, dtype=np.int64)


def _generate_paired_split(
    n_docs: int,
    deltas: tuple[int, ...],
    rng: random.Random,
    maps: tuple[tuple[int, ...], tuple[int, ...]],
    seen: set[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray]:
    if n_docs == 0:
        return np.empty((0, SEQ_LEN), dtype=np.uint16), np.empty((0, 4), dtype=np.int64)

    n_pairs = n_docs // 2
    base, rem = divmod(n_pairs, 3)
    n0 = base + (1 if rem > 0 else 0)
    n1 = base + (1 if rem > 1 else 0)
    n2 = base
    n0_badge = n0 // 2
    n0_flag = n0 - n0_badge

    pair_plan: list[tuple[int, int]] = (
        [(0, 0)] * n0_badge
        + [(0, 1)] * n0_flag
        + [(1, 0)] * n1
        + [(2, 1)] * n2
    )
    rng.shuffle(pair_plan)

    seqs: list[tuple[int, ...]] = []
    metas: list[tuple[int, int, int, int]] = []
    max_attempts = 1024

    for task, query_idx in pair_plan:
        for _ in range(max_attempts):
            if task == 0:
                op, verb, qf, profs, tools, ans_id = _sample_normal_sample(rng, query_idx)
                r1, r2 = rng.sample(range(4), 2)
                profs_b = list(profs)
                tools_b = list(tools)
                profs_b[r1], profs_b[r2] = profs_b[r2], profs_b[r1]
                tools_b[r1], tools_b[r2] = tools_b[r2], tools_b[r1]
                seq_a = _render_doc(op, verb, qf, query_idx, profs, tools, ans_id)
                seq_b = _render_doc(
                    op,
                    verb,
                    qf,
                    query_idx,
                    (profs_b[0], profs_b[1], profs_b[2], profs_b[3]),
                    (tools_b[0], tools_b[1], tools_b[2], tools_b[3]),
                    ans_id,
                )
                meta = (0, ANS_POS, -1, -1)
            else:
                (
                    op,
                    verb,
                    qf,
                    profs,
                    tools_a,
                    tools_b,
                    ans_a,
                    ans_b,
                    anom_row,
                    donor_row,
                ) = _sample_anomalous_sample(rng, deltas, query_idx, maps)
                seq_a = _render_doc(op, verb, qf, query_idx, profs, tools_a, ans_a)
                seq_b = _render_doc(op, verb, qf, query_idx, profs, tools_b, ans_b)
                meta = (task, ANS_POS, anom_row, donor_row)

            if seq_a != seq_b and seq_a not in seen and seq_b not in seen:
                seen.add(seq_a)
                seen.add(seq_b)
                seqs.append(seq_a)
                seqs.append(seq_b)
                metas.append(meta)
                metas.append(meta)
                break
        else:
            raise RuntimeError("Exceeded retry budget while generating unique counterfactual pairs.")

    return np.asarray(seqs, dtype=np.uint16), np.asarray(metas, dtype=np.int64)


def _compute_counts_and_groups(train: np.ndarray, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    targets = train[:, 1:].reshape(-1)
    counts = np.bincount(targets, minlength=vocab_size).astype(np.int64)
    counts[PAD_ID] = 0
    order = np.lexsort((np.arange(vocab_size, dtype=np.int64), -counts))
    total = int(counts.sum())
    cdf = np.cumsum(counts[order], dtype=np.float64) / max(total, 1)
    groups = np.empty(vocab_size, dtype=np.int64)
    groups[order] = np.searchsorted([0.5, 0.8, 0.95, 0.99], cdf, side="left")
    return counts, groups


def build(
    out: Path,
    world: int = 1,
    n_train: int = 65536,
    n_dev: int = 6144,
    n_eval: int = 12288,
) -> Path:
    """Build and seal the bag-of-words-invariant swapped-tool badge/flag dataset."""
    if isinstance(world, bool) or not isinstance(world, int):
        raise ValueError("world must be an int.")
    for name, val in (("n_train", n_train), ("n_dev", n_dev), ("n_eval", n_eval)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative int.")
    if n_train < 1:
        raise ValueError("n_train must be at least 1.")
    if n_dev % 2 != 0 or n_eval % 2 != 0:
        raise ValueError("n_dev and n_eval must be even because samples are paired.")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)

    badge_perm, flag_perm = _sample_world_maps(world)
    maps = (badge_perm, flag_perm)

    rng_train = random.Random(_stream_seed(world, "train"))
    rng_dev = random.Random(_stream_seed(world, "dev"))
    rng_eval = random.Random(_stream_seed(world, "eval"))

    seen: set[tuple[int, ...]] = set()
    train, train_meta = _generate_train(n_train, rng_train, maps, seen)
    dev, dev_meta = _generate_paired_split(n_dev, DEV_DELTAS, rng_dev, maps, seen)
    eval_arr, eval_meta = _generate_paired_split(n_eval, EVAL_DELTAS, rng_eval, maps, seen)

    counts, groups = _compute_counts_and_groups(train, len(VOCAB))

    np.save(out / "train.npy", train)
    np.save(out / "dev.npy", dev)
    np.save(out / "eval.npy", eval_arr)
    np.save(out / "train_meta.npy", train_meta)
    np.save(out / "dev_meta.npy", dev_meta)
    np.save(out / "eval_meta.npy", eval_meta)
    np.save(out / "counts.npy", counts)
    np.save(out / "groups.npy", groups)

    save(out / "vocab.json", VOCAB)
    truth = {
        "world": int(world),
        "professions": list(PROFESSIONS),
        "profession_tools": {
            prof: list(pair) for prof, pair in zip(PROFESSIONS, PROFESSION_TOOLS)
        },
        "tools": list(TOOLS),
        "animals": list(ANIMALS),
        "default_animals": dict(DEFAULT_ANIMALS),
        "badge_map": {
            TOOLS[idx]: ANIMALS[animal_idx] for idx, animal_idx in enumerate(badge_perm)
        },
        "flag_map": {
            TOOLS[idx]: ANIMALS[animal_idx] for idx, animal_idx in enumerate(flag_perm)
        },
        "queries": list(QUERIES),
        "holdout_deltas": {
            "train": list(TRAIN_DELTAS),
            "dev": list(DEV_DELTAS),
            "eval": list(EVAL_DELTAS),
        },
        "ans_pos": ANS_POS,
        "seq_len": SEQ_LEN,
        "record_prof_positions": list(RECORD_PROF_POS),
        "record_tool_positions": list(RECORD_TOOL_POS),
    }
    save(out / "truth.json", truth)

    shutil.copy2(Path(__file__).resolve(), out / "data_badge.py")
    shutil.copy2(HERE / "util.py", out / "util.py")

    seal(
        out,
        {
            "kind": "badge",
            "world": int(world),
            "vocab": len(VOCAB),
            "span": SEQ_LEN - 1,
            "train": int(n_train),
            "dev": int(n_dev),
            "eval": int(n_eval),
        },
    )
    return out


if __name__ == "__main__":
    build(ROOT / "badge")
