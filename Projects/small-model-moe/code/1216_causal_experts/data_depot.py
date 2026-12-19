from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .data_story import (
        BOS_ID,
        BOS_TOKEN,
        ITEMS as _STORY_ITEMS,
        PAD_ID,
        PAD_TOKEN,
        compute_counts_and_groups,
    )
    from .util import HERE, ROOT, save, seal
except ImportError:
    try:
        from data_story import (
            BOS_ID,
            BOS_TOKEN,
            ITEMS as _STORY_ITEMS,
            PAD_ID,
            PAD_TOKEN,
            compute_counts_and_groups,
        )
        from util import HERE, ROOT, save, seal
    except ImportError:
        import sys

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from data_story import (
            BOS_ID,
            BOS_TOKEN,
            ITEMS as _STORY_ITEMS,
            PAD_ID,
            PAD_TOKEN,
            compute_counts_and_groups,
        )
        from util import HERE, ROOT, save, seal

NUM_ITEMS = 64
NUM_COLORS = 8
NUM_HIGH_FREQ = 8
NUM_GROUPS = 5
RARE_PER_GROUP = 32
NUM_RARE = NUM_GROUPS * RARE_PER_GROUP  # 160
NUM_DEPOTS = NUM_HIGH_FREQ + NUM_RARE  # 168

HIGH_FREQ_REPS = 88  # 8 * 64 * 88 = 45,056
RARE_TRAIN_PER_COLOR = 2  # 8 * 2 = 16 regular train items per rare depot
RARE_TRAIN_REPS = 8  # 160 * 16 * 8 = 20,480
NUM_TRAIN = NUM_HIGH_FREQ * NUM_ITEMS * HIGH_FREQ_REPS + NUM_RARE * (NUM_COLORS * RARE_TRAIN_PER_COLOR) * RARE_TRAIN_REPS  # 65,536
NUM_EVAL_PAIRS = NUM_RARE * 24  # 3,840 pairs -> 7,680 rows each for dev and eval

DEPOT_ITEMS: tuple[str, ...] = _STORY_ITEMS[:NUM_ITEMS]

COLORS: tuple[str, ...] = (
    "amber", "blue", "crimson", "green",
    "ivory", "olive", "silver", "violet",
)

# 14 * 12 = 168 distinct single-word fictional English place names (letters only, no digits).
_DEPOT_PREFIXES: tuple[str, ...] = (
    "Alder", "Ash", "Birch", "Briar", "Cedar", "Elm", "Fern",
    "Hazel", "Linden", "Maple", "Oak", "Pine", "Rowan", "West",
)
_DEPOT_SUFFIXES: tuple[str, ...] = (
    "brook", "burgh", "crest", "dale", "field", "ford",
    "haven", "holm", "mere", "port", "ridge", "vale",
)
RAW_DEPOT_NAMES: tuple[str, ...] = tuple(
    p + s for p in _DEPOT_PREFIXES for s in _DEPOT_SUFFIXES
)

# 4 natural English short templates: depot before item, color only at second-to-last token.
TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("At", "{depot}", "depot", ",", "a", "clerk", "inspected", "the", "{item}", ".", "The", "label", "was", "{color}", "."),
    ("In", "{depot}", "warehouse", ",", "a", "worker", "checked", "the", "{item}", ".", "Its", "tag", "was", "{color}", "."),
    ("At", "{depot}", "station", ",", "staff", "logged", "the", "{item}", ".", "The", "mark", "was", "{color}", "."),
    ("From", "{depot}", "yard", ",", "an", "agent", "packed", "the", "{item}", ".", "The", "sticker", "was", "{color}", "."),
)


def build_vocab(depot_names: list[str]) -> tuple[list[str], dict[str, int]]:
    """Build index-ordered vocabulary with <pad>=0 and <bos>=1."""
    tokens: set[str] = set(depot_names) | set(DEPOT_ITEMS) | set(COLORS)
    for tmpl in TEMPLATES:
        for tok in tmpl:
            if not (tok.startswith("{") and tok.endswith("}")):
                tokens.add(tok)
    vocab = [PAD_TOKEN, BOS_TOKEN] + sorted(tokens)
    return vocab, {tok: idx for idx, tok in enumerate(vocab)}


def _build_template_tables(
    vocab_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Precompute uint16 template token arrays and placeholder positions (0-based with <bos>)."""
    max_len = 1 + max(len(t) for t in TEMPLATES)
    n_tmpl = len(TEMPLATES)
    table = np.zeros((n_tmpl, max_len), dtype=np.uint16)
    depot_pos = np.zeros((n_tmpl,), dtype=np.int64)
    item_pos = np.zeros((n_tmpl,), dtype=np.int64)
    ans_pos = np.zeros((n_tmpl,), dtype=np.int64)

    for t_idx, tmpl in enumerate(TEMPLATES):
        table[t_idx, 0] = BOS_ID
        for offset, tok in enumerate(tmpl, start=1):
            if tok == "{depot}":
                depot_pos[t_idx] = offset
            elif tok == "{item}":
                item_pos[t_idx] = offset
            elif tok == "{color}":
                ans_pos[t_idx] = offset
            else:
                table[t_idx, offset] = vocab_map[tok]
        assert depot_pos[t_idx] < item_pos[t_idx] < ans_pos[t_idx]
        assert ans_pos[t_idx] == len(tmpl) - 1  # second-to-last token before final "."
    return table, depot_pos, item_pos, ans_pos, max_len


def _sample_color_permutations(rng: np.random.Generator) -> np.ndarray:
    """Return [5, 8] color permutations: group 0 is identity; 5 outputs per color are all distinct."""
    base_perm = rng.permutation(NUM_COLORS)
    inv_perm = np.argsort(base_perm)
    nonzero_shifts = rng.permutation(np.arange(1, NUM_COLORS))[: NUM_GROUPS - 1]
    shifts = np.concatenate([np.array([0], dtype=np.int64), nonzero_shifts])

    color_map = np.empty((NUM_GROUPS, NUM_COLORS), dtype=np.int64)
    for g in range(NUM_GROUPS):
        color_map[g] = base_perm[(inv_perm + shifts[g]) % NUM_COLORS]
    return color_map


def _render_rows(
    depot_ids: np.ndarray,
    item_ids: np.ndarray,
    ans_color_ids: np.ndarray,
    tmpl_ids: np.ndarray,
    table: np.ndarray,
    depot_pos: np.ndarray,
    item_pos: np.ndarray,
    ans_pos: np.ndarray,
    depot_vocab_ids: np.ndarray,
    item_vocab_ids: np.ndarray,
    color_vocab_ids: np.ndarray,
) -> np.ndarray:
    arr = table[tmpl_ids].copy()
    rows = np.arange(depot_ids.shape[0], dtype=np.int64)
    arr[rows, depot_pos[tmpl_ids]] = depot_vocab_ids[depot_ids]
    arr[rows, item_pos[tmpl_ids]] = item_vocab_ids[item_ids]
    arr[rows, ans_pos[tmpl_ids]] = color_vocab_ids[ans_color_ids]
    return arr


def build(out: Path, world: int = 1) -> Path:
    """Generate and seal a deterministic depot color-remapping world at ``out``."""
    if isinstance(world, bool) or not isinstance(world, int) or world < 0:
        raise ValueError(f"world must be a non-negative int, got {world!r}")

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=False)

    rng = np.random.default_rng(np.random.SeedSequence([20261216, world]))

    # 1. Independently shuffle the 168 depot names (8 high-freq + 5 groups x 32 rare).
    depot_names = [RAW_DEPOT_NAMES[int(i)] for i in rng.permutation(NUM_DEPOTS)]
    depot_groups = np.zeros((NUM_DEPOTS,), dtype=np.int64)
    for d in range(NUM_HIGH_FREQ, NUM_DEPOTS):
        depot_groups[d] = (d - NUM_HIGH_FREQ) // RARE_PER_GROUP

    # 2. Assign 64 items uniformly into 8 colors (8 each): 2 hard (1 dev, 1 eval) + 6 regular.
    item_perm = rng.permutation(NUM_ITEMS)
    item_default_color = np.empty((NUM_ITEMS,), dtype=np.int64)
    hard_dev_items = np.empty((NUM_COLORS,), dtype=np.int64)
    hard_eval_items = np.empty((NUM_COLORS,), dtype=np.int64)
    reg_by_color = np.empty((NUM_COLORS, 6), dtype=np.int64)

    for c in range(NUM_COLORS):
        chunk = item_perm[8 * c : 8 * (c + 1)]
        item_default_color[chunk] = c
        hard_dev_items[c] = chunk[0]
        hard_eval_items[c] = chunk[1]
        reg_by_color[c] = chunk[2:]

    hard_item_set = set(int(i) for i in np.concatenate([hard_dev_items, hard_eval_items]))
    reg_item_list = sorted(set(range(NUM_ITEMS)) - hard_item_set)

    # 3. Color permutations for groups 0..4 (group 0 identity; 5 distinct outcomes per color).
    color_map = _sample_color_permutations(rng)

    # 4. Per rare depot, partition each color's 6 regular items into 2 train / 2 dev / 2 eval.
    #    The first 3 depots of each group cycle a random 6-item split so every group is
    #    guaranteed to cover all 48 regular items in train, dev, and eval.
    rare_train_items = np.empty((NUM_RARE, NUM_COLORS * 2), dtype=np.int64)
    rare_dev_reg = np.empty((NUM_RARE, NUM_COLORS * 2), dtype=np.int64)
    rare_eval_reg = np.empty((NUM_RARE, NUM_COLORS * 2), dtype=np.int64)

    for g in range(NUM_GROUPS):
        for c in range(NUM_COLORS):
            base6 = reg_by_color[c][rng.permutation(6)]
            for local_d in range(RARE_PER_GROUP):
                r_idx = g * RARE_PER_GROUP + local_d
                if local_d < 3:
                    rot = np.roll(base6, 2 * local_d)
                else:
                    rot = reg_by_color[c][rng.permutation(6)]
                rare_train_items[r_idx, 2 * c : 2 * c + 2] = rot[0:2]
                rare_dev_reg[r_idx, 2 * c : 2 * c + 2] = rot[2:4]
                rare_eval_reg[r_idx, 2 * c : 2 * c + 2] = rot[4:6]

    vocab, vocab_map = build_vocab(depot_names)
    table, depot_pos, item_pos, ans_pos, max_len = _build_template_tables(vocab_map)
    span = max_len - 1

    depot_vocab_ids = np.array([vocab_map[n] for n in depot_names], dtype=np.uint16)
    item_vocab_ids = np.array([vocab_map[it] for it in DEPOT_ITEMS], dtype=np.uint16)
    color_vocab_ids = np.array([vocab_map[col] for col in COLORS], dtype=np.uint16)

    # 5. Build train split: 8 * 64 * 88 high-freq + 160 * 16 * 8 rare regular = 65,536, shuffled.
    hf_depots = np.repeat(np.arange(NUM_HIGH_FREQ, dtype=np.int64), NUM_ITEMS * HIGH_FREQ_REPS)
    hf_items = np.tile(np.repeat(np.arange(NUM_ITEMS, dtype=np.int64), HIGH_FREQ_REPS), NUM_HIGH_FREQ)
    hf_tasks = np.zeros_like(hf_depots)

    rare_d_ids = np.arange(NUM_HIGH_FREQ, NUM_DEPOTS, dtype=np.int64)
    tr_rare_depots = np.repeat(rare_d_ids, NUM_COLORS * RARE_TRAIN_PER_COLOR * RARE_TRAIN_REPS)
    tr_rare_items = np.repeat(rare_train_items.reshape(-1), RARE_TRAIN_REPS)
    tr_rare_groups = depot_groups[tr_rare_depots]
    tr_rare_tasks = np.where(tr_rare_groups == 0, 1, 2).astype(np.int64)

    train_depots = np.concatenate([hf_depots, tr_rare_depots])
    train_items = np.concatenate([hf_items, tr_rare_items])
    train_tasks = np.concatenate([hf_tasks, tr_rare_tasks])
    assert train_depots.shape[0] == NUM_TRAIN

    perm_train = rng.permutation(NUM_TRAIN)
    train_depots = train_depots[perm_train]
    train_items = train_items[perm_train]
    train_tasks = train_tasks[perm_train]

    train_groups = depot_groups[train_depots]
    train_def_colors = item_default_color[train_items]
    train_ans_colors = color_map[train_groups, train_def_colors]
    train_tmpls = rng.integers(0, len(TEMPLATES), size=NUM_TRAIN, dtype=np.int64)

    train_arr = _render_rows(
        train_depots,
        train_items,
        train_ans_colors,
        train_tmpls,
        table,
        depot_pos,
        item_pos,
        ans_pos,
        depot_vocab_ids,
        item_vocab_ids,
        color_vocab_ids,
    )
    train_meta = np.stack(
        [
            train_tasks,
            ans_pos[train_tmpls],
            train_depots,
            train_items,
            train_groups,
            color_vocab_ids[train_def_colors].astype(np.int64),
            train_tmpls,
        ],
        axis=1,
    )

    # 6. Build paired dev and eval splits: 160 * 24 * 2 = 7,680 rows each.
    #    Even rows = rare depot; odd rows = same-template, same-item high-freq counterpart.
    def _build_paired_split(reg_mat: np.ndarray, hard_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hard_tile = np.broadcast_to(hard_vec[None, :], (NUM_RARE, hard_vec.shape[0]))
        pair_items = np.concatenate([reg_mat, hard_tile], axis=1).reshape(-1)  # [3840]
        pair_is_hard = np.tile(
            np.concatenate([np.zeros(16, dtype=bool), np.ones(8, dtype=bool)]),
            NUM_RARE,
        )
        pair_rare_depots = np.repeat(rare_d_ids, 24)
        n_pairs = pair_items.shape[0]
        assert n_pairs == NUM_EVAL_PAIRS

        pair_hf_depots = rng.integers(0, NUM_HIGH_FREQ, size=n_pairs, dtype=np.int64)
        pair_tmpls = rng.integers(0, len(TEMPLATES), size=n_pairs, dtype=np.int64)

        depots = np.empty((2 * n_pairs,), dtype=np.int64)
        depots[0::2] = pair_rare_depots
        depots[1::2] = pair_hf_depots

        items = np.repeat(pair_items, 2)
        tmpls = np.repeat(pair_tmpls, 2)
        groups = depot_groups[depots]
        def_colors = item_default_color[items]
        ans_colors = color_map[groups, def_colors]

        rare_groups = depot_groups[pair_rare_depots]
        rare_tasks = np.where(
            pair_is_hard,
            np.where(rare_groups == 0, 3, 4),
            np.where(rare_groups == 0, 1, 2),
        ).astype(np.int64)
        tasks = np.zeros((2 * n_pairs,), dtype=np.int64)
        tasks[0::2] = rare_tasks

        arr = _render_rows(
            depots,
            items,
            ans_colors,
            tmpls,
            table,
            depot_pos,
            item_pos,
            ans_pos,
            depot_vocab_ids,
            item_vocab_ids,
            color_vocab_ids,
        )
        meta = np.stack(
            [
                tasks,
                ans_pos[tmpls],
                depots,
                items,
                groups,
                color_vocab_ids[def_colors].astype(np.int64),
                tmpls,
            ],
            axis=1,
        )
        return arr, meta

    dev_arr, dev_meta = _build_paired_split(rare_dev_reg, hard_dev_items)
    eval_arr, eval_meta = _build_paired_split(rare_eval_reg, hard_eval_items)

    # 7. Counts, groups, vocab coverage, and rare (depot, item) disjointness checks.
    counts, groups = compute_counts_and_groups(train_arr, len(vocab))
    if not bool(np.all(counts[2:] > 0)):
        missing = [vocab[i] for i in range(2, len(vocab)) if counts[i] == 0]
        raise RuntimeError(f"train split missed vocabulary tokens: {missing[:10]}")

    rare_tr_pairs = set(zip(tr_rare_depots.tolist(), tr_rare_items.tolist()))
    rare_dv_pairs = set(zip(dev_meta[0::2, 2].tolist(), dev_meta[0::2, 3].tolist()))
    rare_ev_pairs = set(zip(eval_meta[0::2, 2].tolist(), eval_meta[0::2, 3].tolist()))
    assert rare_tr_pairs.isdisjoint(rare_dv_pairs)
    assert rare_tr_pairs.isdisjoint(rare_ev_pairs)
    assert rare_dv_pairs.isdisjoint(rare_ev_pairs)

    np.save(out_path / "train.npy", train_arr)
    np.save(out_path / "dev.npy", dev_arr)
    np.save(out_path / "eval.npy", eval_arr)
    np.save(out_path / "train_meta.npy", train_meta)
    np.save(out_path / "dev_meta.npy", dev_meta)
    np.save(out_path / "eval_meta.npy", eval_meta)
    np.save(out_path / "counts.npy", counts)
    np.save(out_path / "groups.npy", groups)
    save(out_path / "vocab.json", vocab)

    truth: dict[str, Any] = dict(
        world=world,
        items=list(DEPOT_ITEMS),
        colors=list(COLORS),
        color_vocab_ids=[int(v) for v in color_vocab_ids],
        depots=depot_names,
        high_freq_depots=list(range(NUM_HIGH_FREQ)),
        depot_groups=[int(g) for g in depot_groups],
        item_default_color=[int(c) for c in item_default_color],
        hard_items=sorted(hard_item_set),
        hard_dev_items=[int(i) for i in hard_dev_items],
        hard_eval_items=[int(i) for i in hard_eval_items],
        regular_items=reg_item_list,
        group_color_map=[[int(v) for v in row] for row in color_map],
        templates=[list(t) for t in TEMPLATES],
    )
    save(out_path / "truth.json", truth)

    shutil.copy2(HERE / "data_depot.py", out_path / "data_depot.py")
    shutil.copy2(HERE / "data_story.py", out_path / "data_story.py")
    shutil.copy2(HERE / "util.py", out_path / "util.py")

    seal(
        out_path,
        dict(
            vocab=len(vocab),
            kind="depot",
            span=span,
            train=int(train_arr.shape[0]),
            dev=int(dev_arr.shape[0]),
            eval=int(eval_arr.shape[0]),
            world=world,
        ),
    )
    return out_path


if __name__ == "__main__":
    build(ROOT / "corpus_depot1")
