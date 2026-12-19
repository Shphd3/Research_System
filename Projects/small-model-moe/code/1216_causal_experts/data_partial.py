from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import data_depot as d
    from .util import HERE, save, seal
except ImportError:
    try:
        import data_depot as d
        from util import HERE, save, seal
    except ImportError:
        import sys

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        import data_depot as d
        from util import HERE, save, seal

_MAX_PERM_TRIES_PER_ROW = 20000
_MAX_LATIN_RESTARTS = 32


def _has_non_commuting_pair(color_map: np.ndarray) -> bool:
    """Return True iff at least one pair of special group permutations does not commute."""
    for a in range(1, color_map.shape[0]):
        for b in range(a + 1, color_map.shape[0]):
            p, q = color_map[a], color_map[b]
            if not np.array_equal(p[q], q[p]):
                return True
    return False


def _sample_independent_color_permutations(rng: np.random.Generator) -> np.ndarray:
    """Sample [5, 8] color permutations via independent row-wise rejection sampling.

    Group 0 is fixed identity; groups 1..4 are sampled independently until every column
    has 5 pairwise distinct values (a 5x8 Latin rectangle without cyclic-shift structure)
    and at least one pair of special permutations does not commute.
    """
    for _ in range(_MAX_LATIN_RESTARTS):
        color_map = np.empty((d.NUM_GROUPS, d.NUM_COLORS), dtype=np.int64)
        color_map[0] = np.arange(d.NUM_COLORS, dtype=np.int64)
        ok = True
        for g in range(1, d.NUM_GROUPS):
            found = False
            for _ in range(_MAX_PERM_TRIES_PER_ROW):
                cand = rng.permutation(d.NUM_COLORS)
                if not np.any(color_map[:g] == cand[None, :]):
                    color_map[g] = cand
                    found = True
                    break
            if not found:
                ok = False
                break
        if ok and _has_non_commuting_pair(color_map):
            assert _has_non_commuting_pair(color_map)
            return color_map
    raise RuntimeError("failed to sample valid non-commuting Latin rectangle color permutations")


def build(out: Path, world: int = 1) -> Path:
    """Generate and seal a partial-color-observation depot world at ``out``."""
    if isinstance(world, bool) or not isinstance(world, int) or world < 0:
        raise ValueError(f"world must be a non-negative int, got {world!r}")

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=False)

    # Independent SeedSequence distinct from data_depot.build.
    rng = np.random.default_rng(np.random.SeedSequence([20261216, 99173, world]))

    # 1. Independently shuffle the 168 depot names (8 high-freq + 5 groups x 32 rare).
    depot_names = [d.RAW_DEPOT_NAMES[int(i)] for i in rng.permutation(d.NUM_DEPOTS)]
    depot_groups = np.zeros((d.NUM_DEPOTS,), dtype=np.int64)
    for dep in range(d.NUM_HIGH_FREQ, d.NUM_DEPOTS):
        depot_groups[dep] = (dep - d.NUM_HIGH_FREQ) // d.RARE_PER_GROUP

    # 2. Assign 64 items into 8 colors (8 each): 1 hard dev + 1 hard eval + 6 regular.
    item_perm = rng.permutation(d.NUM_ITEMS)
    item_default_color = np.empty((d.NUM_ITEMS,), dtype=np.int64)
    hard_dev_items = np.empty((d.NUM_COLORS,), dtype=np.int64)
    hard_eval_items = np.empty((d.NUM_COLORS,), dtype=np.int64)
    reg_by_color = np.empty((d.NUM_COLORS, 6), dtype=np.int64)

    for c in range(d.NUM_COLORS):
        chunk = item_perm[8 * c : 8 * (c + 1)]
        item_default_color[chunk] = c
        hard_dev_items[c] = chunk[0]
        hard_eval_items[c] = chunk[1]
        reg_by_color[c] = chunk[2:]

    hard_item_set = set(int(i) for i in np.concatenate([hard_dev_items, hard_eval_items]))
    reg_item_list = sorted(set(range(d.NUM_ITEMS)) - hard_item_set)

    # 3. Independent non-commuting Latin-rectangle color permutations for groups 0..4.
    color_map = _sample_independent_color_permutations(rng)
    assert _has_non_commuting_pair(color_map)

    # 4. Pair each group's 32 rare depots into 16 complementary 4-color subsets, then shuffle.
    #    Every color is seen by exactly 16 depots per group.
    train_color_mask = np.zeros((d.NUM_RARE, d.NUM_COLORS), dtype=bool)
    train_colors_list: list[list[int]] = [[] for _ in range(d.NUM_RARE)]

    for g in range(d.NUM_GROUPS):
        subsets: list[list[int]] = []
        for _ in range(d.RARE_PER_GROUP // 2):
            p8 = rng.permutation(d.NUM_COLORS)
            subsets.append(sorted(int(c) for c in p8[:4]))
            subsets.append(sorted(int(c) for c in p8[4:]))
        order = rng.permutation(d.RARE_PER_GROUP)
        for local_d in range(d.RARE_PER_GROUP):
            r_idx = g * d.RARE_PER_GROUP + local_d
            cols = subsets[int(order[local_d])]
            train_colors_list[r_idx] = cols
            train_color_mask[r_idx, cols] = True

    # 5. Per rare depot regular item splits:
    #    - 4 seen colors: 4 train + 1 dev + 1 eval (guaranteed full 6-item group train coverage)
    #    - 4 unseen colors: 0 train + 3 dev + 3 eval
    rare_train_items = np.empty((d.NUM_RARE, 16), dtype=np.int64)
    rare_dev_reg = np.empty((d.NUM_RARE, 16), dtype=np.int64)
    rare_eval_reg = np.empty((d.NUM_RARE, 16), dtype=np.int64)

    # Track per-depot write cursors for train (16), dev_reg (16), eval_reg (16).
    tr_cur = np.zeros((d.NUM_RARE,), dtype=np.int64)
    dv_cur = np.zeros((d.NUM_RARE,), dtype=np.int64)
    ev_cur = np.zeros((d.NUM_RARE,), dtype=np.int64)

    for g in range(d.NUM_GROUPS):
        g_start = g * d.RARE_PER_GROUP
        g_end = g_start + d.RARE_PER_GROUP
        for c in range(d.NUM_COLORS):
            seen_local = [r for r in range(g_start, g_end) if train_color_mask[r, c]]
            unseen_local = [r for r in range(g_start, g_end) if not train_color_mask[r, c]]
            assert len(seen_local) == 16 and len(unseen_local) == 16

            # First two seen depots cover all 6 regular items of color c in training.
            base6 = reg_by_color[c][rng.permutation(6)]
            for k, r_idx in enumerate(seen_local):
                if k == 0:
                    p6 = base6
                elif k == 1:
                    p6 = np.roll(base6, -2)  # [2, 3, 4, 5, 0, 1] -> train covers 2,3,4,5
                else:
                    p6 = reg_by_color[c][rng.permutation(6)]
                t0 = int(tr_cur[r_idx])
                rare_train_items[r_idx, t0 : t0 + 4] = p6[0:4]
                tr_cur[r_idx] += 4
                d0 = int(dv_cur[r_idx])
                rare_dev_reg[r_idx, d0 : d0 + 1] = p6[4:5]
                dv_cur[r_idx] += 1
                e0 = int(ev_cur[r_idx])
                rare_eval_reg[r_idx, e0 : e0 + 1] = p6[5:6]
                ev_cur[r_idx] += 1

            for r_idx in unseen_local:
                p6 = reg_by_color[c][rng.permutation(6)]
                d0 = int(dv_cur[r_idx])
                rare_dev_reg[r_idx, d0 : d0 + 3] = p6[0:3]
                dv_cur[r_idx] += 3
                e0 = int(ev_cur[r_idx])
                rare_eval_reg[r_idx, e0 : e0 + 3] = p6[3:6]
                ev_cur[r_idx] += 3

    assert np.all(tr_cur == 16) and np.all(dv_cur == 16) and np.all(ev_cur == 16)

    vocab, vocab_map = d.build_vocab(depot_names)
    table, depot_pos, item_pos, ans_pos, max_len = d._build_template_tables(vocab_map)
    span = max_len - 1

    depot_vocab_ids = np.array([vocab_map[n] for n in depot_names], dtype=np.uint16)
    item_vocab_ids = np.array([vocab_map[it] for it in d.DEPOT_ITEMS], dtype=np.uint16)
    color_vocab_ids = np.array([vocab_map[col] for col in d.COLORS], dtype=np.uint16)

    # 6. Build train split: 8 * 64 * 88 high-freq + 160 * 16 * 8 rare regular = 65,536, shuffled.
    hf_depots = np.repeat(np.arange(d.NUM_HIGH_FREQ, dtype=np.int64), d.NUM_ITEMS * d.HIGH_FREQ_REPS)
    hf_items = np.tile(
        np.repeat(np.arange(d.NUM_ITEMS, dtype=np.int64), d.HIGH_FREQ_REPS),
        d.NUM_HIGH_FREQ,
    )
    hf_tasks = np.zeros_like(hf_depots)

    rare_d_ids = np.arange(d.NUM_HIGH_FREQ, d.NUM_DEPOTS, dtype=np.int64)
    tr_rare_depots = np.repeat(rare_d_ids, 16 * d.RARE_TRAIN_REPS)
    tr_rare_items = np.repeat(rare_train_items.reshape(-1), d.RARE_TRAIN_REPS)
    tr_rare_groups = depot_groups[tr_rare_depots]
    tr_rare_tasks = np.where(tr_rare_groups == 0, 1, 2).astype(np.int64)

    train_depots = np.concatenate([hf_depots, tr_rare_depots])
    train_items = np.concatenate([hf_items, tr_rare_items])
    train_tasks = np.concatenate([hf_tasks, tr_rare_tasks])
    assert train_depots.shape[0] == d.NUM_TRAIN

    perm_train = rng.permutation(d.NUM_TRAIN)
    train_depots = train_depots[perm_train]
    train_items = train_items[perm_train]
    train_tasks = train_tasks[perm_train]

    train_groups = depot_groups[train_depots]
    train_def_colors = item_default_color[train_items]
    train_ans_colors = color_map[train_groups, train_def_colors]
    train_tmpls = rng.integers(0, len(d.TEMPLATES), size=d.NUM_TRAIN, dtype=np.int64)

    train_arr = d._render_rows(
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

    # 7. Build paired dev and eval splits: 160 * 24 * 2 = 7,680 rows each.
    #    task 3/4 strictly mark unseen-color hard items (128 default + 512 special pairs).
    def _build_paired_split(reg_mat: np.ndarray, hard_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hard_tile = np.broadcast_to(hard_vec[None, :], (d.NUM_RARE, hard_vec.shape[0]))
        pair_items = np.concatenate([reg_mat, hard_tile], axis=1).reshape(-1)  # [3840]
        pair_is_hard = np.tile(
            np.concatenate([np.zeros(16, dtype=bool), np.ones(8, dtype=bool)]),
            d.NUM_RARE,
        )
        pair_rare_depots = np.repeat(rare_d_ids, 24)
        n_pairs = pair_items.shape[0]
        assert n_pairs == d.NUM_EVAL_PAIRS

        pair_hf_depots = rng.integers(0, d.NUM_HIGH_FREQ, size=n_pairs, dtype=np.int64)
        pair_tmpls = rng.integers(0, len(d.TEMPLATES), size=n_pairs, dtype=np.int64)

        depots = np.empty((2 * n_pairs,), dtype=np.int64)
        depots[0::2] = pair_rare_depots
        depots[1::2] = pair_hf_depots

        items = np.repeat(pair_items, 2)
        tmpls = np.repeat(pair_tmpls, 2)
        groups = depot_groups[depots]
        def_colors = item_default_color[items]
        ans_colors = color_map[groups, def_colors]

        pair_def_colors = item_default_color[pair_items]
        pair_seen_color = train_color_mask[pair_rare_depots - d.NUM_HIGH_FREQ, pair_def_colors]
        pair_hard_unseen = pair_is_hard & (~pair_seen_color)

        rare_groups = depot_groups[pair_rare_depots]
        rare_tasks = np.where(
            pair_hard_unseen,
            np.where(rare_groups == 0, 3, 4),
            np.where(rare_groups == 0, 1, 2),
        ).astype(np.int64)
        tasks = np.zeros((2 * n_pairs,), dtype=np.int64)
        tasks[0::2] = rare_tasks

        arr = d._render_rows(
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

    # 8. Sanity checks: vocab coverage, rare (depot, item) disjointness, 512 hardest special pairs.
    counts, groups = d.compute_counts_and_groups(train_arr, len(vocab))
    if not bool(np.all(counts[2:] > 0)):
        missing = [vocab[i] for i in range(2, len(vocab)) if counts[i] == 0]
        raise RuntimeError(f"train split missed vocabulary tokens: {missing[:10]}")

    rare_tr_pairs = set(zip(tr_rare_depots.tolist(), tr_rare_items.tolist()))
    rare_dv_pairs = set(zip(dev_meta[0::2, 2].tolist(), dev_meta[0::2, 3].tolist()))
    rare_ev_pairs = set(zip(eval_meta[0::2, 2].tolist(), eval_meta[0::2, 3].tolist()))
    assert rare_tr_pairs.isdisjoint(rare_dv_pairs)
    assert rare_tr_pairs.isdisjoint(rare_ev_pairs)
    assert rare_dv_pairs.isdisjoint(rare_ev_pairs)
    assert int((dev_meta[0::2, 0] == 4).sum()) == 512
    assert int((eval_meta[0::2, 0] == 4).sum()) == 512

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
        items=list(d.DEPOT_ITEMS),
        colors=list(d.COLORS),
        color_vocab_ids=[int(v) for v in color_vocab_ids],
        depots=depot_names,
        high_freq_depots=list(range(d.NUM_HIGH_FREQ)),
        depot_groups=[int(g) for g in depot_groups],
        item_default_color=[int(c) for c in item_default_color],
        hard_items=sorted(hard_item_set),
        hard_dev_items=[int(i) for i in hard_dev_items],
        hard_eval_items=[int(i) for i in hard_eval_items],
        regular_items=reg_item_list,
        group_color_map=[[int(v) for v in row] for row in color_map],
        train_colors=train_colors_list,
        templates=[list(t) for t in d.TEMPLATES],
    )
    save(out_path / "truth.json", truth)

    shutil.copy2(HERE / "data_partial.py", out_path / "data_partial.py")
    shutil.copy2(HERE / "data_depot.py", out_path / "data_depot.py")
    shutil.copy2(HERE / "data_story.py", out_path / "data_story.py")
    shutil.copy2(HERE / "util.py", out_path / "util.py")

    seal(
        out_path,
        dict(
            vocab=len(vocab),
            kind="depot",
            variant="partial",
            span=span,
            train=int(train_arr.shape[0]),
            dev=int(dev_arr.shape[0]),
            eval=int(eval_arr.shape[0]),
            world=world,
        ),
    )
    return out_path


if __name__ == "__main__":
    build(d.ROOT / "corpus_partial1", world=1)
