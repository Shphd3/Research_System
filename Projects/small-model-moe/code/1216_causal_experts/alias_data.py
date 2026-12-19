"""Multi-alias transfer corpus with strict donor holdout and isomorphic inputs across rule structures."""
from __future__ import annotations

import hashlib
import random
import shutil
from pathlib import Path

import numpy as np

try:
    from . import data_badge
    from .util import HERE, ROOT, save, seal
except ImportError:
    import data_badge
    from util import HERE, ROOT, save, seal

PAD = data_badge.PAD
BOS = data_badge.BOS
PAD_ID = data_badge.PAD_ID
BOS_ID = data_badge.BOS_ID

PROFESSIONS = data_badge.PROFESSIONS
PROFESSION_TOOLS = data_badge.PROFESSION_TOOLS
TOOLS = data_badge.TOOLS
TOOL_OWNER = data_badge.TOOL_OWNER
ANIMALS = data_badge.ANIMALS
OPENINGS = data_badge.OPENINGS
RECORD_VERBS = data_badge.RECORD_VERBS
QUERY_FRAMES = data_badge.QUERY_FRAMES

DEV_DELTAS = data_badge.DEV_DELTAS
EVAL_DELTAS = data_badge.EVAL_DELTAS
TRAIN_DELTAS = data_badge.TRAIN_DELTAS

RECORD_PROF_POS = data_badge.RECORD_PROF_POS
RECORD_TOOL_POS = data_badge.RECORD_TOOL_POS
QUERY_POS = data_badge.QUERY_POS
ANS_POS = data_badge.ANS_POS
SEQ_LEN = data_badge.SEQ_LEN

EXTRA_ALIASES: tuple[str, ...] = (
    "emblem",
    "crest",
    "poster",
    "banner",
    "pin",
    "sticker",
    "logo",
    "icon",
    "label",
    "pennant",
    "medal",
    "seal",
    "medallion",
    "patch",
)
ALIASES: tuple[str, ...] = (*data_badge.QUERIES, *EXTRA_ALIASES)
VOCAB: list[str] = [*data_badge.VOCAB, *EXTRA_ALIASES]
VOCAB_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}

DEFAULT_ANIMAL = "robin"
DEFAULT_ANIMAL_ID = VOCAB_ID[DEFAULT_ANIMAL]

VALID_CONDITIONS: tuple[str, ...] = ("cluster", "nested", "single")
NESTED_FLIP_DONOR_POSITIONS: tuple[int, ...] = (0, 4, 8, 12)

ALIAS_IDS: tuple[int, ...] = tuple(VOCAB_ID[a] for a in ALIASES)
_PROF_TOOL_IDX: tuple[tuple[int, int], ...] = data_badge._PROF_TOOL_IDX
_TOOL_IDS: tuple[int, ...] = tuple(VOCAB_ID[t] for t in TOOLS)
_ANIMAL_IDS: tuple[int, ...] = tuple(VOCAB_ID[a] for a in ANIMALS)

# Static vocabulary and domain invariants.
assert len(ALIASES) == 16
assert len(VOCAB) == len(data_badge.VOCAB) + 14
assert len(VOCAB) == len(set(VOCAB)), "Vocabulary tokens must be unique."
assert all(tok and not any(ch.isspace() for ch in tok) for tok in VOCAB)
assert DEFAULT_ANIMAL_ID == data_badge._DEFAULT_ANIMAL_IDS[0]


def _stream_seed(world: int, tag: str) -> int:
    digest = hashlib.sha256(f"alias_data:world={world}:tag={tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "little")


def _sample_alias_groups(world: int) -> tuple[tuple[int, ...], ...]:
    """Randomly partition the 16 aliases into 4 groups of 4 (first = head, rest = tail)."""
    rng = random.Random(_stream_seed(world, "alias_groups"))
    perm = list(range(len(ALIASES)))
    rng.shuffle(perm)
    return tuple(tuple(perm[4 * g : 4 * g + 4]) for g in range(4))


def _sample_donors(world: int) -> tuple[int, ...]:
    """Sample a world-level permutation of the 16 donor professions."""
    rng = random.Random(_stream_seed(world, "donors"))
    donors = list(range(len(PROFESSIONS)))
    rng.shuffle(donors)
    return tuple(donors)


def _flip_donor_pairs(perm: tuple[int, ...], flip_donors: tuple[int, ...]) -> tuple[int, ...]:
    out = list(perm)
    for donor in flip_donors:
        t0, t1 = _PROF_TOOL_IDX[donor]
        out[t0], out[t1] = out[t1], out[t0]
    return tuple(out)


def _sample_avoiding_perm(
    rng: random.Random,
    avoid: tuple[tuple[int, ...], ...],
    n: int,
) -> tuple[int, ...]:
    """Sample a permutation of ``0..n-1`` disjoint from all permutations in ``avoid`` at every index."""
    cand = list(range(n))
    for _ in range(10000):
        rng.shuffle(cand)
        if all(all(cand[t] != prev[t] for prev in avoid) for t in range(n)):
            return tuple(cand)

    # Deterministic augmenting-path fallback (guaranteed to exist for len(avoid) < n).
    allowed: list[list[int]] = [
        [a for a in range(n) if all(a != prev[t] for prev in avoid)]
        for t in range(n)
    ]
    for row in allowed:
        rng.shuffle(row)
    match_a = [-1] * n

    def _dfs(t: int, visited: list[bool]) -> bool:
        for a in allowed[t]:
            if visited[a]:
                continue
            visited[a] = True
            if match_a[a] == -1 or _dfs(match_a[a], visited):
                match_a[a] = t
                return True
        return False

    for t in range(n):
        if not _dfs(t, [False] * n):
            raise RuntimeError("Failed to construct disjoint tool->animal permutation.")
    res = [0] * n
    for a, t in enumerate(match_a):
        res[t] = a
    return tuple(res)


def _sample_pair_disjoint_perm(rng: random.Random, base: tuple[int, ...]) -> tuple[int, ...]:
    """Sample a permutation of 32 animals whose per-profession output pairs are disjoint from ``base``."""
    n_prof = len(PROFESSIONS)
    base_pairs = [{base[2 * p], base[2 * p + 1]} for p in range(n_prof)]
    cand = list(range(len(TOOLS)))
    for _ in range(10000):
        rng.shuffle(cand)
        if all(
            cand[2 * p] not in base_pairs[p] and cand[2 * p + 1] not in base_pairs[p]
            for p in range(n_prof)
        ):
            return tuple(cand)

    # Deterministic cyclic-profession fallback (strictly pair-disjoint).
    fallback: list[int] = [0] * len(TOOLS)
    for p in range(n_prof):
        src = (p + 1) % n_prof
        fallback[2 * p] = base[2 * src]
        fallback[2 * p + 1] = base[2 * src + 1]
    return tuple(fallback)


def _sample_group_maps(
    world: int,
    kind: str,
    donors: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Sample the 4 group rules (32 tools -> 32 animals) with identical group 0 across conditions."""
    rng = random.Random(_stream_seed(world, "maps"))
    n = len(TOOLS)
    p0_list = list(range(n))
    rng.shuffle(p0_list)
    p0 = tuple(p0_list)

    if kind == "single":
        return (p0, p0, p0, p0)

    if kind == "nested":
        p2 = _sample_pair_disjoint_perm(rng, p0)
        flip_donors = tuple(donors[pos] for pos in NESTED_FLIP_DONOR_POSITIONS)
        g1 = _flip_donor_pairs(p0, flip_donors)
        g3 = _flip_donor_pairs(p2, flip_donors)
        return (p0, g1, p2, g3)

    if kind == "cluster":
        g1 = _sample_avoiding_perm(rng, (p0,), n)
        g2 = _sample_avoiding_perm(rng, (p0, g1), n)
        g3 = _sample_avoiding_perm(rng, (p0, g1, g2), n)
        return (p0, g1, g2, g3)

    raise ValueError(f"kind must be one of {VALID_CONDITIONS}, got {kind!r}")


def _render_alias_doc(
    opening_idx: int,
    verb_idx: int,
    qframe_idx: int,
    alias_idx: int,
    profs: tuple[int, int, int, int],
    tools: tuple[int, int, int, int],
    ans_id: int,
) -> tuple[int, ...]:
    """Render a 36-token story via ``data_badge._render_doc`` with ``alias_idx`` at ``QUERY_POS``."""
    doc = data_badge._render_doc(opening_idx, verb_idx, qframe_idx, 0, profs, tools, ans_id)
    qtok = ALIAS_IDS[alias_idx]
    if doc[QUERY_POS] == qtok:
        return doc
    return doc[:QUERY_POS] + (qtok,) + doc[QUERY_POS + 1 :]


def _sample_anomalous_for_donor(
    rng: random.Random,
    deltas: tuple[int, ...],
    donor_j: int,
    fixed_tool: int | None = None,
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
    """Sample a swapped-tool anomalous pair for a given donor profession ``donor_j``."""
    n_prof = len(PROFESSIONS)
    delta = deltas[rng.randrange(len(deltas))]
    i = (donor_j - delta) % n_prof
    others = [p for p in range(n_prof) if p != i and p != donor_j]
    o1, o2 = rng.sample(others, 2)

    order = [0, 1, 2, 3]
    rng.shuffle(order)
    anom_row, donor_row, o1_row, o2_row = order

    profs_list = [0, 0, 0, 0]
    profs_list[anom_row] = i
    profs_list[donor_row] = donor_j
    profs_list[o1_row] = o1
    profs_list[o2_row] = o2
    profs = (profs_list[0], profs_list[1], profs_list[2], profs_list[3])

    j_tools = _PROF_TOOL_IDX[donor_j]
    if fixed_tool is None:
        pick = rng.randrange(2)
        k_a = j_tools[pick]
        k_b = j_tools[1 - pick]
    else:
        k_a = fixed_tool
        k_b = j_tools[1] if fixed_tool == j_tools[0] else j_tools[0]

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
    return (
        opening_idx,
        verb_idx,
        qframe_idx,
        profs,
        (tools_a[0], tools_a[1], tools_a[2], tools_a[3]),
        (tools_b[0], tools_b[1], tools_b[2], tools_b[3]),
        k_a,
        k_b,
        anom_row,
        donor_row,
    )


def _generate_train(
    small: bool,
    rng: random.Random,
    alias_groups: tuple[tuple[int, ...], ...],
    donors: tuple[int, ...],
    group_maps: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    seen: set[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray]:
    scale = 16 if small else 1
    head_norm = 9984 // scale
    tail_norm = 768 // scale
    tail_anom_per_tool = 32 // scale
    tail_train_tools = [t for j in donors[:4] for t in _PROF_TOOL_IDX[j]]

    alias_to_group: dict[int, int] = {}
    # Each plan entry: (task, alias_idx, fixed_tool_idx_or_neg1)
    plan: list[tuple[int, int, int]] = []
    for g, grp in enumerate(alias_groups):
        for a in grp:
            alias_to_group[a] = g
        head = grp[0]
        plan.extend([(0, head, -1)] * head_norm)
        if not small:
            for t in range(len(TOOLS)):
                plan.extend([(1, head, t)] * 104)
        else:
            # 208 = 3328 // 16 per head: 6 per tool + 1 extra per donor (13 per donor).
            for t in range(len(TOOLS)):
                plan.extend([(1, head, t)] * 6)
            for j in range(len(PROFESSIONS)):
                extra_t = _PROF_TOOL_IDX[j][(g + j) % 2]
                plan.append((1, head, extra_t))

        for tail in grp[1:]:
            plan.extend([(0, tail, -1)] * tail_norm)
            for t in tail_train_tools:
                plan.extend([(2, tail, t)] * tail_anom_per_tool)

    rng.shuffle(plan)

    seqs: list[tuple[int, ...]] = []
    metas: list[tuple[int, int, int, int]] = []
    max_attempts = 1024

    for task, alias_idx, tool_idx in plan:
        g = alias_to_group[alias_idx]
        for _ in range(max_attempts):
            if task == 0:
                op, verb, qf, profs, tools, ans_id = data_badge._sample_normal_sample(rng, 0)
                seq = _render_alias_doc(op, verb, qf, alias_idx, profs, tools, ans_id)
                meta = (0, ANS_POS, -1, -1)
            else:
                donor_j = tool_idx // 2
                op, verb, qf, profs, tools_a, _, k_a, _, anom_row, donor_row = (
                    _sample_anomalous_for_donor(rng, TRAIN_DELTAS, donor_j, fixed_tool=tool_idx)
                )
                ans_id = _ANIMAL_IDS[group_maps[g][k_a]]
                seq = _render_alias_doc(op, verb, qf, alias_idx, profs, tools_a, ans_id)
                meta = (task, ANS_POS, anom_row, donor_row)
            prefix = seq[:ANS_POS]
            if prefix not in seen:
                seen.add(prefix)
                seqs.append(seq)
                metas.append(meta)
                break
        else:
            raise RuntimeError("Exceeded retry budget while generating unique train documents.")

    return np.asarray(seqs, dtype=np.uint16), np.asarray(metas, dtype=np.int64)


def _generate_event_split(
    n_norm_events: int,
    n_anom_events: int,
    deltas: tuple[int, ...],
    split_donors: tuple[int, ...],
    rng: random.Random,
    alias_groups: tuple[tuple[int, ...], ...],
    group_maps: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    seen: set[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray]:
    if n_anom_events % len(split_donors) != 0:
        raise ValueError("n_anom_events must be divisible by the number of split donors.")

    alias_to_group = [0] * len(ALIASES)
    alias_is_head = [False] * len(ALIASES)
    for g, grp in enumerate(alias_groups):
        for pos, a in enumerate(grp):
            alias_to_group[a] = g
            alias_is_head[a] = pos == 0

    repeats = n_anom_events // len(split_donors)
    event_plan: list[tuple[bool, int]] = [(False, -1)] * n_norm_events + [
        (True, d) for d in split_donors for _ in range(repeats)
    ]
    rng.shuffle(event_plan)

    # Guarantee the first 64 rows (first 2 events) contain both normal and anomalous (head + tail).
    if len(event_plan) >= 2 and event_plan[0][0] == event_plan[1][0]:
        for idx in range(2, len(event_plan)):
            if event_plan[idx][0] != event_plan[0][0]:
                event_plan[1], event_plan[idx] = event_plan[idx], event_plan[1]
                break

    seqs: list[tuple[int, ...]] = []
    metas: list[tuple[int, int, int, int]] = []
    max_attempts = 1024

    for is_anom, donor_j in event_plan:
        for _ in range(max_attempts):
            if not is_anom:
                op, verb, qf, profs, tools_a, ans_id = data_badge._sample_normal_sample(rng, 0)
                r1, r2 = rng.sample(range(4), 2)
                profs_b_list = list(profs)
                tools_b_list = list(tools_a)
                profs_b_list[r1], profs_b_list[r2] = profs_b_list[r2], profs_b_list[r1]
                tools_b_list[r1], tools_b_list[r2] = tools_b_list[r2], tools_b_list[r1]
                profs_a = profs
                profs_b = (profs_b_list[0], profs_b_list[1], profs_b_list[2], profs_b_list[3])
                tools_b = (tools_b_list[0], tools_b_list[1], tools_b_list[2], tools_b_list[3])
                event_seqs: list[tuple[int, ...]] = []
                event_metas: list[tuple[int, int, int, int]] = []
                for alias_idx in range(len(ALIASES)):
                    seq_a = _render_alias_doc(op, verb, qf, alias_idx, profs_a, tools_a, ans_id)
                    seq_b = _render_alias_doc(op, verb, qf, alias_idx, profs_b, tools_b, ans_id)
                    meta = (0, ANS_POS, -1, -1)
                    event_seqs.append(seq_a)
                    event_seqs.append(seq_b)
                    event_metas.append(meta)
                    event_metas.append(meta)
            else:
                (
                    op,
                    verb,
                    qf,
                    profs,
                    tools_a,
                    tools_b,
                    k_a,
                    k_b,
                    anom_row,
                    donor_row,
                ) = _sample_anomalous_for_donor(rng, deltas, donor_j, fixed_tool=None)
                event_seqs = []
                event_metas = []
                for alias_idx in range(len(ALIASES)):
                    g = alias_to_group[alias_idx]
                    ans_a = _ANIMAL_IDS[group_maps[g][k_a]]
                    ans_b = _ANIMAL_IDS[group_maps[g][k_b]]
                    seq_a = _render_alias_doc(op, verb, qf, alias_idx, profs, tools_a, ans_a)
                    seq_b = _render_alias_doc(op, verb, qf, alias_idx, profs, tools_b, ans_b)
                    task = 1 if alias_is_head[alias_idx] else 2
                    meta = (task, ANS_POS, anom_row, donor_row)
                    event_seqs.append(seq_a)
                    event_seqs.append(seq_b)
                    event_metas.append(meta)
                    event_metas.append(meta)

            prefixes = [s[:ANS_POS] for s in event_seqs]
            if len(set(prefixes)) == len(prefixes) and all(p not in seen for p in prefixes):
                seen.update(prefixes)
                seqs.extend(event_seqs)
                metas.extend(event_metas)
                break
        else:
            raise RuntimeError("Exceeded retry budget while generating unique paired events.")

    return np.asarray(seqs, dtype=np.uint16), np.asarray(metas, dtype=np.int64)


def build(out: Path, world: int, kind: str, small: bool = False) -> Path:
    """Build and seal the multi-alias transfer corpus for ``kind`` in cluster/nested/single."""
    if isinstance(world, bool) or not isinstance(world, int):
        raise ValueError("world must be an int.")
    if kind not in VALID_CONDITIONS:
        raise ValueError(f"kind must be one of {VALID_CONDITIONS}, got {kind!r}")
    if not isinstance(small, bool):
        raise ValueError("small must be a bool.")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)

    alias_groups = _sample_alias_groups(world)
    donors = _sample_donors(world)
    group_maps = _sample_group_maps(world, kind, donors)

    rng_train = random.Random(_stream_seed(world, "train"))
    rng_dev = random.Random(_stream_seed(world, "dev"))
    rng_eval = random.Random(_stream_seed(world, "eval"))

    scale = 16 if small else 1
    seen: set[tuple[int, ...]] = set()
    train, train_meta = _generate_train(small, rng_train, alias_groups, donors, group_maps, seen)
    dev, dev_meta = _generate_event_split(
        n_norm_events=64 // scale,
        n_anom_events=128 // scale,
        deltas=DEV_DELTAS,
        split_donors=donors[4:8],
        rng=rng_dev,
        alias_groups=alias_groups,
        group_maps=group_maps,
        seen=seen,
    )
    eval_arr, eval_meta = _generate_event_split(
        n_norm_events=128 // scale,
        n_anom_events=256 // scale,
        deltas=EVAL_DELTAS,
        split_donors=donors[8:16],
        rng=rng_eval,
        alias_groups=alias_groups,
        group_maps=group_maps,
        seen=seen,
    )

    counts, groups = data_badge._compute_counts_and_groups(train, len(VOCAB))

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
        "condition": kind,
        "small": bool(small),
        "groups": [[ALIAS_IDS[a] for a in grp] for grp in alias_groups],
        "maps": [[_ANIMAL_IDS[a] for a in m] for m in group_maps],
        "donors": list(donors),
        "aliases": list(ALIAS_IDS),
        "tool_ids": list(_TOOL_IDS),
        "alias_tokens": list(ALIASES),
        "professions": list(PROFESSIONS),
        "profession_tools": {
            prof: list(pair) for prof, pair in zip(PROFESSIONS, PROFESSION_TOOLS)
        },
        "tools": list(TOOLS),
        "animals": list(ANIMALS),
        "default_animal": DEFAULT_ANIMAL,
        "default_animal_id": int(DEFAULT_ANIMAL_ID),
        "donor_splits": {
            "train_tail": list(donors[:4]),
            "dev": list(donors[4:8]),
            "eval": list(donors[8:16]),
        },
        "nested_flip_donor_positions": list(NESTED_FLIP_DONOR_POSITIONS),
        "nested_flip_donors": [donors[pos] for pos in NESTED_FLIP_DONOR_POSITIONS],
        "holdout_deltas": {
            "train": list(TRAIN_DELTAS),
            "dev": list(DEV_DELTAS),
            "eval": list(EVAL_DELTAS),
        },
        "query_pos": QUERY_POS,
        "ans_pos": ANS_POS,
        "seq_len": SEQ_LEN,
        "record_prof_positions": list(RECORD_PROF_POS),
        "record_tool_positions": list(RECORD_TOOL_POS),
    }
    save(out / "truth.json", truth)

    shutil.copy2(Path(__file__).resolve(), out / "alias_data.py")
    shutil.copy2(Path(data_badge.__file__).resolve(), out / "data_badge.py")
    shutil.copy2(HERE / "util.py", out / "util.py")

    seal(
        out,
        {
            "kind": "alias",
            "condition": kind,
            "world": int(world),
            "small": bool(small),
            "vocab": len(VOCAB),
            "span": SEQ_LEN - 1,
            "train": int(len(train)),
            "dev": int(len(dev)),
            "eval": int(len(eval_arr)),
        },
    )
    return out
