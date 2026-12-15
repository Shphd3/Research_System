"""Deterministic input schedules for the proposed controlled comparison."""
from itertools import chain

from roster import make_board, examples, rng


def panels(namespace, seed, start, count, *, band="ordinary", view="original"):
    for index in range(start, start + count):
        b = make_board(namespace, seed, index, band)
        yield list(examples(b, seed + 1, view))


def training_batch(prefix, seed, stage, update):
    """Independent tables for practice, joint requests and the AB-only diagnostic."""
    if update < 1:
        raise ValueError("updates start at 1")
    if stage == "warm":
        only, joint = 30, 0
    elif stage == "mix":
        only, joint = 57, 2
    elif stage == "ab":
        only, joint = 0, 12
    else:
        raise ValueError(stage)
    name = f"{prefix}-{stage}"
    single = (b[:4] for b in panels(name + "-one", seed, only * (update - 1), only))
    dual = (b[4:5 if stage == "ab" else 10] for b in
            panels(name + "-two", seed, joint * (update - 1), joint))
    batch = list(chain.from_iterable(chain(single, dual)))
    rng("shuffle", name, seed, update).shuffle(batch)
    return batch


def split_batch(batch, policy):
    """Return only admissible inputs and choices. Targets are separate for the loss."""
    if policy not in {"oracle", "random", "learned", "dense"}:
        raise ValueError(policy)
    # The scheduler knows whether the example is single practice. Inside a
    # combination batch the scorer never receives a task ID or answer position.
    for arity in (1, 2):
        block = [(x, y) for x, y in batch if len(y["oracle"]) == arity]
        if not block:
            continue
        dispatch = {}
        if arity == 1:
            dispatch["single"] = [y["oracle"] for _, y in block]
        elif policy == "oracle":
            dispatch["oracle"] = [y["oracle"] for _, y in block]
        elif policy == "random":
            dispatch["random_pair"] = [y["random"] for _, y in block]
        masks = [[i in y["answers"] for i in range(1, 17)] for _, y in block]
        yield arity, [x for x, _ in block], dispatch, masks


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    from collections import Counter
    for phase, expected in [("warm", {1: 120}), ("mix", {1: 228, 2: 12}), ("ab", {2: 12})]:
        items = training_batch("engineering", 37, phase, 1)
        assert items == training_batch("engineering", 37, phase, 1)
        ids = lambda stream: {y["key"] for x, y in stream}
        assert not ids(items) & ids(training_batch("engineering", 37, phase, 2))
        for arm in ("dense", "learned", "oracle", "random"):
            parts = list(split_batch(items, arm))
            assert {k: len(q) for k, q, _, _ in parts} == expected
            for k, q, choice, masks in parts:
                assert all(set(x) == {"question", "rows"} for x in q)
                assert all(sum(t) == (4 if k == 1 else 1) for t in masks)
                if k == 2 and arm in {"dense", "learned"}:
                    assert choice == {}
                if k == 2 and phase == "mix" and choice:
                    counts = Counter(chain.from_iterable(next(iter(choice.values()))))
                    assert counts == {j: 6 for j in range(4)}
        print(phase, expected, "PASS")
