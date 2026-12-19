"""Two-word scheme-name construction and vectorized array conversion with invariant unigram marginals."""
from __future__ import annotations

from typing import Dict

import numpy as np

__all__ = ["build", "convert", "decode"]

_GROUP_SHIFTS = (
    (np.array([1, 2, 5, 6], dtype=np.int64), 0),
    (np.array([3, 4, 7, 8], dtype=np.int64), 1),
    (np.array([9, 10, 11, 12], dtype=np.int64), 2),
)


def _validate_pairs(pairs: np.ndarray) -> None:
    if not isinstance(pairs, np.ndarray) or pairs.shape != (13, 2) or pairs.dtype != np.int64:
        raise ValueError("pairs must be an int64 ndarray of shape (13, 2)")
    if int(pairs[0, 0]) != 73 or int(pairs[0, 1]) != 72:
        raise ValueError(f"pairs[0] must be [73, 72], got {pairs[0].tolist()}")
    if int(pairs.min()) < 0 or int(pairs.max()) > 255:
        raise ValueError("pairs values must lie in [0, 255]")
    codes = pairs[:, 0] * 256 + pairs[:, 1]
    if np.unique(codes).size != 13:
        raise ValueError("All 13 rows in pairs must be distinct")


def build(seed: int) -> np.ndarray:
    """Build [13, 2] int64 two-word scheme names with balanced unigram marginals across groups."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    rng = np.random.default_rng([seed, 171219])
    pool = rng.permutation(np.arange(74, 82, dtype=np.int64))
    a_words = pool[:4]
    b_words = pool[4:]

    pairs = np.empty((13, 2), dtype=np.int64)
    pairs[0, 0] = 73
    pairs[0, 1] = 72

    for rows, shift in _GROUP_SHIFTS:
        perm = rng.permutation(4)
        pairs[rows, 0] = a_words[perm]
        pairs[rows, 1] = b_words[(perm + shift) % 4]

    _validate_pairs(pairs)
    return pairs


def convert(
    arrays: Dict[str, np.ndarray],
    words: np.ndarray,
    pairs: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Replace single-word scheme names at columns 43..44 of *_x arrays with two-word pairs."""
    if not isinstance(arrays, dict):
        raise ValueError(f"arrays must be a dict, got {type(arrays).__name__}")
    if not isinstance(words, np.ndarray) or words.shape != (13,) or words.dtype != np.int64:
        raise ValueError("words must be an int64 ndarray of shape (13,)")
    if int(words[0]) != 73 or not np.array_equal(
        np.sort(words[1:]), np.arange(74, 86, dtype=np.int64)
    ):
        raise ValueError("words[0] must be 73 and words[1:] must be a permutation of 74..85")
    _validate_pairs(pairs)

    word_to_idx = np.full(256, -1, dtype=np.int64)
    word_to_idx[words] = np.arange(13, dtype=np.int64)
    pairs_u8 = pairs.astype(np.uint8)

    out: Dict[str, np.ndarray] = {}
    for key, val in arrays.items():
        if not isinstance(key, str) or not isinstance(val, np.ndarray):
            raise ValueError("arrays must map str keys to numpy.ndarray values")
        if key.endswith("_x"):
            if val.ndim != 2 or val.shape[0] < 1 or val.shape[1] != 45 or val.dtype != np.uint8:
                raise ValueError(
                    f"{key!r} must be a non-empty uint8 ndarray of shape (N, 45), "
                    f"got shape={val.shape}, dtype={val.dtype}"
                )
            if not np.all(val[:, 42] == 71):
                raise ValueError(f"{key!r} column 42 must be 71 everywhere")
            if not np.all(val[:, 44] == 72):
                raise ValueError(f"{key!r} column 44 must be 72 everywhere")
            idx = word_to_idx[val[:, 43]]
            if (idx < 0).any():
                raise ValueError(f"{key!r} column 43 contains a token not in words")
            copied = val.copy()
            copied[:, 43:45] = pairs_u8[idx]
            out[key] = copied
        else:
            out[key] = val.copy()
    return out


def decode(x: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Invert two-word scheme pairs at columns 43..44 back to int64 [N] indices in 0..12."""
    _validate_pairs(pairs)
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != 45 or x.dtype != np.uint8:
        raise ValueError("x must be a non-empty uint8 ndarray of shape (N, 45)")
    if not np.all(x[:, 42] == 71):
        raise ValueError("x column 42 must be 71 everywhere")

    lut = np.full((256, 256), -1, dtype=np.int64)
    lut[pairs[:, 0], pairs[:, 1]] = np.arange(13, dtype=np.int64)
    ids = lut[x[:, 43], x[:, 44]]
    if (ids < 0).any():
        raise ValueError("x[:, 43:45] contains a pair not present in pairs")
    return ids
