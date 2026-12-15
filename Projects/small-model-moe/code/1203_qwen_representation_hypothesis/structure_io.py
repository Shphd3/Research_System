"""Load paired native SAE events and preserve original document identities."""
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path("/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis")
MODELS = ("qwen3", "qwen35")


def round_directory(name):
    return ROOT if name == "pilot" else ROOT / name


def load_events(directory, model, split, width):
    with np.load(directory / f"{model}_{split}.npz") as data:
        docs, features, values = (data[key] for key in ("docs", "j", "v"))
    if (features.shape != values.shape or features.ndim != 3
            or len(docs) != len(features) or np.unique(docs).size != len(docs)):
        raise ValueError(f"Invalid native activation shape or duplicate documents in {model}/{split}")
    if features.max() >= width or features.min() < 0 or not np.isfinite(values).all():
        raise ValueError(f"Out-of-range or nonfinite native activation in {model}/{split}")
    _, sequence_length, topk = features.shape
    flat_values = values.reshape(-1).astype(np.float32, copy=False)
    flat_features = features.reshape(-1)
    x = csr_matrix((flat_values, flat_features, np.arange(0, len(flat_values) + 1, topk)),
                   shape=(len(values) * sequence_length, width))
    x.data[x.data <= 0] = 0
    x.eliminate_zeros()
    x.sum_duplicates()
    if x.nnz != int((values > 0).sum()):
        raise AssertionError("Duplicate dictionary coordinates at a token")
    return x, docs, sequence_length


def binary(x):
    active = x.copy()
    active.data.fill(1)
    return active


def as_batch(x, docs, seq, requested):
    index = {doc: i for i, doc in enumerate(docs.tolist())}
    positions = np.array([index[i] for i in requested.tolist()])
    return x[(positions[:, None] * seq + np.arange(seq)).reshape(-1)]


def save_csv(path, items):
    if not items:
        raise ValueError(f"No rows for {path}")
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    temp.replace(path)
