"""Statistics for frozen, sequence-paired diagnostics."""

import csv
import json
from pathlib import Path

import numpy as np
import torch


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w") as output:
        if fields:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def paired_ci(differences, seed=1211, draws=1000):
    """Resample independent sequences or paired-context instances."""
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("Expected one finite difference per independent sequence")
    if len(values) == 1:
        return float(values.mean()), None, None
    indices = np.random.default_rng(seed).integers(len(values), size=(draws, len(values)))
    lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return float(values.mean()), float(lo), float(hi)


def effective_rank(matrix):
    centered = matrix.astype(np.float64) - matrix.mean(axis=0, dtype=np.float64)
    eig = np.linalg.eigvalsh(centered.T @ centered).clip(0)[::-1]
    total = float(eig.sum())
    keep = eig > total * 1e-14
    if total == 0:
        return 0.0, 0.0, eig
    p = eig[keep] / total
    return float(np.exp(-(p * np.log(p)).sum())), float(p.max()), eig


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def geometry(x, paired_neighbor, doc_pair=None):
    """x and paired_neighbor use identical sampled query positions at fixed lag."""
    x, neighbor = np.asarray(x), np.asarray(paired_neighbor)
    samples = x.reshape(-1, x.shape[-1])
    erank, pc1, spectrum = effective_rank(samples)
    flat = unit_rows(x)
    flat_neighbors = unit_rows(neighbor)
    within = (flat * flat_neighbors).sum(-1)
    across = (flat * np.roll(flat_neighbors, 1, axis=0)).sum(-1)
    wmask = np.ones_like(within, dtype=bool)
    amask = np.ones_like(across, dtype=bool)
    if doc_pair is not None:
        source, after = doc_pair
        wmask = source == after
        amask = source != np.roll(after, 1, axis=0)
    return dict(
        observations=int(samples.shape[0]),
        feature_size=int(samples.shape[1]),
        effective_rank=erank,
        pc1_variance_fraction=pc1,
        within_cosine=float(within[wmask].mean()) if wmask.any() else None,
        across_cosine=float(across[amask].mean()) if amask.any() else None,
        within_count=int(wmask.sum()),
        across_count=int(amask.sum()),
        document_ids_checked=doc_pair is not None,
    ), spectrum


def macro_accuracy(labels, guesses, categories):
    hit = [float(np.mean(guesses[labels == c] == c)) for c in categories if np.any(labels == c)]
    return float(np.mean(hit))


def linear_probe(x_fit, y_fit, x_holdout, y_holdout, seed=1211, max_labels=8):
    """Same-capacity ridge readout and a fit-label shuffle for a fixed held-out panel."""
    labels, counts = np.unique(y_fit, return_counts=True)
    selected = labels[np.argsort(-counts, kind="stable")[:max_labels]]
    categories = np.array([a for a in selected if np.sum(y_fit == a) >= 4 and np.sum(y_holdout == a) >= 2])
    a = np.isin(y_fit, categories)
    b = np.isin(y_holdout, categories)
    base = dict(fit_count=int(a.sum()), holdout_count=int(b.sum()), categories=int(len(categories)),
                fit_by_label={str(int(c)):int((y_fit == c).sum()) for c in categories},
                holdout_by_label={str(int(c)):int((y_holdout == c).sum()) for c in categories})
    if len(categories) < 2:
        return {**base, "status": "insufficient_labels"}
    train = unit_rows(np.asarray(x_fit[a], dtype=np.float64))
    holdout = unit_rows(np.asarray(x_holdout[b], dtype=np.float64))
    mu = train.mean(axis=0)
    train -= mu
    holdout -= mu
    onehot = (y_fit[a, None] == categories).astype(np.float64)
    shuffled = onehot[np.random.default_rng(seed).permutation(len(onehot))]
    target = np.concatenate((onehot, shuffled), axis=1)
    gram = train.T @ train
    # Fixed across loops, expressed relative to the mean feature energy.
    penalty = max(1e-8, .1 * gram.trace() / len(gram))
    gram.flat[::len(gram) + 1] += penalty
    coef = np.linalg.solve(gram, train.T @ (target - target.mean(0)))
    score = holdout @ coef + target.mean(0)
    trained, shuffled = np.split(score, 2, axis=1)
    return {
        **base, "status": "measured", "chance_macro": 1 / len(categories),
        "balanced_accuracy": macro_accuracy(y_holdout[b], categories[trained.argmax(-1)], categories),
        "shuffled_label_accuracy": macro_accuracy(y_holdout[b], categories[shuffled.argmax(-1)], categories),
    }


def sampled_joint_attention(q, keys, bias, positions, mask=None, softcap=None):
    """Return [B,H,Q,S] slot probability and [B,H,Q,S] conditional distance."""
    q = q.index_select(2, positions).float()
    length = keys[0].shape[2]
    key_positions = torch.arange(length, device=q.device)
    distance = positions[:, None] - key_positions[None, :]
    if mask is None:
        valid = distance >= 0
    else:
        valid = mask.index_select(-2, positions).bool()
    normalizers = []
    distances = []
    for s, key in enumerate(keys):
        scores = q @ key.float().transpose(-2, -1) / (q.shape[-1] ** .5)
        if softcap is not None:
            scores = softcap * (scores / softcap).tanh()
        if bias is not None:
            scores = scores + bias[..., s].index_select(-1, positions).float().unsqueeze(-1)
        scores = scores.masked_fill(~valid, -torch.inf)
        normalizers.append(scores.logsumexp(-1))
        local = scores.softmax(-1)
        distances.append((local * distance).sum(-1))
    return torch.stack(normalizers, -1).softmax(-1), torch.stack(distances, -1)


def js_divergence(a, b):
    a = np.clip(a, 1e-30, 1)
    b = np.clip(b, 1e-30, 1)
    mean = .5 * (a + b)
    return .5 * (np.sum(a * (np.log(a) - np.log(mean)), axis=-1)
                 + np.sum(b * (np.log(b) - np.log(mean)), axis=-1))
