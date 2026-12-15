"""Sequence-clustered paired intervals for fixed offline estimators."""
import csv
from pathlib import Path

import numpy as np
from scipy import sparse, special

from inputs import SEED

BOOTSTRAPS = 1000


def bootstrap(units, strata=None):
    unique, inverse = np.unique(units, return_inverse=True)
    rng = np.random.default_rng(SEED)
    weights = np.zeros((BOOTSTRAPS + 1, len(unique)), dtype=np.int32)
    weights[0] = 1
    groups = [np.arange(len(unique))]
    if strata is not None:
        _, first = np.unique(inverse, return_index=True)
        levels = np.asarray(strata)[first]
        if not np.array_equal(levels[inverse], strata):
            raise ValueError("Bootstrap strata must be constant within a unit")
        groups = [np.flatnonzero(levels == level) for level in np.unique(levels)]
    for group in groups:
        weights[1:, group] = rng.multinomial(len(group), np.full(len(group), 1 / len(group)), BOOTSTRAPS)
    return inverse, weights


def aggregate(values, inverse, weights):
    sums = np.bincount(inverse, weights=values, minlength=weights.shape[1])
    return weights @ sums


def contingency(a, b, inverse, weights, na, nb):
    grouped = sparse.coo_matrix(
        (np.ones(len(a), dtype=np.float32), (inverse, a * nb + b)),
        shape=(weights.shape[1], na * nb),
    ).tocsr()
    return (grouped.T @ weights.T.astype(np.float32)).T.reshape(len(weights), na, nb)


def macro_f1(confusion):
    diagonal = np.diagonal(confusion, axis1=1, axis2=2)
    denom = confusion.sum(axis=1) + confusion.sum(axis=2)
    return np.divide(2 * diagonal, denom, out=np.zeros_like(diagonal), where=denom > 0).mean(axis=1)


def nmi_purity(counts):
    mass = counts.sum(axis=(1, 2))
    p = counts / mass[:, None, None]
    rows, cols = p.sum(axis=2), p.sum(axis=1)
    ha, hb = -special.xlogy(rows, rows).sum(axis=1), -special.xlogy(cols, cols).sum(axis=1)
    joint_entropy = -special.xlogy(p, p).sum(axis=(1, 2))
    nmi = (ha + hb - joint_entropy) / np.maximum((ha + hb) / 2, 1e-12)
    return nmi, counts.max(axis=2).sum(axis=1) / mass


def adjusted_rand(counts):
    counts = counts.astype(np.float64)
    def pair(n):
        return n * (n - 1) / 2

    row = pair(counts.sum(axis=2)).sum(axis=1)
    col = pair(counts.sum(axis=1)).sum(axis=1)
    null = row * col / pair(counts.sum(axis=(1, 2)))
    return (pair(counts).sum(axis=(1, 2)) - null) / np.maximum((row + col) / 2 - null, 1e-12)


def record(rows, samples, *, panel, cohort, model, metric, n, units, reference=""):
    values = np.asarray(samples)
    good = values[1:][np.isfinite(values[1:])]
    lo, hi = np.quantile(good, [.025, .975]) if len(good) else (np.nan, np.nan)
    rows.append(dict(panel=panel, cohort=cohort, model=model, metric=metric, reference=reference,
                     value=values[0], ci_low=lo, ci_high=hi, n=n, units=units,
                     bootstrap_replicates=len(good)))


def write_rows(path: Path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
