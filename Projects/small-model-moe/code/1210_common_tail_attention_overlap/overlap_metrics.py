"""Paired estimators for the frozen v1 attention measurements."""

from collections import defaultdict

import numpy as np
import torch


def grouped_means(rows, values):
    groups = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        groups[row["group"]].append(value)
    return np.asarray([np.mean(items, axis=0) for items in groups.values()])


def paired_interval(rows, values, rng, replicates):
    group_values = grouped_means(rows, values)
    size = len(group_values)
    samples = rng.integers(0, size, size=(replicates, size))
    draws = group_values[samples].mean(axis=1)
    return {
        "mean": float(group_values.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "pairs": size,
    }


def describe(values):
    values = np.asarray(values)
    return {
        "mean": float(values.mean()),
        "quantile_10_25_50_75_90": np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
        "fraction_positive": float((values > 0).mean()),
        "queried_values": values.size,
    }


def gaussian_bases(shape, rank, generator):
    matrix = torch.randn(shape[0], shape[1], rank, generator=generator)
    return torch.linalg.qr(matrix).Q


def svd_bases(rows):
    return torch.linalg.svd(rows.transpose(1, 0), full_matrices=False).Vh.transpose(1, 2)


def paired_logits_a(q, k_pos, k_neg, q_basis, k_basis, scale):
    repeats = q.shape[1] // k_pos.shape[1]
    q_rem = q - (torch.einsum("bhd,hdr->bhr", q, q_basis)[..., None, :] * q_basis).sum(-1)
    diff = k_neg - k_pos
    k_rem = diff - (torch.einsum("bhd,hdr->bhr", diff, k_basis)[..., None, :] * k_basis).sum(-1)
    return scale * (
        (q * diff.repeat_interleave(repeats, dim=1)).sum(-1)
        - (q_rem * k_rem.repeat_interleave(repeats, dim=1)).sum(-1)
    )


def gram_matrix(rows, chunk):
    gram = torch.zeros((len(rows), len(rows)), device="cuda", dtype=torch.float64)
    for start in range(0, rows.shape[1], chunk):
        part = rows[:, start:start + chunk].contiguous().cuda()
        gram += (part @ part.T).double()
    return gram.cpu().numpy()


def common_eigen(gram, n_common):
    eigenvalue, vectors = np.linalg.eigh(gram[:n_common, :n_common])
    order = np.argsort(eigenvalue)[::-1]
    eigenvalue, vectors = eigenvalue[order], vectors[:, order]
    active = eigenvalue > eigenvalue[0] * 1e-8
    return eigenvalue[active], vectors[:, active]


def means_operator(rows, strata):
    ids = np.asarray([row["stratum"] for row in rows])
    counts = np.asarray([(ids == name).sum() for name in strata])
    if not (counts > 0).all():
        raise ValueError(f"Missing long-tail strata {dict(zip(strata, counts))}")
    return (ids[None, :] == np.asarray(strata)[:, None]) / counts[:, None]


def kappa_stats(tail, cross, means, eigenvalue, vectors, weights, ranks):
    mean_gram = means @ tail @ means.T
    norms = np.diag(mean_gram)
    denom = weights @ norms
    if not denom > 0:
        raise ValueError("All long-tail mean gradients have zero energy")
    coordinates = (vectors.T @ cross @ means.T) / np.sqrt(eigenvalue[:, None])
    records = {}
    for rank in ranks:
        energies = (coordinates[:rank] ** 2).sum(axis=0)
        value = float(weights @ energies / denom)
        if not -1e-6 <= value <= 1 + 1e-6:
            raise ArithmeticError(f"Projection energy outside [0, 1]: {value}")
        records[str(rank)] = {
            "kappa": value,
            "per_stratum": (energies / np.maximum(norms, np.finfo(float).tiny)).tolist(),
            "weighted_projected_norm_sq": float(weights @ energies),
        }
    return records, mean_gram, float(denom)


def random_kappa(mean_gram, weights, dimension, ranks, rng, replicates):
    # A random Gaussian frame splits into the observed gradient span and its
    # orthogonal complement. The latter contributes a small Wishart Gram.
    eigenvalue, basis = np.linalg.eigh(mean_gram)
    active = eigenvalue > eigenvalue[-1] * 1e-12
    coordinates = basis[:, active] * np.sqrt(eigenvalue[active])
    span = coordinates.shape[1]
    denominator = weights @ np.diag(mean_gram)
    result = {}
    for rank in ranks:
        sample = []
        for _ in range(replicates):
            gaussian = rng.standard_normal((span, rank))
            complement = np.tril(rng.standard_normal((rank, rank)), k=-1)
            diag = np.sqrt(rng.chisquare(dimension - span - np.arange(rank)))
            complement += np.diag(diag)
            frame_gram = gaussian.T @ gaussian + complement @ complement.T
            product = gaussian.T @ coordinates.T
            energy = (product * np.linalg.solve(frame_gram, product)).sum(axis=0)
            sample.append(float(weights @ energy / denominator))
        result[str(rank)] = {
            "expected": rank / dimension,
            "random_95_range": np.quantile(sample, [0.025, 0.975]).tolist(),
        }
    return result


def exact_update_directions(rows, n_common, n_fit, means, cross, eigenvalue, vectors, rank, chunk):
    dimension = rows.shape[1]
    direction = torch.empty((len(means), dimension), dtype=torch.float32)
    projected = torch.empty_like(direction)
    coeff = vectors[:, :rank] @ ((vectors[:, :rank].T @ cross @ means.T) / eigenvalue[:rank, None])
    coeff = torch.tensor(coeff.T, dtype=torch.float32, device="cuda")
    means = torch.tensor(means, dtype=torch.float32, device="cuda")
    for start in range(0, dimension, chunk):
        end = min(start + chunk, dimension)
        common = rows[:n_common, start:end].contiguous().cuda()
        tail = rows[n_common:n_common + n_fit, start:end].contiguous().cuda()
        direction[:, start:end] = (means @ tail).cpu()
        projected[:, start:end] = (coeff @ common).cpu()
    return direction, projected
