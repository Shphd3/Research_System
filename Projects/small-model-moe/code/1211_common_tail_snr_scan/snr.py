"""Exact and empirical gradient moments for the E02 batch generator."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom

from scan import Attention, BatchStream, Condition, read_settings
from reference import zipf


COMPONENTS = {
    "Q": slice(0, 2), "K": slice(2, 4), "V": slice(4, 5),
    "QK": slice(0, 4), "QKV": slice(0, 5),
}


def one_sample_gradients(base, condition, state):
    model = Attention(base, [condition])
    b = torch.tensor(state[None], dtype=torch.float64, requires_grad=True)
    losses = model.sign_losses(model.scores(b), b)
    return np.stack([
        torch.autograd.grad(losses[..., s].sum(), b, retain_graph=(s != 3))[0].detach().numpy()[0]
        for s in range(4)
    ], axis=1)


def norm_rows(signal2, noise2, tags):
    signal2 = np.r_[signal2.sum(), signal2]
    noise2 = np.r_[noise2.sum(), noise2]
    names = ["all", *[f"E{i+1}" for i in range(len(tags))]]
    return [{
        "block": name, "signal": float(np.sqrt(s)), "noise": float(np.sqrt(n)),
        "snr": float(np.sqrt(s/n)) if n > 0 else None,
        "snr_status": "finite" if n > 0 else "no_noise" if s > 0 else "zero_gradient",
    } for name, s, n in zip(names, signal2, noise2)]


def moments(atom_grads, p, batch, local):
    result = []
    for component, coords in COMPONENTS.items():
        x = atom_grads[..., coords]
        p_blocks = p.reshape(-1, 10)
        p_e = p_blocks.sum(axis=1)
        cond_p = p_blocks / p_e[:, None]
        m = (x.mean(axis=1).reshape(len(p_e), 10, -1) * cond_p[..., None])
        mu2 = (m**2).sum(axis=(1,2))
        nu = ((x**2).sum(axis=2).mean(axis=1).reshape(-1,10) * cond_p).sum(axis=1)

        if local:
            if batch is None:
                s2, n2 = mu2, np.zeros_like(mu2)
            else:
                n = np.arange(1, batch+1)
                pmf = binom.pmf(n[:, None], batch, p_e[None])
                nonempty = -np.expm1(batch*np.log1p(-p_e))
                inv_count = (pmf/n[:, None]).sum(axis=0)
                s2 = nonempty**2 * mu2
                n2 = nonempty*(1-nonempty)*mu2 + (nu-mu2)*inv_count
        else:
            s2 = p_e**2 * mu2
            n2 = np.zeros_like(mu2) if batch is None else (p_e*nu - s2) / batch
        for row in norm_rows(s2, n2, p_e):
            result.append({"component": component, **row})
    return result


def empirical_gradients(atom_grads, counts, batch, local):
    grad = np.einsum("bis,isj->bij", counts, atom_grads)
    if local:
        n_e = counts.reshape(len(counts), 9, 10, 4).sum(axis=(2, 3))
        denom = np.repeat(np.maximum(n_e, 1), 10, axis=1)
        return grad/denom[...,None]
    return grad/batch


def empirical_moments(grad):
    result = []
    mu = grad.mean(axis=0)
    atoms_noise2 = grad.var(axis=0, ddof=1)
    for component, coords in COMPONENTS.items():
        signal2 = (mu[:, coords]**2).reshape(9,-1).sum(axis=1)
        noise2 = atoms_noise2[:, coords].reshape(9,-1).sum(axis=1)
        for row in norm_rows(signal2, noise2, np.arange(9)):
            result.append({"component": component, **row})
    return result


def relative_error(observed, expected):
    return observed/expected-1 if expected and observed is not None else None


def run(root):
    torch.set_num_threads(1)
    config, base, variants = read_settings()
    p = zipf(base)
    matched = Condition("m1_same_A", "M1", config["shared_A"], 0.0)
    state_path = root/"population"/"sgd"/"snr_states.npz"
    with np.load(state_path) as states:
        fixed_states = {k: states[k] for k in states.files}
    assert set(fixed_states) == {"init", *[f"risk_{v:g}" for v in config["snr_risk_levels"]]}

    exact_rows, empirical_rows = [], []
    for batch in config["batch_sizes"]:
        if batch is not None:
            size = config["snr_empirical_batches"]
            shots = BatchStream(base, [(batch, config["snr_empirical_seed"])], size)
            for begin in range(0, size, 512):
                shots.batch(begin)
            counts = shots.hist[:, 0]
        for name, b in fixed_states.items():
            for model in [*variants, matched]:
                # The optimizer receives the gradient in physical trainable
                # coordinates theta_R before rate multiplication and clipping.
                grads = one_sample_gradients(base, model, b) * np.sqrt(1-model.kappa)
                local = model.model == "M1"
                tags = {"state": name, "batch": batch, "model": model.name, "A": model.A,
                        "kappa": model.kappa, "coordinates": "theta_R"}
                exact = moments(grads, p, batch, local)
                exact_rows.extend({**tags, **r} for r in exact)
                if batch is not None:
                    g_batch = empirical_gradients(grads, counts, batch, local)
                    checks = empirical_moments(g_batch)
                    for expected, observed in zip(exact, checks):
                        assert (expected["block"], expected["component"]) == (
                            observed["block"], observed["component"]
                        )
                        empirical_rows.append({
                            **tags, **observed, "n_batches": len(counts),
                            "signal_rel_error": relative_error(observed["signal"], expected["signal"]),
                            "noise_rel_error": relative_error(observed["noise"], expected["noise"]),
                            "snr_rel_error": relative_error(observed["snr"], expected["snr"]),
                        })
    baselines = {(r["state"], r["batch"], r["component"], r["block"]): r
                 for r in exact_rows if r["model"] == "d10_k00"}
    scale = np.sqrt(1-variants[1].kappa)
    for row in exact_rows:
        baseline = baselines[row["state"],row["batch"],row["component"],row["block"]]
        if baseline["snr"] and row["snr"] is not None:
            row["snr_ratio_to_d10_k00"] = row["snr"]/baseline["snr"]
        else:
            row["snr_ratio_to_d10_k00"] = None
        if row["model"] == "d10_k65":
            assert np.isclose(row["signal"], scale*baseline["signal"], rtol=1e-12, atol=0)
            assert np.isclose(row["noise"], scale*baseline["noise"], rtol=1e-12, atol=0)
            if row["snr_ratio_to_d10_k00"] is not None:
                assert abs(row["snr_ratio_to_d10_k00"]-1) < 1e-12
    for filename, records in [("snr_exact.csv", exact_rows), ("snr_empirical_check.csv", empirical_rows)]:
        with (root/filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    empirical_error = np.abs([r["snr_rel_error"] for r in empirical_rows if r["snr_rel_error"] is not None])
    result = {"exact_rows": len(exact_rows), "empirical_rows": len(empirical_rows),
              "empirical_rows_with_defined_relative_error": len(empirical_error),
              "median_empirical_abs_snr_rel_error": float(np.median(empirical_error)),
              "max_empirical_abs_snr_rel_error": float(empirical_error.max()),
              "pure_overlap_snr_check": "PASS"}
    (root/"snr_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
