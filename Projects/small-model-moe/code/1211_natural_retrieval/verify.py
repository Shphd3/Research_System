"""Independent Monte Carlo check of the conditional retrieval risk."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import FeatureCache, Generator
from train import Retrieval, calibration_data, conditional_risk, evaluate, load_shared


def check_risk(cache_path, path, representation, checkpoint=None):
    torch.set_num_threads(2)
    cache = FeatureCache(cache_path, representation=representation, device="cpu")
    gen = Generator(cache, split="dev", seed=801583)
    torch.manual_seed(842)
    model = Retrieval(cache.width) if checkpoint is None else load_shared(checkpoint, "cpu")
    model = model.double()
    if checkpoint is None:
        # A nonscalar V exercises both coordinate-mixing and trace terms.
        with torch.no_grad():
            model.v.weight.add_(0.06*torch.randn_like(model.v.weight))
    rng = np.random.default_rng(801584)
    findings = {}
    for kind in (0, 1, 2):
        batch = gen.group_batch(100, kind, materialize=True)
        with torch.no_grad():
            q, k = model.project(batch["q"].double(), batch["x"].double())
            first = batch["y"]
            scores = (q[:, None, :] * k).sum(dim=-1) / np.sqrt(model.dk)
            WV = model.v.weight.detach()
            for count in (32, 2):
                if count == 32:
                    attention, y = scores.softmax(-1), first
                else:
                    rival = torch.where(first == 0, 1, 0)
                    positions = torch.stack((first, rival), dim=1)
                    attention = scores.gather(1, positions).softmax(-1)
                    y = torch.zeros_like(first)
                analytic = conditional_risk(attention, WV, y)
                p = attention.gather(1, y[:, None]).squeeze(1)
                norm2 = WV.square().sum()
                check = (attention.square().sum(dim=1)*norm2 + model.dv - 2*p*WV.trace()) / (2*model.dv)
                torch.testing.assert_close(analytic, check, atol=1e-12, rtol=0)
                draws = []
                for _ in range(16):
                    z = torch.from_numpy(2*rng.integers(0, 2, size=(16, 100, count, model.dv), dtype=np.int8)-1).double()
                    desired = z[:, torch.arange(100), y]
                    predicted = torch.einsum("bj,nbjd->nbd", attention, z) @ WV.T
                    draws.append((predicted-desired).square().mean(dim=(1, 2)).numpy()/2)
                risk_values = np.concatenate(draws)
                measured = float(risk_values.mean())
                se = float(risk_values.std(ddof=1) / np.sqrt(len(risk_values)))
                expected = float(analytic.mean())
                assert abs(expected-measured) <= 5*max(se, 1e-14)
                findings[f"{kind}_{count}"] = {
                    "queries": 100, "independent_code_repeats": len(risk_values), "mean_exact_risk": expected,
                    "monte_carlo_risk": measured, "monte_carlo_standard_error": se,
                    "risk_identity_max_error": float((analytic-check).abs().max()),
                }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"representation":representation, "checkpoint":str(checkpoint) if checkpoint else None,
                                "risk_checks":findings}, indent=2)+"\n")
    print(str(path), flush=True)


def check_public_templates(cache_path, path, checkpoint, representation):
    """Pair queries and records across template sets at fixed labels and codes."""
    torch.set_num_threads(2)
    cache = FeatureCache(cache_path, representation=representation, device="cpu")
    model = load_shared(checkpoint, "cpu")
    gen = Generator(cache, split="dev", seed=801585)
    dev = calibration_data(gen, 1024, include_tail=False)
    maps = {}
    for field, inventory in (("qid", cache.query_ids), ("rid", cache.record_ids)):
        original = inventory["dev"].ravel()
        alternate = inventory["train"].ravel()
        replacement = np.arange(int(original.max())+1)
        replacement[original] = alternate
        maps[field] = torch.from_numpy(replacement)
    results = []
    for query in ("train", "dev"):
        for records in ("train", "dev"):
            batch = {**dev}
            if query == "train":
                batch["qid"] = maps["qid"][batch["qid"]]
            if records == "train":
                batch["rid"] = maps["rid"][batch["rid"]]
            stats = evaluate([model], "S", cache, batch, 0.0, 0)
            results.append({"query_templates":query, "record_templates":records, **stats})
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = "unqualified_development" if representation == "natural" else "qualified_control"
    path.write_text(json.dumps({"checkpoint":str(checkpoint), "stage":stage,
                                "paired_examples":4096,"results":results}, indent=2)+"\n")
    for row in results:
        print(row["query_templates"], row["record_templates"], row["public"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--representation", choices=("natural","orthogonal"), default="natural")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--crossed", action="store_true")
    args = parser.parse_args()
    if args.crossed:
        if args.checkpoint is None:
            parser.error("--crossed needs --checkpoint")
        check_public_templates(args.data, args.out, args.checkpoint, args.representation)
    else:
        check_risk(args.data, args.out, args.representation, args.checkpoint)
