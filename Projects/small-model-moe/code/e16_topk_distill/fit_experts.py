"""Fit two loss variants per configuration and refit on independent DEV documents."""
import argparse
from pathlib import Path

import numpy as np
import torch

from replay import PREVIOUS
from composition import CONFIGS, fit_once, gpu
from function import scopes


def run(out):
    with np.load(PREVIOUS / "DEV_layout.npz") as layout, np.load(out / "DEV_panel.npz") as panel:
        positions = panel["positions"]
        folds, _ = scopes(positions, layout["docs"])
        x, y = gpu(panel["hidden"]), gpu(panel["teacher"])
    a, b = folds == 0, folds == 1
    for k, rank in CONFIGS:
        for mode in ("raw", "relative"):
            name = f"k{k}_r{rank}_{mode}"
            result = out / f"{name}.pt"
            print(f"{name}: combined + independent document refits", flush=True)
            main, fit_a, fit_b = (fit_once(x[mask], y[mask], k, rank, mode) for mask in (a | b, a, b))
            torch.save(dict(main=main, fit_a=fit_a, fit_b=fit_b), result)
            print(name, main["trace"][-1], flush=True)
    fit = fit_once(x[a | b], y[a | b], 1, 64, "raw", balanced=False)
    torch.save(fit, out / "unbalanced_k1_r64.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
