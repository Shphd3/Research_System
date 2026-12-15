"""Development-only 2%/20% check using the accepted orthogonal checkpoint."""

import argparse
from pathlib import Path

from data import FeatureCache, Generator
from train import ROOT, Run, Spec, calibration_data, dump, evaluate, load_shared, sweep_loop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--train", type=Path, default=ROOT/"train")
    args = parser.parse_args()
    train = args.train
    cache = FeatureCache(args.data, representation="orthogonal", device="cuda")
    from train import compact_projection
    cache.compact_q = compact_projection(cache.queries)
    cache.compact_k = compact_projection(cache.records)
    shared = load_shared(train/"warmup"/"orthogonal"/"accepted.pt", cache.device)
    dev = calibration_data(Generator(cache, split="dev", seed=8191), 96)
    seed = 20261209
    for fraction in (.02,.2):
        out = train/"frequency"/f"tail{fraction:g}"
        out.mkdir(parents=True, exist_ok=True)
        fixed = [(c,.03,f"{c}_fixed") for c in ("S","M-G","M-L")]
        runs = [Run(shared, Spec("SGD", c, lr, seed, fraction, label))
                for c, lr, label in [*fixed, ("M-L",.24,"M-L_main_tuned")]]
        gen = Generator(cache, split="train", seed=seed)
        reference = Generator(cache, split="train", seed=105732).batch(
            256, tail_fraction=1., materialize=False)
        base = evaluate([shared], "S", cache, dev, fraction, 15631)
        metrics = sweep_loop(runs,cache,gen,dev,2048,64,out,base,reference)
        result = {"status": "development_only", "baseline": base,
                  "dev_resolution_updates":64, "budget":2048, "train_stream":gen.statistics(),
                  "runs":[r.record() | {"dev_final":metrics.get(r.spec.label)} for r in runs]}
        dump(out/"frequency_summary.json", result)


if __name__ == "__main__":
    main()
