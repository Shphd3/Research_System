"""Read-only paired next-token and SAE-frequency comparison on frozen EVAL."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from a0_formal import import_native, sha
from detail_model import RankOneDetailA0
from train import prepare_rank_shapes

CONTEXT = 2048
SEQUENCES = 1024


@torch.inference_mode()
def score(model, array, sparse, bins, device, start_sequence=0, stop_sequence=SEQUENCES):
    if model.training:
        raise ValueError("Scoring requires evaluation mode.")
    result = np.zeros((stop_sequence - start_sequence, 11, 2), dtype=np.float64)
    offsets = np.arange(CONTEXT)
    for start in range(start_sequence, stop_sequence, 2):
        indices = np.arange(start, start+2)[:, None] * CONTEXT + offsets
        x = torch.as_tensor(array[indices], device=device, dtype=torch.long)
        y = torch.as_tensor(array[indices+1], device=device, dtype=torch.long)
        with torch.autocast("cuda", torch.bfloat16):
            _, hidden = model.forward_features(x)
            ce = torch.cat([F.cross_entropy(F.linear(h, model.output_weight).float(), t, reduction="none")
                            for h, t in zip(hidden.flatten(0, 1).split(128), y.flatten().split(128))])
        losses = ce.reshape(2, CONTEXT).cpu().numpy().astype(np.float64)
        offset = start - start_sequence
        result[offset:offset+2, 0, 0] = losses.sum(axis=1)
        result[offset:offset+2, 0, 1] = CONTEXT
        feature = sparse["indices"][start*CONTEXT:(start+2)*CONTEXT].long().numpy().reshape(2, CONTEXT, -1)
        present = sparse["values"][start*CONTEXT:(start+2)*CONTEXT].float().numpy().reshape(feature.shape) > 0
        groups = bins[feature]
        for i in range(2):
            selected = present[i] & (groups[i] >= 0)
            g = groups[i][selected]
            result[offset+i, 1:, 0] = np.bincount(g, weights=np.broadcast_to(losses[i, :, None], selected.shape)[selected], minlength=10)
            result[offset+i, 1:, 1] = np.bincount(g, minlength=10)
        if (start + 2) % 128 == 0:
            print(f"EVAL sequences {start_sequence}–{start+2}/{stop_sequence}", flush=True)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite evaluation outputs.")
    return result


def compare(a, b):
    np.testing.assert_array_equal(a[:, :, 1], b[:, :, 1])
    selected = np.random.default_rng(17).multinomial(SEQUENCES, np.full(SEQUENCES, 1 / SEQUENCES), size=1000)
    delta = a[:, :, 0] - b[:, :, 0]
    with np.errstate(divide="raise", invalid="raise"):
        bounds = np.quantile((selected @ delta) / (selected @ a[:, :, 1]), [.025, .975], axis=0).T
    return [dict(metric="overall" if i == 0 else f"SAE_D{i:02d}",
                 targets=int(a[:, i, 1].sum()), candidate_nll=a[:, i, 0].sum()/a[:, i, 1].sum(),
                 a0_nll=b[:, i, 0].sum()/b[:, i, 1].sum(),
                 delta_nll=delta[:, i].sum()/a[:, i, 1].sum(), ci95=band.tolist())
            for i, band in enumerate(bounds)]


def load_eval(cfg):
    frozen = Path(cfg["evaluation"]["frozen_code_root"])
    raw = np.load(frozen / "EVAL_tokens.npy", mmap_mode="r")
    sparse = torch.load(frozen / "EVAL_codes.pt", map_location="cpu", weights_only=False)
    p = torch.load(frozen / "frozen.pt", map_location="cpu", weights_only=False)["p"].double()
    edges = torch.quantile(p[p>0].log(), torch.linspace(0, 1, 11, dtype=torch.float64))
    bins = torch.bucketize(p.clamp_min(1e-30).log(), edges[1:-1], right=True)
    bins[p==0] = -1
    return raw, sparse, bins.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--native-a0", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    native, *_ = import_native(cfg)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    model = native(cfg["a0_reference"]["native_contract"]["model"])
    if args.native_a0:
        manifest = json.loads((args.checkpoint.parent / "manifest.json").read_text())
        expected = next(item["sha256"] for item in manifest["files"] if item["path"] == "state.pt")
        if not manifest["complete"] or sha(args.checkpoint) != expected:
            raise ValueError("A0 checkpoint hash disagrees with its manifest.")
    else:
        if ck["config_digest"] != sha(args.config):
            raise ValueError("Candidate configuration digest mismatch.")
        model = RankOneDetailA0(model, cfg)
        prepare_rank_shapes(model, ck["ranks"])
    model.load_state_dict(ck["model"], strict=True)
    if args.native_a0:
        step = int(manifest["optimizer_step"])
        tokens = int(manifest["tokens_seen"])
    else:
        step = int(ck["step"])
        tokens = int(ck["tokens"])
    del ck
    model = model.to(device).eval()
    raw, sparse, bins = load_eval(cfg)
    print(f"Frozen EVAL replay for optimizer step {step} | {tokens} training tokens", flush=True)
    result = score(model, raw, sparse, bins, device)
    np.savez_compressed(args.output, results=result, step=step, tokens=tokens)
    if args.reference:
        ref = np.load(args.reference)
        assert ref["tokens"] == tokens
        rows = compare(result, ref["results"])
        summary = dict(step=step, tokens=tokens, eval_sequences=SEQUENCES, bootstrap_samples=1000,
                       comparisons=rows)
        args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
