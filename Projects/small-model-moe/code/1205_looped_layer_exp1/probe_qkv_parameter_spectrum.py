"""Perturb one Q/K/V weight spectrum band in one pass of each frozen Loop endpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from experiment1 import (Config, LoopedTransformer, TokenSequences, build_attention_mask,
                         document_ids_and_positions)
from migrate_checkpoint import sha
from replay_pairwise_checkpoints import CONTEXT, FORKS
from teacher_sae_loop_eval import write_arrays

MATRICES = ("Q", "K", "V")
SPECTRAL_BANDS = ("strong", "middle", "weak")
EDGES = (0, 342, 683, 1024)
DOSE = 0.25
SEED = 20261207
SAMPLE_POSITIONS = 2048


@triton.jit
def _nll_kernel(logits, targets, result, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, TILE)
    values = tl.load(logits + row * WIDTH + columns, columns < WIDTH,
                     other=-float("inf")).to(tl.float32)
    largest = tl.max(values, 0)
    normalizer = tl.log(tl.sum(tl.exp(values - largest), 0)) + largest
    target = tl.load(targets + row)
    true_logit = tl.load(logits + row * WIDTH + target).to(tl.float32)
    tl.store(result + row, normalizer - true_logit)


def token_nll(logits, targets):
    logits = logits.contiguous()
    targets = targets.contiguous()
    result = torch.empty_like(targets, dtype=torch.float32)
    _nll_kernel[(targets.numel(),)](logits, targets, result, logits.size(-1),
                                    triton.next_power_of_2(logits.size(-1)), num_warps=16)
    return result


def make_panel(aligned):
    rng = np.random.default_rng(SEED)
    indices = np.arange(0, len(aligned), 16) + rng.integers(0, 16, size=len(aligned) // 16)
    positions = [np.sort(rng.choice(np.flatnonzero(aligned[i]), SAMPLE_POSITIONS, replace=False)) for i in indices]
    return indices, np.stack(positions)


def variants_for_depth(depth):
    return [(r, name, band, mode)
            for r in range(1, depth + 1) for name in MATRICES for band in SPECTRAL_BANDS
            for mode in ("spectral", "random")]


def native_state(layer, h, projected, mask):
    q, k, v = (x.unsqueeze(1) for x in projected)
    readout = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).squeeze(1)
    m = h + layer.w_o(readout)
    return m + layer.w_2(F.gelu(layer.w_1(layer.ln_m(m))))


def spectral_weights(model):
    bases, spectra = {}, {}
    for letter in MATRICES:
        weight = getattr(model.layer, f"w_{letter.lower()}").weight.data.double()
        u, s, vh = torch.linalg.svd(weight, full_matrices=False, driver="gesvd")
        components = []
        for name, first, last in zip(SPECTRAL_BANDS, EDGES, EDGES[1:]):
            band = (u[:, first:last] * s[first:last]) @ vh[first:last]
            bases[letter, name] = band.float()
            components.append(band)
        torch.testing.assert_close(sum(components), weight, atol=2e-6, rtol=2e-5)
        spectra[letter] = s.cpu().numpy()
    return bases, spectra


def random_orientation(device, width):
    rng = np.random.default_rng(SEED + 1)
    permutation = torch.tensor(rng.permutation(width), device=device)
    signs = torch.tensor(rng.choice([-1, 1], size=width), dtype=torch.bfloat16, device=device)
    return permutation, signs


def score_states(model, hidden, positions, targets, check=False):
    rows = torch.arange(len(hidden), device=hidden.device)[:, None]
    head = model.head(model.ln_o(hidden[rows, positions]))
    loss = token_nll(head, targets)
    if check:
        ref = F.cross_entropy(head[:, :16].flatten(0, 1).float(),
                              targets[:, :16].reshape(-1), reduction="none")
        torch.testing.assert_close(loss[:, :16].reshape(-1), ref, atol=4e-6, rtol=1e-6)
    return loss


def measure(model, contents, positions, depth, bases, permutation, signs, batch_size):
    layer = model.layer
    options = variants_for_depth(depth)
    outputs = np.empty((1 + len(options), *positions.shape), dtype=np.float32)
    sums = np.zeros(len(options) // 2, dtype=np.float64)
    t0 = perf_counter()
    for lo in range(0, len(contents), batch_size):
        hi = min(lo + batch_size, len(contents))
        size = hi - lo
        tokens = contents[lo:hi].cuda().repeat(2, 1)
        columns = torch.as_tensor(positions[lo:hi], device="cuda").repeat(2, 1)
        rows = torch.arange(len(tokens), device="cuda")[:, None]
        targets = tokens[rows, columns + 1]
        idx = tokens[:, :-1]
        doc, pos = document_ids_and_positions(idx, model.cfg.eot_token)
        mask = build_attention_mask(doc, model.cfg.document_mask)
        h = model.tok_emb(idx) + model.pos_emb(pos)
        cache = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(depth):
                norm = layer.ln_a(h)
                projs = tuple(fn(norm) for fn in (layer.w_q, layer.w_k, layer.w_v))
                cache.append((h, norm, projs))
                h = native_state(layer, h, projs, mask)
            baseline = score_states(model, h, columns, targets, check=lo == 0)
            outputs[0, lo:hi] = baseline[:size].cpu().numpy()
            if lo == 0:
                native_h = model.states(idx, depth)
                torch.testing.assert_close(native_h, h, atol=0, rtol=0)
                torch.testing.assert_close(baseline[:size], baseline[size:], atol=0, rtol=0)
            for index, (r, letter, band, _) in enumerate(options[::2]):
                base, norm, projs = cache[r - 1]
                delta = DOSE * F.linear(norm[:size], bases[letter, band])
                sums[index] += float(delta.float().square().sum())
                random_delta = delta[..., permutation] * signs
                selected = MATRICES.index(letter)
                modified = list(projs)
                modified[selected] = projs[selected] - torch.cat((delta, random_delta))
                state = native_state(layer, base, modified, mask)
                for _ in range(r, depth):
                    state = layer(state, mask)
                nll = score_states(model, state, columns, targets)
                outputs[1 + index * 2:3 + index * 2, lo:hi] = nll.reshape(2, hi - lo, -1).cpu().numpy()
        if hi <= batch_size or hi % 16 == 0 or hi == len(contents):
            print(f"R{depth}: {hi}/{len(contents)} sequences in {perf_counter() - t0:.2f}s", flush=True)
    assert np.isfinite(outputs).all()
    return outputs, np.sqrt(sums / (len(contents) * CONTEXT)), options


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    replay = args.run / "artifacts/pairwise_review_20261207"
    with np.load(replay / "teacher_frequency_annotations.npz", allow_pickle=False) as labels:
        indices, positions = make_panel(labels["aligned"])
    if args.smoke:
        indices, positions = indices[:4], positions[:4]
    data = args.run / "input/bins"
    contents = TokenSequences(str(data), "heldout", CONTEXT).get(indices.tolist())
    permutation, signs = random_orientation("cuda", 1024)
    for r, start, end, fixed, added in FORKS:
        if args.phase and args.phase != r:
            continue
        for arm, depth, path in (("fixed", r, f"{fixed}/final.pt"), ("added", r + 1, added)):
            if args.smoke and (r != 1 or arm != "added"):
                continue
            tag = f"{end}_r{depth}_{arm}"
            result = args.output / f"{tag}.npz"
            receipt_path = args.output / f"{tag}.json"
            if receipt_path.is_file() and result.is_file() and not args.smoke:
                print(f"{tag} already complete", flush=True)
                continue
            checkpoint_path = args.run / path
            reference_root = replay / "replay" / f"{end}_r{depth}_eval{depth}"
            receipt = json.loads((reference_root / "receipt.json").read_text())
            assert sha(checkpoint_path) == receipt["checkpoint_sha256"]
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
            assert int(ckpt["state"]["step"]) == end and int(ckpt["state"]["loops"]) == depth, (end, depth)
            model = LoopedTransformer(Config(**ckpt["config"]))
            model.load_state_dict(ckpt["model"], strict=True)
            model.cuda().eval()
            del ckpt
            print(f"{tag} on {torch.cuda.get_device_name()} starting", flush=True)
            bases, sv = spectral_weights(model)
            tic = perf_counter()
            losses, rms, options = measure(model, contents, positions, depth, bases, permutation, signs, args.batch)
            reference = np.load(reference_root / "nll.npy", mmap_mode="r")[indices[:, None], positions]
            error = np.abs(reference - losses[0])
            baseline_gap = float((losses[0] - reference).mean(dtype=np.float64))
            assert error.mean() < .03 and abs(baseline_gap) < .003, (error.mean(), baseline_gap, float(error.max()))
            print(f"{tag}: reference mean difference {baseline_gap:.6g}, absolute mean {error.mean():.6g}", flush=True)
            if not args.smoke:
                write_arrays(result, loss=losses, sequence_indices=indices, sequence_positions=positions,
                             perturbation_rms=rms, **{f"s_{k}": v for k, v in sv.items()})
                meta = dict(stage=r, fork_step=start, step=end, loops=depth, arm=arm, conditions=options,
                            panel_sequences=len(indices), positions_per_sequence=positions.shape[1],
                            dose=DOSE, seed=SEED, elapsed_s=perf_counter()-tic,
                            mean_reference_difference=baseline_gap, mean_reference_error=float(error.mean()),
                            max_reference_error=float(error.max()),
                            checkpoint_sha256=receipt["checkpoint_sha256"], device=torch.cuda.get_device_name())
                receipt_path.write_text(json.dumps(meta, indent=2) + "\n")
            del model, bases, losses


if __name__ == "__main__":
    main()
