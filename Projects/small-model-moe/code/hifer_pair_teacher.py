"""Frozen E16 context means and Qwen3 vocabulary readout for HIFER pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from conditional_capacity_e16 import DATA, DICTIONARY, SEQ, SEQS_PER_SHARD, TREE, data, digest

MICRO = 16


def load_frozen_teacher(device):
    from e16_base import BASE, LAYER, SAE, load_teacher

    manifest = json.loads((TREE / "e16_tree_manifest.json").read_text())
    teacher = manifest["teacher"]
    assert str(BASE) == teacher["base"] and str(SAE) == teacher["sae"] and LAYER == teacher["layer"]
    for path, key in ((BASE / "model.safetensors", "model_weights_sha256"),
                      (BASE / "config.json", "model_config_sha256"), (SAE, "sae_sha256")):
        if digest(path) != teacher[key]:
            raise ValueError(f"Frozen teacher identity differs at {path}")
    model, sae = load_teacher(device)
    if model.config.tie_word_embeddings is not True:
        raise ValueError("The expected Qwen3 Base vocabulary projection is tied")
    return model, sae, LAYER, manifest


@torch.inference_mode()
def collect_context(out, device):
    from e16_base import MLPInputCaptured

    model, sae, layer, manifest = load_frozen_teacher(device)
    source = DATA / "EVAL_tokens.npy"
    if digest(source) != manifest["eval_tokens_sha256"]:
        raise ValueError("Unexpected EVAL tokens")
    tokens = np.load(source, mmap_mode="r")[:-1].reshape(1024, SEQ)
    def capture(_module, args):
        raise MLPInputCaptured(args[0])
    hook = model.layers[layer].mlp.register_forward_pre_hook(capture)
    dim = sae.d_model
    counts = np.zeros(DICTIONARY, dtype=np.int64)
    sums = torch.zeros((DICTIONARY, dim), dtype=torch.float32, device=device)
    global_sum = torch.zeros(dim, dtype=torch.float64, device=device)
    checked = positive_disagreement = 0
    try:
        for shard in range(32):
            ids, vals = data("EVAL", shard)
            for start in range(0, SEQS_PER_SHARD, MICRO):
                seq_start = shard * SEQS_PER_SHARD + start
                inp = torch.as_tensor(tokens[seq_start:seq_start + MICRO].copy(), device=device)
                try:
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        model(input_ids=inp, use_cache=False)
                except MLPInputCaptured as captured:
                    h = captured.activation.reshape(-1, dim).float()
                else:
                    raise RuntimeError("Frozen teacher missed the L27 pre-MLP input")
                global_sum += h.sum(dim=0, dtype=torch.float64)
                positions = slice(start * SEQ, (start + MICRO) * SEQ)
                i, v = ids[positions], vals[positions]
                # Verify active code membership against fresh FP32 SAE encoding on fixed probes.
                probe = np.arange(96) * 337
                h_probe = h[torch.as_tensor(probe, device=device)]
                fresh_values, fresh_ids = sae.encoder(h_probe).relu_().topk(sae.k, dim=-1)
                fresh = np.where(fresh_values.cpu().numpy() > 0, fresh_ids.cpu().numpy(), -1)
                cached = np.where(v[probe] > 0, i[probe], -1)
                positive_disagreement += int(np.count_nonzero(np.any(np.sort(fresh, axis=1) !=
                                                                     np.sort(cached, axis=1), axis=1)))
                checked += len(probe)
                row, slot = np.nonzero(v > 0)
                features = i[row, slot].astype(np.int32)
                counts += np.bincount(features, minlength=DICTIONARY)
                features = torch.as_tensor(features, device=device)
                row = torch.as_tensor(row, device=device)
                for feature_part, row_part in zip(features.split(131072), row.split(131072)):
                    sums.index_add_(0, feature_part, h[row_part])
            if (shard + 1) % 4 == 0:
                print(f"EVAL context moments {shard + 1}/32, code probes differing "
                      f"{positive_disagreement}/{checked}", flush=True)
    finally:
        hook.remove()
    if positive_disagreement / checked > .01:
        raise ValueError("Frozen cache active features and teacher replay disagree on >1% of probe positions")
    means = sums.cpu().numpy() / counts[:, None].clip(min=1)
    np.savez(out / "context_means.npz", means=means.astype(np.float32), count=counts,
             global_mean=(global_sum / tokens.size).cpu().numpy(), probe_positions=checked,
             probe_disagreements=positive_disagreement, eval_positions=tokens.size,
             token_sha256=manifest["eval_tokens_sha256"])
    print(f"Positive context feature means written for {np.count_nonzero(counts)} features", flush=True)


@torch.inference_mode()
def vocabulary_geometry(feature_ids, device):
    model, sae, _, _ = load_frozen_teacher(device)
    dec = sae.W_dec[torch.as_tensor(feature_ids, device=device)].float()
    # The output layer and embedding matrix are tied in the frozen Qwen3 Base.
    # RMSNorm's scalar denominator cancels for both positive top-k ranks and cosine.
    scaled = dec * model.norm.weight.float()
    w = model.embed_tokens.weight.float()
    # Form the Gram matrix in hidden space, avoiding a vocabulary-width matrix for all atoms.
    gram = w.T @ w
    product = scaled @ gram
    norm = ((scaled * product).sum(dim=1)).sqrt()
    if not torch.isfinite(norm).all() or not (norm > 0).all():
        raise ValueError("Vocabulary projection contains unsupported feature directions")
    top = []
    for chunk in scaled.split(128):
        top.append((chunk @ w.T).topk(50, dim=1).indices.cpu().numpy())
    return dec.cpu().numpy(), (scaled / norm[:, None]).cpu().numpy(), gram.cpu().numpy(), np.vstack(top)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    collect_context(args.out, torch.device(args.device))


if __name__ == "__main__":
    main()
