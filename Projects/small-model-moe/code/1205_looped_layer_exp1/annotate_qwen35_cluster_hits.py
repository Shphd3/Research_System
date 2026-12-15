"""Apply the frozen Qwen-Scope L14 cluster labels to the Loop held-out prefixes."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tokenizers import Tokenizer

from experiment1 import TokenSequences
from teacher_sae_loop_eval import CONTEXT, align, byte_vocabulary, write_arrays

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1204_qwen35_l14_qwenscope_clusters"))
from extract_official import MODEL, OUT, SAE, digest, hide_unavailable_extensions, native, open_sae


def pack_hits(ids, coefficients, labels, groups):
    group = labels[ids]
    rows, columns = np.nonzero((group >= 0) & (coefficients != 0))
    energy = np.bincount(rows * groups + group[rows, columns],
                        weights=np.square(coefficients[rows, columns], dtype=np.float64),
                        minlength=len(ids) * groups).reshape(-1, groups)
    total = energy.sum(axis=1, keepdims=True)
    bits = np.uint32(1) << np.arange(groups, dtype=np.uint32)
    return {
        "any": ((energy > 0) * bits).sum(axis=1, dtype=np.uint32),
        "energy10": (((total > 0) & (energy >= 0.1 * total)) * bits).sum(axis=1, dtype=np.uint32),
    }


@torch.inference_mode()
def encode(batch, layers, rope, embedding, weight, bias):
    width = max(len(ids) for ids, _ in batch)
    input_ids = np.zeros((len(batch), width), dtype=np.int64)
    for row, (ids, _) in enumerate(batch):
        input_ids[row, :len(ids)] = ids
    hidden = torch.nn.functional.embedding(torch.as_tensor(input_ids, device="cuda"), embedding)
    pos = torch.arange(width, device="cuda")[None].expand(len(batch), -1)
    rotary = rope(hidden, pos[None].expand(3, -1, -1))
    blocked = torch.ones((width, width), device="cuda", dtype=torch.bool).triu_(1)
    mask = torch.zeros_like(blocked, dtype=embedding.dtype).masked_fill_(blocked, -torch.inf)[None, None]
    for layer in layers[:15]:
        hidden = layer(hidden, position_embeddings=rotary, position_ids=pos,
                       attention_mask=mask if layer.layer_type == "full_attention" else None)
    rows = np.repeat(np.arange(len(batch)), [len(positions) for _, positions in batch])
    positions = np.concatenate([positions for _, positions in batch])
    values, indices = [], []
    sampled = hidden[torch.as_tensor(rows, device="cuda"), torch.as_tensor(positions, device="cuda")]
    for part in sampled.split(1024):
        value, index = torch.nn.functional.linear(part.float(), weight, bias).topk(50, dim=-1)
        values.append(value.cpu().numpy())
        indices.append(index.cpu().numpy())
    return np.concatenate(indices), np.concatenate(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hide_unavailable_extensions()
    native.MODEL35 = MODEL
    torch.backends.cuda.matmul.allow_tf32 = False
    _, layers, rope, embedding = native.assemble("qwen35", 15)
    sae_checkpoint = SAE / "layer14.sae.pt"
    sae_hash = digest(sae_checkpoint)
    original = json.loads((OUT / "qwen35/extraction.json").read_text())
    assert original["checkpoint_sha256"] == sae_hash
    tokenizer_path = MODEL / "tokenizer.json"
    tokenizer_hash = digest(tokenizer_path)
    assert tokenizer_hash == original["tokenizer_sha256"]
    sae = open_sae()
    weight, bias = sae["W_enc"].cuda(), sae["b_enc"].cuda()
    labels_by_group = {}
    for size in (8, 32):
        path = OUT / "routing" / f"groups{size}" / "qwen35_labels.npz"
        with np.load(path, allow_pickle=False) as state:
            labels = state["token_ppmi"]
            assert labels.shape == (32768,) and set(np.unique(labels)) == set(range(-1, size))
            assert (labels[state["shared"]] < 0).all()
        labels_by_group[size] = (labels, digest(path))

    # Verify the exact L14 hook and SAE on a fixed 64-document native panel.
    with np.load(native.OUT / "input_build.npz", allow_pickle=False) as source:
        native_tokens = source["qwen35"][:64, :64]
    a, b = encode([(ids, np.arange(64)) for ids in native_tokens], layers, rope, embedding, weight, bias)
    with np.load(OUT / "qwen35_build.npz", allow_pickle=False) as known:
        reference_ids = known["j"][:64].reshape(-1, 50)
        reference_values = known["v"][:64].reshape(-1, 50)
    parity = {}
    for size, (labels, _) in labels_by_group.items():
        observed = pack_hits(a, b, labels, size)
        expected = pack_hits(reference_ids, reference_values, labels, size)
        for key in observed:
            match = float(np.mean(observed[key] == expected[key]))
            assert match >= 0.999, (size, key, match)
            parity[f"{key}_{size}"] = match

    data = args.run / "input/bins"
    manifest = data / "manifest.json"
    student = Tokenizer.from_file(json.loads(manifest.read_text())["tokenizer_path"])
    teacher = Tokenizer.from_file(str(tokenizer_path))
    sequences = TokenSequences(str(data), "heldout", CONTEXT, limit=args.limit)
    fragments, aligned, skipped = align(sequences.get(range(len(sequences))).numpy(), teacher,
                                        byte_vocabulary(student), byte_vocabulary(teacher))
    print(f"Aligned {aligned.sum():,} positions from {len(sequences)} sequences. Native parity {parity}.", flush=True)
    result = {f"{definition}_{size}": np.zeros(aligned.shape, dtype=np.uint32)
              for definition in ("any", "energy10") for size in labels_by_group}
    ordered = sorted(fragments, key=lambda f: len(f.teacher_ids))
    start = seen = 0
    begin = perf_counter()
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and (end - start + 1) * len(ordered[end].teacher_ids) <= 8192:
            end += 1
        batch = ordered[start:end]
        ids, coefficients = encode([(f.teacher_ids, f.teacher_positions) for f in batch],
                                   layers, rope, embedding, weight, bias)
        seq = np.repeat([f.sequence for f in batch], [len(f.student_positions) for f in batch])
        pos = np.concatenate([f.student_positions for f in batch])
        for size, (labels, _) in labels_by_group.items():
            for definition, mask in pack_hits(ids, coefficients, labels, size).items():
                result[f"{definition}_{size}"][seq, pos] = mask
        if (seen + len(ids)) // 250_000 > seen // 250_000:
            print(f"Annotated {seen + len(ids):,} positions in {perf_counter() - begin:.1f} s", flush=True)
        seen += len(ids)
        start = end
    assert seen == aligned.sum()
    manifest_hash = digest(manifest)
    write_arrays(args.output / "qwen35_l14_cluster_hits.npz", aligned=aligned, **result,
                 data_manifest_sha256=manifest_hash)
    receipt = dict(aligned_positions=seen, sequences=len(sequences), skipped=skipped, native_parity=parity,
                   sae_sha256=sae_hash, tokenizer_sha256=tokenizer_hash, data_manifest_sha256=manifest_hash,
                   labels_sha256={size: h for size, (_, h) in labels_by_group.items()},
                   torch=torch.__version__, elapsed_s=perf_counter() - begin)
    (args.output / "qwen35_l14_annotation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
