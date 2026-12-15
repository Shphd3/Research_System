"""Replay the frozen E16 teacher on packed DCLM EVAL, grouping by verified source site labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from conditional_capacity_e16 import DATA, DICTIONARY, EXP, SEQ, SEQS_PER_SHARD, data, digest
from hifer_pair_teacher import MICRO, load_frozen_teacher


CORPUS = EXP / "1121_sae_corpus_model"
DOCUMENTS = CORPUS / "tables/documents.csv"
DOMAIN_NAMES = ("EduGov", "QA", "Web", "Wiki")


def document_labels(tokens, teacher_manifest):
    manifest = json.loads((CORPUS / "results_manifest.json").read_text())
    mapping = json.loads((CORPUS / "mapping.json").read_text())
    observed_digest = digest(DOCUMENTS)
    if observed_digest != manifest["files"]["tables/documents.csv"]["sha256"]:
        raise ValueError("DCLM site-label table hash differs")
    split = json.loads((DATA / "split.json").read_text())
    if mapping["source_ranges"] != split or any(
        manifest["teacher"][key] != teacher_manifest["teacher"][key]
        for key in ("model_config_sha256", "model_weights_sha256", "sae_sha256")
    ):
        raise ValueError("DCLM site-label table covers different tokens or SAE lineage")
    lo = split["EVAL"][0]
    labels = np.full(tokens.size, -1, dtype=np.int8)
    doc_counts = np.zeros(len(DOMAIN_NAMES), dtype=int)
    with DOCUMENTS.open(newline="") as handle:
        for doc in csv.DictReader(handle):
            if doc["split"] != "EVAL":
                continue
            start, width = int(doc["packed_offset"]), int(doc["length"])
            if not 0 <= start < start + width < tokens.size or int(doc["source_start"]) != lo + start:
                raise ValueError("DCLM document offset exceeds the frozen EVAL slice")
            if int(doc["source_stop"]) != lo + start + width or tokens[start + width] != split["eos_token"]:
                raise ValueError("DCLM document end does not align with an EVAL EOS")
            if labels[start:start + width].max() != -1:
                raise ValueError("DCLM site labels overlap")
            label = DOMAIN_NAMES.index(doc["domain"])
            labels[start:start + width] = label
            doc_counts[label] += 1
    np.testing.assert_array_equal(doc_counts, [mapping["domains"]["EVAL"][name] for name in DOMAIN_NAMES])
    if np.count_nonzero(labels >= 0) != mapping["tokens"]["EVAL"]:
        raise ValueError("DCLM mapped token count differs")
    return labels, doc_counts, observed_digest


@torch.inference_mode()
def collect(destination, device):
    from e16_base import MLPInputCaptured

    device = torch.device(device)
    model, sae, layer, manifest = load_frozen_teacher(device)
    source = DATA / "EVAL_tokens.npy"
    if digest(source) != manifest["eval_tokens_sha256"]:
        raise ValueError("Unexpected DCLM EVAL tokens")
    tokens = np.load(source, mmap_mode="r")[:-1]
    labels, docs, document_table_sha256 = document_labels(tokens, manifest)

    def capture(_module, args):
        raise MLPInputCaptured(args[0])

    hook = model.layers[layer].mlp.register_forward_pre_hook(capture)
    num_domains, dim = len(DOMAIN_NAMES), sae.d_model
    sums = torch.zeros((num_domains * DICTIONARY, dim), dtype=torch.float32, device=device)
    total = torch.zeros((num_domains, dim), dtype=torch.float64, device=device)
    counts = np.zeros(num_domains * DICTIONARY, dtype=np.int64)
    probes, differing = 0, 0
    frozen_batches = tokens.reshape(-1, SEQ)
    positions = SEQS_PER_SHARD * SEQ
    try:
        for shard in range(32):
            ids, vals = data("EVAL", shard)
            for start in range(0, SEQS_PER_SHARD, MICRO):
                seq_start = shard * SEQS_PER_SHARD + start
                test_range = slice(start * SEQ, (start + MICRO) * SEQ)
                local_labels = labels[shard * positions + test_range.start:shard * positions + test_range.stop]
                batch = torch.as_tensor(frozen_batches[seq_start:seq_start + MICRO].copy(), device=device)
                try:
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        model(input_ids=batch, use_cache=False)
                except MLPInputCaptured as captured:
                    hidden = captured.activation.reshape(-1, dim).float()
                else:
                    raise RuntimeError("Frozen teacher did not reach L27 pre-MLP hook")
                for label in range(num_domains):
                    selected = torch.as_tensor(np.flatnonzero(local_labels == label), device=device)
                    total[label] += hidden.index_select(0, selected).sum(dim=0, dtype=torch.float64)

                probe = np.arange(96) * 337
                ix, value = ids[test_range], vals[test_range]
                fresh_values, fresh_ids = sae.encoder(hidden[probe]).relu_().topk(sae.k, dim=-1)
                fresh = np.where(fresh_values.cpu().numpy() > 0, fresh_ids.cpu().numpy(), -1)
                cached = np.where(value[probe] > 0, ix[probe], -1)
                differing += np.count_nonzero(np.any(np.sort(fresh, axis=1) != np.sort(cached, axis=1), axis=1))
                probes += len(probe)

                row, slot = np.nonzero((value > 0) & (local_labels >= 0)[:, None])
                joint_ids = local_labels[row].astype(np.int32) * DICTIONARY + ix[row, slot].astype(np.int32)
                counts += np.bincount(joint_ids, minlength=num_domains * DICTIONARY)
                feature_index = torch.as_tensor(joint_ids, device=device)
                row_index = torch.as_tensor(row, device=device)
                for features, rows in zip(feature_index.split(131072), row_index.split(131072)):
                    sums.index_add_(0, features, hidden[rows])
            if (shard + 1) % 4 == 0:
                print(f"DCLM site context replay {shard + 1}/32, code probes differing {differing}/{probes}", flush=True)
    finally:
        hook.remove()
    if differing / probes > .01:
        raise ValueError("Fresh teacher probe differs from frozen codes on more than 1% of positions")
    occurrences = counts.reshape(num_domains, DICTIONARY)
    token_count = np.bincount(labels[labels >= 0], minlength=num_domains)
    denom = np.maximum(occurrences, 1).astype(np.float32)
    means = sums.cpu().numpy().reshape(num_domains, DICTIONARY, dim) / denom[:, :, None]
    np.savez_compressed(
        destination, labels=labels, domains=DOMAIN_NAMES, document_counts=docs, token_counts=token_count,
        counts=occurrences, means=means, panel_means=(total.cpu().numpy() / token_count[:, None]).astype(np.float32),
        eval_tokens_sha256=manifest["eval_tokens_sha256"], document_table_sha256=document_table_sha256,
        code_probe_positions=probes, code_probe_disagreements=differing,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    collect(args.output, args.device)


if __name__ == "__main__":
    main()
