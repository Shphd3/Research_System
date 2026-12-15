"""Frozen E16 assets, position masks and teacher replay for the offline L27 analysis."""
import argparse
import csv
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
from scipy import sparse
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conditional_capacity_e16 import DATA, DICTIONARY, EXP, SEQ, TREE, UNIGRAM, data, digest, rare_word_flags
from conditional_capacity_hifer_domains import PANEL, PREFIX, panel
from conditional_capacity_hifer_gradients import EOS, HF, HD4, load_model
from hifer_pair_dclm_domains import CORPUS, DOCUMENTS, DOMAIN_NAMES

SEED = 112929
PRIOR = EXP / "1129_hifer_pair_geometry"
MANIFEST = TREE / "e16_tree_manifest.json"
REFERENCE = EXP / "1129_narrow896_shared_fine/analysis_readout_hifer"
ASSET_IDS = (
    "model_qwen3_0p6b_base_official_a5", "sae_qwen3_0p6b_e16_layer27_final_1b",
    "dataset_teacher_routing_dev_eval_20261109", "analysis_hd4_e16_tree_20261113",
    "representation_e16_dclm_documents_20261121", "analysis_v62_a0_frequency_baseline_20261126",
    "analysis_narrow896_frozen_readout_hifer_20261129",
)


def content_flags(tokenizer):
    result = np.zeros(tokenizer.get_vocab_size(), dtype=bool)
    for start in range(0, len(result), 4096):
        indices = range(start, min(start + 4096, len(result)))
        strings = tokenizer.decode_batch([[i] for i in indices], skip_special_tokens=True)
        result[start:start + len(strings)] = [
            any(unicodedata.category(char)[0] in "LNM" for char in value) for value in strings
        ]
    return result


def tokenizer_and_masks():
    sys.path.insert(0, str(HF))
    from tokenizers import Tokenizer

    lineage = json.loads(MANIFEST.read_text())["teacher"]
    path = Path(lineage["base"]) / "tokenizer.json"
    expected = json.loads((CORPUS / "mapping.json").read_text())["identity"]["tokenizer_sha256"]
    if digest(path) != expected:
        raise ValueError("Teacher tokenizer hash differs")
    tokenizer = Tokenizer.from_file(str(path))
    return tokenizer, content_flags(tokenizer), rare_word_flags()


def dclm_layout(split, content, rare):
    teacher_manifest = json.loads(MANIFEST.read_text())
    source = DATA / f"{split}_tokens.npy"
    if digest(source) != teacher_manifest[f"{split.lower()}_tokens_sha256"]:
        raise ValueError(f"Unexpected {split} token file")
    ids = np.load(source, mmap_mode="r")
    size = len(ids) - 1
    if size != 2_097_152:
        raise ValueError(f"Unexpected {split} packed size")
    eos = np.flatnonzero(ids[:-1] == EOS)
    docs = np.searchsorted(eos, np.arange(size))
    labels = np.full(size, -1, dtype=np.int8)
    mapping = json.loads((CORPUS / "mapping.json").read_text())
    corpus_manifest = json.loads((CORPUS / "results_manifest.json").read_text())
    if (digest(DOCUMENTS) != corpus_manifest["files"]["tables/documents.csv"]["sha256"]
            or mapping["source_ranges"] != json.loads((DATA / "split.json").read_text())):
        raise ValueError("DCLM corpus metadata differs")
    counts = np.zeros(4, dtype=int)
    with DOCUMENTS.open() as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split:
                continue
            start = int(row["packed_offset"])
            stop = start + int(row["length"])
            source_start = mapping["source_ranges"][split][0] + start
            if (not 0 <= start < stop < size or ids[stop] != EOS
                    or (start and ids[start - 1] != EOS) or docs[start] != docs[stop]
                    or int(row["source_start"]) != source_start
                    or int(row["source_stop"]) != source_start + stop - start
                    or (labels[start:stop] >= 0).any()):
                raise ValueError("DCLM source document alignment differs")
            label = DOMAIN_NAMES.index(row["domain"])
            labels[start:stop] = label
            counts[label] += 1
    np.testing.assert_array_equal(counts, [mapping["domains"][split][name] for name in DOMAIN_NAMES])
    if (labels >= 0).sum() != mapping["tokens"][split]:
        raise ValueError("DCLM source label count differs")
    if split == "EVAL":
        with np.load(PRIOR / "dclm_site_context.npz") as cache:
            if "document_table_sha256" in cache and str(cache["document_table_sha256"]) != digest(DOCUMENTS):
                raise ValueError("Site context cache document lineage differs")
            if str(cache["eval_tokens_sha256"]) != teacher_manifest["eval_tokens_sha256"]:
                raise ValueError("Site context cache token lineage differs")
            np.testing.assert_array_equal(cache["labels"], labels)
            labels = cache["labels"]
    dr = content[ids[:-1]]
    rr = (ids[:-1] != EOS) & content[ids[1:]] & rare[ids[1:]]
    return dict(tokens=np.asarray(ids), docs=docs, labels=labels, content=dr, rare=rr)


def read_codes(split):
    pieces = []
    for shard_index in range(32):
        indices, values = data(split, shard_index)
        pieces.append(as_csr(indices, values))
    return sparse.vstack(pieces, format="csr")


def as_csr(indices, values):
    rows, slots = np.nonzero((values > 0) & (indices >= 0))
    return sparse.csr_matrix(
        (values[rows, slots].astype(np.float32), (rows, indices[rows, slots])),
        shape=(len(indices), DICTIONARY),
    )


def sample_sequences(mask, n, rng):
    picks = []
    for i, row in enumerate(mask.reshape(-1, SEQ)):
        eligible = np.flatnonzero(row)
        picks.append(i * SEQ + rng.choice(eligible, min(n, len(eligible)), replace=False))
    return np.sort(np.concatenate(picks))


class BeforeMLP(Exception):
    def __init__(self, hidden, residual):
        self.hidden = hidden
        self.residual = residual


class Replay:
    def __init__(self):
        self.model, self.sae = load_model(json.loads(MANIFEST.read_text()))
        self.layer = self.model.model.layers[27]
        self.residual = None
        self.hooks = (
            self.layer.post_attention_layernorm.register_forward_pre_hook(self._residual),
            self.layer.mlp.register_forward_pre_hook(self._stop),
        )

    def _residual(self, _module, args):
        self.residual = args[0]

    def _stop(self, _module, args):
        raise BeforeMLP(args[0], self.residual)

    @torch.no_grad()
    def prefix(self, x, attention=None):
        try:
            self.model.model(input_ids=x, attention_mask=attention, use_cache=False)
        except BeforeMLP as caught:
            return caught.hidden, caught.residual
        raise RuntimeError("Teacher missed L27 pre-MLP")

    @torch.no_grad()
    def sae_codes(self, h):
        values, ids = self.sae.encoder(h.float()).relu_().topk(32, dim=-1)
        return ids.cpu().numpy(), values.cpu().numpy()

    def gradients(self, h, residual, labels):
        results = []
        for start in range(0, len(h), 512):
            xx = h[start:start + 512].detach().requires_grad_(True)
            out = self.layer.mlp.forward(xx) + residual[start:start + 512]
            logits = self.model.lm_head(self.model.model.norm(out)).float()
            loss = F.cross_entropy(logits, labels[start:start + 512], reduction="sum")
            grad, = torch.autograd.grad(loss, xx)
            results.append(grad.float().detach().cpu().numpy())
        return np.concatenate(results)

    def packed(self, tokens, positions, metric):
        sequences = np.unique(positions // SEQ)
        collected = []
        for i in range(0, len(sequences), 16):
            seqs = sequences[i:i + 16]
            left, right = np.searchsorted(positions, [seqs[0] * SEQ, (seqs[-1] + 1) * SEQ])
            at = positions[left:right]
            indices = torch.as_tensor(tokens[seqs[:, None] * SEQ + np.arange(SEQ)], device="cuda",
                                      dtype=torch.long)
            h, residual = self.prefix(indices)
            row, col = np.searchsorted(seqs, at // SEQ), at % SEQ
            xx = h[row, col]
            if metric == "grad":
                target = torch.as_tensor(tokens[at + 1], device="cuda", dtype=torch.long)
                collected.append(self.gradients(xx, residual[row, col], target))
            else:
                with torch.no_grad():
                    y = self.layer.mlp.forward(xx)
                collected.append(np.stack((xx.float().cpu().numpy(), y.float().cpu().numpy()), axis=1))
                if i == 0:
                    cached_i, cached_z = data(metric, int(seqs[0]) // 32)
                    probe = at[at // SEQ // 32 == int(seqs[0]) // 32][:128]
                    ii, vv = self.sae_codes(xx[:len(probe)])
                    cached_at = probe % (32 * SEQ)
                    expected = np.sort(np.where(cached_z[cached_at] > 0, cached_i[cached_at], -1), axis=1)
                    observed = np.sort(np.where(vv > 0, ii, -1), axis=1)
                    if np.mean(np.any(expected != observed, axis=1)) > .01:
                        raise ValueError("Packed replay disagrees with frozen SAE codes")
            if i % 256 == 0:
                print(f"Teacher {metric}: {min(i + 16, len(sequences))}/{len(sequences)} sequences", flush=True)
        values = np.concatenate(collected)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite teacher result")
        return values


def arxiv_layout(tokenizer, content, rare, split):
    panel_rows, classes, panel_sha = panel()
    rows = [row for row in panel_rows if row["split"] == split]
    encoded = tokenizer.encode_batch([row["text"] for row in rows], add_special_tokens=False)
    tokens = [np.asarray(row.ids[:PREFIX], dtype=np.int32) for row in encoded]
    lengths = np.array([len(row) for row in tokens])
    docs = np.repeat(np.arange(len(rows)), lengths)
    subjects = np.repeat([classes.index(row["category"]) for row in rows], lengths)
    targets = np.concatenate([np.r_[x[1:], EOS] for x in tokens])
    current = np.concatenate(tokens)
    return dict(tokens=tokens, lengths=lengths, docs=docs, labels=subjects, content=content[current],
                rare=(current != EOS) & content[targets] & rare[targets], targets=targets,
                sample_ids=[row["sample_id"] for row in rows], panel_sha=panel_sha)


def arxiv_capture(replay, layout, split, out):
    pieces = []
    if split == "test":
        with np.load(PRIOR / "arxiv_test_token_features.npz") as cache:
            np.testing.assert_array_equal(cache["sample_ids"], layout["sample_ids"])
            np.testing.assert_array_equal(cache["lengths"], layout["lengths"])
            if str(cache["source_sha256"]) != layout["panel_sha"] or str(cache["e16_manifest_sha256"]) != digest(MANIFEST):
                raise ValueError("arXiv cache differs from the frozen panel/teacher manifest")
            ids = cache["feature_ids"]
            h = torch.from_numpy(cache["hidden_bfloat16_bits"]).view(torch.bfloat16)
        for start in range(0, len(h), 2048):
            chosen = ids[start:start + 2048]
            with torch.no_grad():
                xx = h[start:start + 2048].to("cuda").float()
                safe = torch.as_tensor(np.maximum(chosen, 0), device="cuda").long()
                values = replay.sae.encoder(xx).relu_().gather(1, safe).cpu().numpy()
            values[chosen < 0] = 0
            if (values[chosen >= 0] <= 0).any():
                raise ValueError("Frozen arXiv cached positive code has nonpositive teacher encoder score")
            pieces.append(as_csr(chosen, values))
    else:
        rows = layout["tokens"]
        for start in range(0, len(rows), 16):
            chunk = rows[start:start + 16]
            x = np.stack([np.pad(t, (0, PREFIX - len(t))) for t in chunk])
            mask = np.arange(PREFIX)[None, :] < np.array([len(t) for t in chunk])[:, None]
            h, _ = replay.prefix(torch.as_tensor(x, device="cuda"), torch.as_tensor(mask, device="cuda"))
            ids, values = replay.sae_codes(h[mask])
            pieces.append(as_csr(ids, values))
    sparse.save_npz(out / f"arxiv_{split}_codes.npz", sparse.vstack(pieces, format="csr"))


def arxiv_gradients(replay, layout, positions):
    result = []
    docs = np.unique(layout["docs"][positions])
    offsets = np.r_[0, np.cumsum(layout["lengths"])]
    for i in range(0, len(docs), 16):
        group = docs[i:i + 16]
        left, right = np.searchsorted(positions, [offsets[group[0]], offsets[group[-1] + 1]])
        at = positions[left:right]
        doc = layout["docs"][at]
        row, col = np.searchsorted(group, doc), at - offsets[doc]
        x = np.stack([np.pad(layout["tokens"][j], (0, PREFIX - layout["lengths"][j])) for j in group])
        mask = np.arange(PREFIX)[None, :] < layout["lengths"][group, None]
        h, residual = replay.prefix(torch.as_tensor(x, device="cuda"), torch.as_tensor(mask, device="cuda"))
        targets = torch.as_tensor(layout["targets"][at], device="cuda", dtype=torch.long)
        result.append(replay.gradients(h[row, col], residual[row, col], targets))
    return np.concatenate(result)


def prepare(out):
    tokenizer, content, rare = tokenizer_and_masks()
    replay = Replay()
    for split in ("DEV", "EVAL"):
        layout = dclm_layout(split, content, rare)
        np.savez(out / f"{split}_layout.npz", **{key: value for key, value in layout.items() if key != "tokens"})
        positions = sample_sequences(layout["content"] | layout["rare"], 96, np.random.default_rng(SEED))
        values = replay.packed(layout["tokens"], positions, split)
        np.savez(out / f"{split}_function.npz", positions=positions, hidden=values[:, 0], target=values[:, 1])
    for split in ("fit", "test"):
        layout = arxiv_layout(tokenizer, content, rare, split)
        arxiv_capture(replay, layout, split, out)
        print(f"arXiv {split}: {len(layout['docs'])} tokens", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    prepare(args.out)
