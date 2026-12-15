"""Deterministic sequential reader for the existing FineWeb token shards."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch


class BinaryTokenCorpus:
    def __init__(self, manifest_path: str, seq_len: int, expected_vocab_size: int):
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text())
        self.seq_len = int(seq_len)
        self.sha256 = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
        if int(self.manifest["vocab_size"]) > expected_vocab_size:
            raise ValueError("dataset vocabulary exceeds model vocabulary")
        dtype = {"uint16": np.uint16, "uint32": np.uint32}[self.manifest["dtype"]]
        self.dtype = dtype
        self.paths: dict[str, list[Path]] = {}
        self.ends: dict[str, np.ndarray] = {}
        self._cache: OrderedDict[tuple[str, int], np.memmap] = OrderedDict()
        self._cache_limit = 8
        # A continuation may change the optimizer-level global batch while
        # preserving the exact next sequence in the deterministic token stream.
        self.train_sequence_offset = 0
        for split in ("train", "val"):
            paths = [self.root / item["path"] for item in self.manifest["splits"][split]]
            missing = [str(path) for path in paths if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"missing token shards: {missing[:4]}")
            token_counts = [int(item["tokens"]) for item in self.manifest["splits"][split]]
            counts = np.asarray([(tokens - 1) // self.seq_len for tokens in token_counts], dtype=np.int64)
            self.paths[split] = paths
            self.ends[split] = np.cumsum(counts)

    def _array(self, split: str, shard: int) -> np.memmap:
        key = (split, shard)
        array = self._cache.pop(key, None)
        if array is None:
            array = np.memmap(self.paths[split][shard], mode="r", dtype=self.dtype)
        self._cache[key] = array
        while len(self._cache) > self._cache_limit:
            _, evicted = self._cache.popitem(last=False)
            mmap_object = getattr(evicted, "_mmap", None)
            if mmap_object is not None:
                mmap_object.close()
        return array

    def batch(self, split: str, step: int, micro_step: int, rank: int, batch_size: int,
              world_size: int, accumulation: int, device: torch.device):
        if split == "train":
            first = self.train_sequence_offset + (
                (step * accumulation + micro_step) * world_size + rank
            ) * batch_size
        else:
            # Evaluation is fixed and disjoint across ranks.
            first = (step * world_size + rank) * batch_size
        final = first + batch_size
        if final > int(self.ends[split][-1]):
            raise RuntimeError(f"{split} token stream exhausted at sequence {final}")
        samples = np.empty((batch_size, self.seq_len + 1), dtype=np.int64)
        for row, sequence_index in enumerate(range(first, final)):
            shard = int(np.searchsorted(self.ends[split], sequence_index, side="right"))
            prior = 0 if shard == 0 else int(self.ends[split][shard - 1])
            start = (sequence_index - prior) * self.seq_len
            samples[row] = self._array(split, shard)[start:start + self.seq_len + 1]
        tokens = torch.from_numpy(samples)
        return (tokens[:, :-1].to(device, non_blocking=True),
                tokens[:, 1:].to(device, non_blocking=True))

    def contract(self, micro_batch: int, accumulation: int, world_size: int) -> dict:
        per_step = self.seq_len * micro_batch * accumulation * world_size
        return {"manifest": str(self.manifest_path), "manifest_sha256": self.sha256,
                "sequence_length": self.seq_len, "micro_batch_size": micro_batch,
                "grad_accum_steps": accumulation, "world_size": world_size,
                "tokens_per_optimizer_step": per_step,
                "usable_train_tokens": int(self.ends["train"][-1]) * self.seq_len}

