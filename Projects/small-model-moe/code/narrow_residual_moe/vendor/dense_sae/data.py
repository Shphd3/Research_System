from __future__ import annotations

import bisect
import glob
import os
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class BinaryTokenDataset(Dataset):
    """Read a continuous token stream from recursively discovered binary shards."""

    def __init__(
        self,
        dataset_dir: str | os.PathLike[str],
        seq_len: int,
        dtype: str = "uint32",
        max_tokens: int | None = None,
    ) -> None:
        if seq_len < 1:
            raise ValueError("seq_len must be positive")

        self.dataset_dir = Path(dataset_dir)
        self.seq_len = seq_len
        self.dtype = np.dtype(dtype)
        self.item_size = self.dtype.itemsize
        self._memmaps: dict[str, np.memmap] = {}

        files = sorted(glob.glob(str(self.dataset_dir / "**" / "*.bin"), recursive=True))
        if not files:
            raise FileNotFoundError(f"no .bin shards found under {self.dataset_dir}")

        self.file_starts: list[int] = []
        self.file_ranges: list[tuple[int, int, str]] = []
        cumulative_tokens = 0
        for file_path in files:
            size_bytes = os.path.getsize(file_path)
            if size_bytes % self.item_size:
                raise ValueError(f"{file_path} size is not aligned to dtype {self.dtype}")
            token_count = size_bytes // self.item_size
            if token_count == 0:
                continue
            self.file_starts.append(cumulative_tokens)
            self.file_ranges.append((cumulative_tokens, cumulative_tokens + token_count, file_path))
            cumulative_tokens += token_count

        if cumulative_tokens <= seq_len:
            raise ValueError(
                f"dataset contains {cumulative_tokens} tokens, but one sample needs {seq_len + 1}"
            )

        if max_tokens is not None:
            if max_tokens <= seq_len:
                raise ValueError("max_tokens must exceed seq_len")
            if max_tokens > cumulative_tokens:
                raise ValueError(
                    f"max_tokens={max_tokens} exceeds the {cumulative_tokens}-token dataset"
                )
            cumulative_tokens = max_tokens
        self.total_tokens = cumulative_tokens
        # Consecutive samples share the boundary target/input token and waste no token.
        self.total_samples = (cumulative_tokens - 1) // seq_len

    def __len__(self) -> int:
        return self.total_samples

    def _memmap(self, file_path: str) -> np.memmap:
        if file_path not in self._memmaps:
            self._memmaps[file_path] = np.memmap(file_path, dtype=self.dtype, mode="r")
        return self._memmaps[file_path]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)

        start = index * self.seq_len
        remaining = self.seq_len + 1
        cursor = start
        file_index = bisect.bisect_right(self.file_starts, start) - 1
        chunks: list[np.ndarray] = []

        while remaining > 0:
            range_start, range_end, file_path = self.file_ranges[file_index]
            local_start = cursor - range_start
            read_count = min(remaining, range_end - cursor)
            shard = self._memmap(file_path)
            chunks.append(np.asarray(shard[local_start : local_start + read_count], dtype=np.int64))
            remaining -= read_count
            cursor += read_count
            file_index += 1

        tokens = torch.from_numpy(np.concatenate(chunks))
        return tokens[:-1], tokens[1:]


class DistributedBlockSampler(Sampler[int]):
    """Memory-bounded distributed shuffle with sequential reads inside blocks.

    A full ``torch.randperm`` is prohibitive for billion-sample token streams.
    This sampler shuffles global superblocks, gives every rank a disjoint
    contiguous slice inside each superblock, and drops only the final partial
    superblock so every rank yields exactly the same number of samples.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        num_replicas: int,
        rank: int,
        seed: int,
        rank_block_size: int = 512,
        shuffle: bool = True,
        drop_partial_superblock: bool = True,
    ) -> None:
        if num_replicas < 1:
            raise ValueError("num_replicas must be positive")
        if not 0 <= rank < num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        if rank_block_size < 1:
            raise ValueError("rank_block_size must be positive")

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.shuffle = shuffle
        self.drop_partial_superblock = drop_partial_superblock
        self.epoch = 0
        self.start_offset = 0

        samples_per_rank = len(dataset) // num_replicas
        if samples_per_rank < 1:
            raise ValueError("dataset must contain at least one sample per distributed rank")
        self.rank_block_size = min(rank_block_size, samples_per_rank)
        self.global_block_size = self.rank_block_size * num_replicas
        self.num_global_blocks = len(dataset) // self.global_block_size
        tail = len(dataset) % self.global_block_size
        self.tail_samples_per_rank = 0 if drop_partial_superblock else tail // num_replicas
        self.num_samples = (
            self.num_global_blocks * self.rank_block_size + self.tail_samples_per_rank
        )

    def __len__(self) -> int:
        return self.num_samples - self.start_offset

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.start_offset = 0

    def set_start_offset(self, sample_offset: int) -> None:
        if not 0 <= sample_offset <= self.num_samples:
            raise ValueError("sample_offset must be in [0, num_samples]")
        self.start_offset = sample_offset

    def __iter__(self) -> Iterator[int]:
        block_order: list[int | None] = list(range(self.num_global_blocks))
        if self.tail_samples_per_rank:
            block_order.append(None)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(block_order)
        rank_offset = self.rank * self.rank_block_size
        remaining_offset = self.start_offset
        for block_index in block_order:
            chunk_size = (
                self.tail_samples_per_rank if block_index is None else self.rank_block_size
            )
            if remaining_offset >= chunk_size:
                remaining_offset -= chunk_size
                continue
            start = (
                self.num_global_blocks * self.global_block_size
                + self.rank * self.tail_samples_per_rank
                if block_index is None
                else block_index * self.global_block_size + rank_offset
            )
            start += remaining_offset
            end = start + chunk_size - remaining_offset
            remaining_offset = 0
            yield from range(start, end)


class ReferenceTopologyBlockSampler(Sampler[int]):
    """Partition one reference topology's batches over more comparison ranks.

    The active SAE run uses four ranks, two samples per microbatch and sixteen
    microbatches per update.  The eight-rank baseline uses half as many local
    samples per update.  This sampler splits each reference-rank update into
    contiguous lanes, so every logical update sees exactly the same global
    sample indices despite the different GPU count.

    Only full reference superblocks are supported.  The 10B comparison ends
    well before the fixed 30B view's partial tail.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        num_replicas: int,
        rank: int,
        seed: int,
        reference_replicas: int,
        reference_rank_block_size: int,
        reference_samples_per_update: int,
        samples_per_update: int,
        shuffle: bool = False,
    ) -> None:
        if num_replicas % reference_replicas:
            raise ValueError("comparison replicas must be a multiple of reference replicas")
        self.lanes = num_replicas // reference_replicas
        if reference_samples_per_update != samples_per_update * self.lanes:
            raise ValueError("comparison update does not exactly partition the reference update")
        if reference_rank_block_size % reference_samples_per_update:
            raise ValueError("reference block must contain complete logical updates")
        if not 0 <= rank < num_replicas:
            raise ValueError("rank is outside the comparison topology")
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.reference_replicas = reference_replicas
        self.reference_rank_block_size = reference_rank_block_size
        self.reference_samples_per_update = reference_samples_per_update
        self.samples_per_update = samples_per_update
        self.global_block_size = reference_replicas * reference_rank_block_size
        self.num_global_blocks = len(dataset) // self.global_block_size
        self.reference_rank = rank // self.lanes
        self.lane = rank % self.lanes
        self.num_samples = (
            self.num_global_blocks * reference_rank_block_size // self.lanes
        )
        self.shuffle = shuffle
        self.epoch = 0
        self.start_offset = 0

    def __len__(self) -> int:
        return self.num_samples - self.start_offset

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.start_offset = 0

    def set_start_offset(self, sample_offset: int) -> None:
        if not 0 <= sample_offset <= self.num_samples:
            raise ValueError("sample_offset must be in [0, num_samples]")
        self.start_offset = sample_offset

    def __iter__(self) -> Iterator[int]:
        block_order = list(range(self.num_global_blocks))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(block_order)
        skipped = self.start_offset
        for block_index in block_order:
            reference_base = (
                block_index * self.global_block_size
                + self.reference_rank * self.reference_rank_block_size
            )
            for update_start in range(
                0, self.reference_rank_block_size, self.reference_samples_per_update
            ):
                lane_start = (
                    reference_base
                    + update_start
                    + self.lane * self.samples_per_update
                )
                for index in range(lane_start, lane_start + self.samples_per_update):
                    if skipped:
                        skipped -= 1
                    else:
                        yield index
