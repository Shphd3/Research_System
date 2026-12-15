from __future__ import annotations

import bisect
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass
class SAEOutput:
    reconstruction: torch.Tensor
    latents: torch.Tensor
    topk_indices: torch.Tensor
    topk_values: torch.Tensor
    preactivations: torch.Tensor


def normalized_mse(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    numerator = (reconstruction.float() - target.float()).pow(2).mean()
    denominator = target.float().pow(2).mean().clamp_min(1e-12)
    return numerator / denominator


class TopKSAE(nn.Module):
    """Minimal ReLU Top-K sparse autoencoder for Qwen router-input states."""

    def __init__(self, d_model: int, n_latents: int, k: int):
        super().__init__()
        if not 0 < k <= n_latents:
            raise ValueError(f"k must be in [1, n_latents], got {k}")
        self.d_model = int(d_model)
        self.n_latents = int(n_latents)
        self.k = int(k)
        self.postact_fn = "relu_topk"
        self.encoder = nn.Linear(self.d_model, self.n_latents, bias=True)
        self.decoder = nn.Linear(self.n_latents, self.d_model, bias=True)
        self.metadata: dict[str, Any] = {}
        self.reset_parameters()

    @property
    def W_enc(self) -> torch.Tensor:
        return self.encoder.weight.T

    @property
    def W_dec(self) -> torch.Tensor:
        return self.decoder.weight.T

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        nn.init.zeros_(self.encoder.bias)
        with torch.no_grad():
            copied = self.encoder.weight.T.clone()
            copied = copied / copied.norm(dim=0, keepdim=True).clamp_min(1e-12)
            self.decoder.weight.copy_(copied)
            self.decoder.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_columns_(self) -> None:
        self.decoder.weight.div_(
            self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-12)
        )

    def encode_topk(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        preactivations = self.encoder(x)
        positive = torch.relu(preactivations)
        values, indices = torch.topk(positive, self.k, dim=-1, sorted=False)
        latents = torch.zeros_like(positive).scatter(-1, indices, values)
        return values, indices, latents, preactivations

    def forward(self, x: torch.Tensor) -> SAEOutput:
        values, indices, latents, preactivations = self.encode_topk(x)
        reconstruction = self.decoder(latents)
        return SAEOutput(
            reconstruction=reconstruction,
            latents=latents,
            topk_indices=indices,
            topk_values=values,
            preactivations=preactivations,
        )

    def save_pretrained(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        payload = {
            "format": "a15_topk_sae_v1",
            "config": {
                "d_model": self.d_model,
                "n_latents": self.n_latents,
                "k": self.k,
                "postact_fn": self.postact_fn,
            },
            "state_dict": self.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, Path(path))

    @classmethod
    def from_pretrained(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> "TopKSAE":
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        config = payload["config"]
        model = cls(config["d_model"], config["n_latents"], config["k"])
        model.load_state_dict(payload["state_dict"])
        model.to(map_location)
        model.metadata = dict(payload.get("metadata", {}))
        return model


class BinaryTokenStream:
    """Deterministic rank-disjoint windows over a flat uint32 token file."""

    def __init__(
        self,
        path: str | Path,
        sequence_length: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.path = Path(path)
        self.sequence_length = int(sequence_length)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.tokens = np.memmap(self.path, dtype=np.uint32, mode="r")
        self.n_windows = len(self.tokens) // self.sequence_length
        if self.n_windows < self.world_size:
            raise ValueError("token file is too small for the requested world size")

    def batch(self, step: int, batch_size: int) -> torch.Tensor:
        rows = []
        # The large odd multiplier makes neighboring steps visit distant windows;
        # rank-striding prevents overlap at the same step.
        base = (self.seed * 1_000_003 + int(step) * 104_729) % self.n_windows
        for item in range(int(batch_size)):
            window = (base + self.rank + item * self.world_size) % self.n_windows
            start = window * self.sequence_length
            rows.append(np.asarray(self.tokens[start : start + self.sequence_length], dtype=np.int64))
        return torch.from_numpy(np.stack(rows, axis=0).copy()).long()


def discover_binary_files(root: str | Path) -> list[Path]:
    root = Path(root)
    files: list[Path] = []
    for directory, _subdirectories, names in os.walk(root, followlinks=True):
        for name in names:
            if name.endswith(".bin"):
                files.append(Path(directory) / name)
    files.sort(key=lambda path: str(path))
    if not files:
        raise ValueError(f"no .bin files found under {root}")
    return files


class ShardedBinaryTokenStream:
    """Deterministic rank-disjoint windows over a frozen list of uint32 files."""

    def __init__(
        self,
        paths: list[str | Path],
        sequence_length: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
        max_open_files: int = 8,
    ):
        self.paths = [Path(path) for path in paths]
        self.sequence_length = int(sequence_length)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_open_files = int(max_open_files)
        if not self.paths:
            raise ValueError("at least one token file is required")
        if self.sequence_length <= 0 or self.max_open_files <= 0:
            raise ValueError("sequence_length and max_open_files must be positive")
        windows_per_file = [
            path.stat().st_size // np.dtype(np.uint32).itemsize // self.sequence_length
            for path in self.paths
        ]
        if any(count <= 0 for count in windows_per_file):
            raise ValueError("every token file must contain at least one complete window")
        self.cumulative_windows = np.cumsum(windows_per_file, dtype=np.int64).tolist()
        self.total_windows = int(self.cumulative_windows[-1])
        if self.total_windows < self.world_size:
            raise ValueError("token files are too small for the requested world size")
        self.stride = 104_729
        while math.gcd(self.stride, self.total_windows) != 1:
            self.stride += 2
        self._open: OrderedDict[int, np.memmap] = OrderedDict()

    def _tokens(self, file_index: int) -> np.memmap:
        if file_index in self._open:
            self._open.move_to_end(file_index)
            return self._open[file_index]
        tokens = np.memmap(self.paths[file_index], dtype=np.uint32, mode="r")
        self._open[file_index] = tokens
        if len(self._open) > self.max_open_files:
            self._open.popitem(last=False)
        return tokens

    def _window(self, global_window: int) -> np.ndarray:
        file_index = bisect.bisect_right(self.cumulative_windows, int(global_window))
        previous = self.cumulative_windows[file_index - 1] if file_index else 0
        local_window = int(global_window) - int(previous)
        start = local_window * self.sequence_length
        tokens = self._tokens(file_index)
        return np.asarray(tokens[start : start + self.sequence_length], dtype=np.int64)

    def batch(self, step: int, batch_size: int) -> torch.Tensor:
        base = self.seed * 1_000_003
        rows = [
            self._window(
                (
                    base
                    + (
                        int(step) * self.world_size * int(batch_size)
                        + self.rank
                        + item * self.world_size
                    )
                    * self.stride
                )
                % self.total_windows
            )
            for item in range(int(batch_size))
        ]
        return torch.from_numpy(np.stack(rows, axis=0).copy()).long()


def save_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    next_step: int,
    last_fired: torch.Tensor,
    feature_used: torch.Tensor,
    metadata: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    payload = {
        "format": "a15_topk_sae_training_v1",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "next_step": int(next_step),
        "last_fired": last_fired.detach().cpu(),
        "feature_used": feature_used.detach().cpu().bool(),
        "metadata": dict(metadata),
    }
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    map_location: str | torch.device,
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("format") != "a15_topk_sae_training_v1":
        raise ValueError("unsupported training checkpoint format")
    model.load_state_dict(payload["model_state_dict"])
    model.to(map_location)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    return {
        "next_step": int(payload["next_step"]),
        "last_fired": payload["last_fired"].to(map_location),
        "feature_used": payload["feature_used"].to(map_location).bool(),
        "metadata": dict(payload["metadata"]),
    }
