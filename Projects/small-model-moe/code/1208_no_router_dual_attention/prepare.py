"""Fit the frozen split basis from the manifested A0 1B weights."""

import argparse
from pathlib import Path

import torch

from dense_sae.checkpoint import _atomic_json_dump
from split_model import fit_bases
from state import load_verified
from train import A0, SOURCE, SOURCE_HASH
from moe_baseline.train import digest
import json

p = argparse.ArgumentParser()
p.add_argument("basis", type=Path)
args = p.parse_args()
torch.set_num_threads(4)
native = json.loads((A0 / "runs/formal/resolved_config.json").read_text())
checkpoint, _ = load_verified(SOURCE, 0, 1, native["contract_sha256"], SOURCE_HASH)
bases, energy = fit_bases(checkpoint["model"])
args.basis.parent.mkdir(parents=True, exist_ok=True)
torch.save(bases, args.basis)
_atomic_json_dump(dict(checkpoint=str(SOURCE), source_sha256=SOURCE_HASH,
                       basis_sha256=digest(args.basis), common_weight_energy=energy),
                  args.basis.with_suffix(".json"))
