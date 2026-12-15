#!/usr/bin/env python3
"""Hash the Round 1 model/dictionary payloads and read projection shapes offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct


SYSTEM_ROOT = Path(__file__).resolve().parents[4]
MODEL_IDS = (
    "model_qwen3_0p6b_base",
    "model_qwen3_0p6b_base_official_a5",
    "model_qwen35_2b_base",
)
DICTIONARY_IDS = (
    "sae_qwenscope_qwen35_2b_base_top50",
    "crosscoder_qwen3_14layer_16384_bf16_a18_formal_14layer_batchtopk_a22_999997440_20261013",
    "sae_qwen3_0p6b_e16_layer27_final_1b",
)
CONFIG_NAMES = ("config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")
ATTENTION_TENSOR = re.compile(
    r"\.layers\.(\d+)\.(?:self_attn|linear_attn)\..*\.weight$"
)


def build_inventory(catalog):
    inventory = []
    for asset_id in MODEL_IDS:
        root = Path(catalog[asset_id]["locations"][0]["path"])
        inventory.extend((asset_id, root / name) for name in CONFIG_NAMES)
        index_files = sorted(root.glob("*.safetensors.index.json"))
        weights = sorted(root.glob("*.safetensors"))
        if not weights:
            raise FileNotFoundError(f"No safetensors at {root}")
        inventory.extend((asset_id, path) for path in index_files + weights)
    scope_id = DICTIONARY_IDS[0]
    root = Path(catalog[scope_id]["locations"][0]["path"])
    inventory.append((scope_id, root / "config.json"))
    inventory.extend((scope_id, root / f"layer{layer}.sae.pt") for layer in range(24))
    for asset_id in DICTIONARY_IDS[1:]:
        path = Path(catalog[asset_id]["locations"][0]["path"])
        inventory.append((asset_id, path))
        if "crosscoder" in asset_id:
            inventory.append((asset_id, path.parent / "normalization.json"))
    return inventory


def inspect_file(item):
    asset, path = item
    row = {"asset_id": asset, "path": str(path)}
    try:
        row["resolved_path"] = str(path.resolve(strict=True))
        with path.open("rb") as stream:
            size = path.stat().st_size
            digest = hashlib.sha256()
            bytes_read = 0
            for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(chunk)
                bytes_read += len(chunk)
            if bytes_read != size:
                raise OSError(f"Expected {size} bytes, read {bytes_read}")
            row.update(bytes=size, sha256=digest.hexdigest())
            if path.suffix == ".safetensors":
                stream.seek(0)
                length = struct.unpack("<Q", stream.read(8))[0]
                if length > min(100_000_000, size - 8):
                    raise ValueError("Invalid safetensors header length")
                header = json.loads(stream.read(length))
                row["attention_tensors"] = {
                    name: {"dtype": value["dtype"], "shape": value["shape"]}
                    for name, value in header.items()
                    if ATTENTION_TENSOR.search(name)
                }
    except (OSError, ValueError, struct.error) as error:
        row["error"] = str(error)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source = SYSTEM_ROOT / "assets/catalog.json"
    catalog = {entry["id"]: entry for entry in json.loads(source.read_text())["assets"]}
    files = build_inventory(catalog)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(inspect_file, files))
    record = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "asset_catalog": str(source),
        "files": results,
    }
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    errors = sum("error" in row for row in results)
    print(f"{len(results) - errors}/{len(results)} files hashed. Evidence: {args.output}")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
