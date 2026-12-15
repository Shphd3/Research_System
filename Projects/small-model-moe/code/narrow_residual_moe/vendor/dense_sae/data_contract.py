from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_manifest(
    manifest_path: str | Path,
    expected_sha256: str,
) -> tuple[Path, dict[str, Any], str]:
    path = Path(manifest_path).resolve(strict=True)
    observed_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed_sha256 != expected_sha256:
        raise ValueError(
            f"data manifest digest mismatch: {observed_sha256} != {expected_sha256}"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"data manifest must contain an object: {path}")
    if value.get("schema_version") != 1:
        raise ValueError("only frozen data-manifest schema_version=1 is supported")
    if value.get("dtype") != "uint32":
        raise ValueError("the frozen training view must contain uint32 tokens")
    return path, value, observed_sha256


def verify_frozen_training_view(
    *,
    data_dir: str | Path,
    manifest_path: str | Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Verify the exact immutable training view, not only its manifest file.

    The manifest produced by ``prepare_paired_data_view.py`` owns the relative
    paths, symlink targets, byte sizes, and held-out exclusion.  A config that
    points at the source corpus, a repointed symlink, or an extra shard must
    fail before model allocation.
    """

    path, manifest, observed_sha256 = _load_manifest(
        manifest_path,
        expected_sha256,
    )
    observed_root = Path(data_dir).resolve(strict=True)
    expected_root = (path.parent / "train").resolve(strict=True)
    if observed_root != expected_root:
        raise ValueError(
            f"DATA_DIR must be the frozen training view {expected_root}, got {observed_root}"
        )

    entries = manifest.get("training_files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("data manifest has no training_files inventory")
    if _canonical_digest(entries) != manifest.get("training_path_size_sha256"):
        raise ValueError("training_files inventory digest is inconsistent with the manifest")

    expected_by_relative: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("every training_files entry must be an object")
        relative = str(entry.get("relative_path", ""))
        if not relative or relative in expected_by_relative:
            raise ValueError(f"invalid or duplicate manifest relative_path: {relative!r}")
        expected_by_relative[relative] = entry

    observed_files = sorted(observed_root.rglob("*.bin"))
    observed_relatives = [str(file.relative_to(observed_root)) for file in observed_files]
    if set(observed_relatives) != set(expected_by_relative):
        missing = sorted(set(expected_by_relative) - set(observed_relatives))[:5]
        unexpected = sorted(set(observed_relatives) - set(expected_by_relative))[:5]
        raise ValueError(
            "frozen training view inventory mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )

    total_bytes = 0
    seen_targets: set[Path] = set()
    for file, relative in zip(observed_files, observed_relatives):
        if not file.is_symlink():
            raise ValueError(f"frozen training entry is not a symlink: {file}")
        target = file.resolve(strict=True)
        entry = expected_by_relative[relative]
        expected_target = Path(str(entry["source_path"])).resolve(strict=True)
        if target != expected_target:
            raise ValueError(
                f"training link target mismatch for {relative}: {target} != {expected_target}"
            )
        if target in seen_targets:
            raise ValueError(f"duplicate training target in frozen view: {target}")
        seen_targets.add(target)
        size_bytes = target.stat().st_size
        expected_size = int(entry["size_bytes"])
        if size_bytes != expected_size:
            raise ValueError(
                f"training shard size mismatch for {relative}: {size_bytes} != {expected_size}"
            )
        if size_bytes % 4 or int(entry.get("uint32_tokens", -1)) != size_bytes // 4:
            raise ValueError(f"invalid uint32 token count for training shard: {relative}")
        total_bytes += size_bytes

    if len(observed_files) != int(manifest.get("training_file_count", -1)):
        raise ValueError("training_file_count does not match the frozen view")
    if total_bytes != int(manifest.get("training_bytes", -1)):
        raise ValueError("training_bytes does not match the frozen view")
    if total_bytes // 4 != int(manifest.get("training_tokens", -1)):
        raise ValueError("training_tokens does not match the frozen view")

    validation = manifest.get("validation")
    if not isinstance(validation, dict):
        raise ValueError("data manifest has no held-out validation entry")
    validation_target = Path(str(validation["source_path"])).resolve(strict=True)
    if validation_target in seen_targets:
        raise ValueError("held-out validation shard leaks into the training view")

    return {
        "manifest_path": str(path),
        "manifest_sha256": observed_sha256,
        "data_dir": str(observed_root),
        "dtype": "uint32",
        "file_count": len(observed_files),
        "total_bytes": total_bytes,
        "total_tokens": total_bytes // 4,
        "training_path_size_sha256": manifest["training_path_size_sha256"],
        "validation_source_path": str(validation_target),
        "validation_relative_path": str(validation["relative_path"]),
    }


def verify_frozen_validation_view(
    *,
    data_dir: str | Path,
    manifest_path: str | Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Verify that evaluation reads only the manifest's held-out shard."""

    path, manifest, observed_sha256 = _load_manifest(
        manifest_path,
        expected_sha256,
    )
    observed_root = Path(data_dir).resolve(strict=True)
    expected_root = (path.parent / "validation").resolve(strict=True)
    if observed_root != expected_root:
        raise ValueError(
            f"validation DATA_DIR must be the frozen view {expected_root}, got {observed_root}"
        )
    files = sorted(observed_root.rglob("*.bin"))
    if len(files) != 1:
        raise ValueError(
            f"frozen validation view must contain exactly one .bin file, got {len(files)}"
        )
    validation = manifest.get("validation")
    if not isinstance(validation, dict):
        raise ValueError("data manifest has no held-out validation entry")
    file = files[0]
    if not file.is_symlink():
        raise ValueError(f"frozen validation entry is not a symlink: {file}")
    target = file.resolve(strict=True)
    expected_target = Path(str(validation["source_path"])).resolve(strict=True)
    if target != expected_target:
        raise ValueError(
            f"validation link target mismatch: {target} != {expected_target}"
        )
    size_bytes = target.stat().st_size
    if size_bytes != int(validation["size_bytes"]):
        raise ValueError("validation shard size differs from the frozen manifest")
    if size_bytes % 4 or int(validation.get("uint32_tokens", -1)) != size_bytes // 4:
        raise ValueError("validation shard has an invalid uint32 token count")
    return {
        "manifest_path": str(path),
        "manifest_sha256": observed_sha256,
        "data_dir": str(observed_root),
        "file_path": str(file),
        "source_path": str(target),
        "size_bytes": size_bytes,
        "uint32_tokens": size_bytes // 4,
    }
