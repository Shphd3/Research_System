from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


TOKENIZER_ARTIFACT_NAMES = (
    "added_tokens.json",
    "chat_template.jinja",
    "config.json",
    "merges.txt",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.model",
    "vocab.txt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def fingerprint_tokenizer(
    tokenizer_name_or_path: str,
    *,
    require_local: bool,
) -> dict[str, Any]:
    """Fingerprint tokenizer-defining files without hashing model weights."""

    tokenizer_path = Path(tokenizer_name_or_path)
    if not tokenizer_path.exists():
        if require_local:
            raise FileNotFoundError(
                "production tokenizer_name_or_path must be a mounted local directory: "
                f"{tokenizer_name_or_path}"
            )
        return {
            "schema_version": 1,
            "kind": "identifier",
            "identifier": tokenizer_name_or_path,
        }
    if not tokenizer_path.is_dir():
        raise ValueError(
            "tokenizer_name_or_path must resolve to a directory when it is local: "
            f"{tokenizer_path}"
        )

    resolved = tokenizer_path.resolve(strict=True)
    files: list[dict[str, Any]] = []
    for name in TOKENIZER_ARTIFACT_NAMES:
        artifact = resolved / name
        if artifact.is_file():
            files.append(
                {
                    "path": name,
                    "size_bytes": artifact.stat().st_size,
                    "sha256": _sha256(artifact),
                }
            )
    if not files:
        raise ValueError(
            f"no recognized tokenizer artifacts found under {resolved}"
        )
    return {
        "schema_version": 1,
        "kind": "local_directory",
        "path": str(resolved),
        "candidate_names": list(TOKENIZER_ARTIFACT_NAMES),
        "files": files,
        "files_sha256": _canonical_digest(files),
    }
