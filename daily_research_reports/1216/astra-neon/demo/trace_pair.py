from __future__ import annotations

from collections.abc import Iterable, Mapping


def find_pairs(
    records: Iterable[Mapping[str, str]],
    session_id: str,
) -> list[tuple[str, str, str]]:
    """Return unique (task, codex, google) triples matching session_id in original order."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty, non-whitespace string")

    results: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    for record in records:
        codex = record["codex"]
        google = record["google"]
        if codex == session_id or google == session_id:
            triple = (record["task"], codex, google)
            if triple not in seen:
                seen.add(triple)
                results.append(triple)

    return results
