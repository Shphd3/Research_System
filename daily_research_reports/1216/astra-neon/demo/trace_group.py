from __future__ import annotations

from collections.abc import Iterable, Mapping

from trace_pair import find_pairs


def group_tasks(
    records: Iterable[Mapping[str, str]],
    session_id: str,
) -> dict[str, list[str]]:
    """Group matched task IDs by Google session ID in first-seen order without duplicates."""
    grouped: dict[str, list[str]] = {}
    seen_by_google: dict[str, set[str]] = {}

    for task, _codex, google in find_pairs(records, session_id):
        tasks = grouped.setdefault(google, [])
        seen_tasks = seen_by_google.setdefault(google, set())
        if task not in seen_tasks:
            seen_tasks.add(task)
            tasks.append(task)

    return grouped
