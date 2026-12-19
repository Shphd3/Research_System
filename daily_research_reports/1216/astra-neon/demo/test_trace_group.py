from __future__ import annotations

import unittest
from collections.abc import Iterator

from trace_group import group_tasks


class TestGroupTasks(unittest.TestCase):
    def test_one_to_many_codex_dispatches(self) -> None:
        records = [
            {"task": "TASK-1", "codex": "codex-a", "google": "google-1"},
            {"task": "TASK-2", "codex": "codex-a", "google": "google-2"},
            {"task": "TASK-3", "codex": "codex-a", "google": "google-1"},
            {"task": "TASK-4", "codex": "codex-b", "google": "google-3"},
        ]

        result = group_tasks(records, "codex-a")

        self.assertEqual(result, {"google-1": ["TASK-1", "TASK-3"], "google-2": ["TASK-2"]})
        self.assertEqual(list(result.keys()), ["google-1", "google-2"])

    def test_many_to_one_google_session(self) -> None:
        records = [
            {"task": "TASK-10", "codex": "codex-1", "google": "google-shared"},
            {"task": "TASK-20", "codex": "codex-2", "google": "google-shared"},
            {"task": "TASK-30", "codex": "codex-3", "google": "google-shared"},
            {"task": "TASK-40", "codex": "codex-2", "google": "google-other"},
        ]

        result = group_tasks(records, "google-shared")

        self.assertEqual(result, {"google-shared": ["TASK-10", "TASK-20", "TASK-30"]})

    def test_deduplicates_tasks_per_google_preserving_order(self) -> None:
        records = [
            {"task": "TASK-1", "codex": "codex-1", "google": "google-1"},
            {"task": "TASK-2", "codex": "codex-2", "google": "google-1"},
            {"task": "TASK-1", "codex": "codex-1", "google": "google-1"},
            {"task": "TASK-1", "codex": "codex-3", "google": "google-1"},
            {"task": "TASK-3", "codex": "codex-2", "google": "google-1"},
        ]

        self.assertEqual(
            group_tasks(records, "google-1"),
            {"google-1": ["TASK-1", "TASK-2", "TASK-3"]},
        )

    def test_same_task_kept_separately_across_different_google_sessions(self) -> None:
        records = [
            {"task": "TASK-1", "codex": "codex-a", "google": "google-1"},
            {"task": "TASK-1", "codex": "codex-a", "google": "google-2"},
            {"task": "TASK-1", "codex": "codex-a", "google": "google-1"},
        ]

        self.assertEqual(
            group_tasks(records, "codex-a"),
            {"google-1": ["TASK-1"], "google-2": ["TASK-1"]},
        )

    def test_single_pass_iterator(self) -> None:
        def record_stream() -> Iterator[dict[str, str]]:
            yield {"task": "TASK-1", "codex": "codex-x", "google": "google-a"}
            yield {"task": "TASK-2", "codex": "codex-x", "google": "google-b"}
            yield {"task": "TASK-3", "codex": "codex-x", "google": "google-a"}

        stream = record_stream()
        result = group_tasks(stream, "codex-x")

        self.assertEqual(result, {"google-a": ["TASK-1", "TASK-3"], "google-b": ["TASK-2"]})
        self.assertEqual(list(stream), [])

    def test_blank_session_id_raises_value_error(self) -> None:
        records = [{"task": "TASK-1", "codex": "codex-a", "google": "google-1"}]

        for blank in ("", " ", "   ", "\t\n"):
            with self.subTest(session_id=blank):
                with self.assertRaises(ValueError):
                    group_tasks(records, blank)

    def test_miss_case_sensitive_and_exact_match(self) -> None:
        records = [{"task": "TASK-1", "codex": "Codex-A", "google": "Google-1"}]

        self.assertEqual(group_tasks(records, "codex-a"), {})
        self.assertEqual(group_tasks(records, "Codex-"), {})
        self.assertEqual(group_tasks(records, "google-1"), {})
        self.assertEqual(group_tasks(records, "missing"), {})


if __name__ == "__main__":
    unittest.main()
