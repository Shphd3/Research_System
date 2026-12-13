"""Regression tests for real document relationships, never for scientific acceptance."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_context import duplicates, paths, read, related, search


class ResearchContextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.a = self.root / "research/a/main/problem_anchors/H05/anchor_cn.md"
        self.s = self.root / "research/b/main/experiments/E01/summary.md"
        self.log = self.root / "research/b/main/explore/1211_test/log.md"
        for file in (self.a, self.s, self.log):
            file.parent.mkdir(parents=True, exist_ok=True)
        self.a.write_text("# 路由\n[三组](../../../../b/main/experiments/E01/summary.md#结果)\n")
        self.s.write_text("# 历史路由\n\n两个训练种子的比较。\n[日志](../../explore/1211_test/log.md)\n")
        self.log.write_text("```txt\n[样例](../../experiments/E01/summary.md)\n```\n")
        self.docs = [read(p) for p in paths(self.root)]

    def test_forward_and_reverse_across_projects(self):
        self.assertCountEqual(list(related(self.docs, self.s, self.root)),
                              [(self.a, 2, self.s), (self.s, 4, self.log)])
        self.assertEqual(list(paths(self.root, "a")), [self.a])

    def test_query_ranks_same_line_and_returns_exact_line_number(self):
        docs = self.docs + [(self.log, "训练历史\n路由门控")]
        matches = sorted(search(docs, ["历史", "路由"]), reverse=True)
        self.assertEqual(matches[0][1:3], (self.s, 1))
        self.assertEqual(list(search(self.docs, ["missing"])), [])

    def test_related_phrasing_is_separate_from_all_terms(self):
        docs = [(self.a, "上轮语境改变路由吗"), (self.s, "语境路由"), (self.log, "语境")]
        found = sorted(search(docs, ["上轮", "语境", "路由"]), reverse=True)
        self.assertEqual([(hit[0][0], hit[1]) for hit in found], [(3, self.a), (2, self.s)])

    def test_no_external_symlink_walk(self):
        (self.s.parent / "protocol.md").symlink_to(self.a)
        (self.s.parent / "nested").symlink_to(self.a.parent, target_is_directory=True)
        self.assertCountEqual(list(paths(self.root)), [self.a, self.s, self.log])

    def test_exact_repeats_preserve_lineage_and_exclude_example_code(self):
        paragraph = "A frozen comparison with the same unmodified evidence and scope."
        docs = [(self.a, "# H05\n\n" + paragraph), (self.s, paragraph),
                (self.log, "```text\n" + paragraph + "\n```")]
        self.assertEqual(duplicates(docs), [(paragraph, {self.a: 3, self.s: 1})])
        self.assertEqual(duplicates(docs[:1]), [])


if __name__ == "__main__":
    unittest.main()
