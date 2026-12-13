import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meeting_digest import build  # noqa: E402

LOG = """# 1109_demo：示例

## 1109 10:00　第一步

- 假设：噪声主导
- 先验→模型→计算：梯度=信号+零均值噪声 → E[ΔL]二阶项 tr(HΣ)/n → 一步 SGD 扫 η、n
- 跑前预测：A → 做 H2；B → 停
- 结果：斜率 2.0
- 研究者决定：Unknown
- 链条位置：机制

今日认识更新：噪声项主导一步更新

## 1201 10:00　范围外

- 假设：不应出现
- 链条位置：纯理解
"""


class DigestTests(unittest.TestCase):
    def test_real_log_subheadings_and_paired_results(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'feature_grouping' / 'log.md'
            log.parent.mkdir()
            log.write_text('# Feature grouping\n## 1129 Archive\n今日认识更新：先验\n'
                           '### 11 月 29 日 · 校准\n**今日认识更新。** 校准结束\n'
                           '### 1130 · 交接\n**只读结果。** 冻结时比较两组损失\n'
                           '**今日认识更新。** 续训结果待测\n', encoding='utf-8')
            latest = build(Path(d), '1130', '1130')
            self.assertIn('冻结时比较两组损失', latest)
            self.assertIn('续训结果待测', latest)
            self.assertNotIn('校准结束', latest)
            earlier = build(Path(d), '1129', '1129')
            self.assertIn('2 条记录', earlier)
            self.assertIn('校准结束', earlier)

    def test_new_log_template_links_to_the_original_record(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            log = root/'runs'/'1130_sample'/'log.md'
            log.parent.mkdir(parents=True)
            log.write_text('# Can shared experts transfer?\n\n## 1130 Pilot\n'
                           '- Hypothesis: Rare updates transfer\n- Prediction: Beat load-matched shuffle\n'
                           '- Result: Interval overlaps zero\n- Decision: Repeat on held-out texts\n'
                           'Takeaway: Transfer remains open. [data](scores.csv)\n', encoding='utf-8')
            output = root/'reports'
            text = build(root/'runs', '1130', '1130', output)
            for value in ['Can shared experts transfer?', 'Beat load-matched shuffle',
                          'Interval overlaps zero', 'Transfer remains open', 'Repeat on held-out texts']:
                self.assertIn(value, text)
            self.assertIn('(<../runs/1130_sample/log.md>)', text)
            self.assertIn('[data](<../runs/1130_sample/scores.csv>)', text)

    def test_iso_titles_legacy_prose_and_no_false_negative(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / '1211_run' / 'log.md'
            log.parent.mkdir()
            log.write_text('# 检索\n## 2026-12-11｜门槛\n缓存完成。\n\n'
                           '公共训练 Top-1 28.71%，未建立共同起点。\n'
                           '## 2026-12-12 · 后续\n- 结果：窗口外\n', encoding='utf-8')
            text = build(Path(d), '1211', '1211')
            self.assertIn('28.71%', text)
            self.assertIn('待核对', text)
            self.assertNotIn('窗口外', text)
            self.assertNotIn('- 无', text)

    def test_template_and_explicit_timezone_preserve_attribution(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'day' / 'child' / 'log.md'
            log.parent.mkdir(parents=True)
            log.write_text('# 路由\n## 预登记 2026-12-10T17:47:14+00:00\n'
                           '- 问题：换历史有用吗\n- 线索：早期冻结\n- 推导：分数间隔\n'
                           '- 判据：差异不足则暂缓\n## 2026-12-11 · 实测\n'
                           '- 结果：两个种子\n- 认识更新：仅限制增量\n'
                           '- Decision: AI 建议先查投影\n'
                           '```text\n## 2026-12-11\n- 结果：代码中的例子\n```\n', encoding='utf-8')
            text = build(Path(d), '1211', '1211')
            for value in ('换历史有用吗', '早期冻结', '分数间隔', '差异不足则暂缓',
                          '两个种子', '仅限制增量', 'AI 建议先查投影', '2 条记录'):
                self.assertIn(value, text)
            self.assertNotIn('研究者决定', text)
            self.assertNotIn('代码中的例子', text)
            self.assertNotIn('分数间隔', build(Path(d), '1210', '1210'))

    def test_directory_only_is_qualified(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / '1204_run' / 'log.md'
            log.parent.mkdir()
            log.write_text('# Run\n\n未达标，仍待诊断。', encoding='utf-8')
            self.assertIn('仅目录日期', build(Path(d), '1204', '1204'))

    def test_window_and_fields(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / '1109_demo').mkdir()
            (Path(d) / '1109_demo' / 'log.md').write_text(LOG, encoding='utf-8')
            text = build(Path(d), '1109', '1110')
            self.assertIn('待研究者确认', text)
            self.assertIn('噪声项主导一步更新', text)
            self.assertIn('斜率 2.0', text)
            self.assertIn('tr(HΣ)/n', text)
            self.assertNotIn('不应出现', text)
            self.assertIn('1 条记录', text)


if __name__ == '__main__':
    unittest.main()
