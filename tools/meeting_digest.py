#!/usr/bin/env python3
"""Draft a meeting brief from exploration logs. Output is pending researcher confirmation."""
from __future__ import annotations

import argparse
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from build_reading_bundle import reading_copy
from research_paths import link_path, masked_prose

ENTRY = re.compile(r"^#{2,3}[ \t]+(?:预登记[ \t]+)?(?P<day>"
                   r"\d{4}-\d\d-\d\d(?:T\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?)?"
                   r"|\d{1,2}[ \t]*月[ \t]*\d{1,2}[ \t]*日|\d{4}(?![\d-]))(?P<title>[^\n]*)$", re.M)
FIELD = re.compile(r"^(?:- )?([^:：\n]{1,18})[:：][ \t]*(.*)$")
BOLD_FIELD = re.compile(r"^\*\*([^*\n]+?)[。:：]?\*\*[:：]?[ \t]*(.+)$")
FIELD_NAMES = {
    "Hypothesis": "假设", "Prediction": "跑前预测", "Result": "结果", "Decision": "下一步",
    "留出结果": "结果", "只读结果": "结果", "运行前预测": "跑前预测",
    "Takeaway": "认识更新", "今日认识更新": "认识更新",
}


def month_day(raw: str) -> str:
    if "月" in raw:
        month, day = map(int, re.findall(r"\d+", raw))
        return date(2000, month, day).strftime("%m%d")
    if len(raw) == 4:
        return date(2000, int(raw[:2]), int(raw[2:])).strftime("%m%d")
    stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if stamp.tzinfo:
        stamp = stamp.astimezone(timezone(timedelta(hours=8)))
    return stamp.strftime("%m%d")


def excerpt(body: str) -> str:
    """Give a short lead back to unstructured evidence, without interpreting it."""
    lines = [re.sub(r"\s+", " ", s.strip()) for s in body.splitlines()
             if s.strip() and not s.startswith(("#", "[", "!", "|"))]
    if not lines:
        return "请核对原始段落"
    # Give a failed baseline or unreplicated result priority over startup messages.
    def score(line):
        return (bool(re.search(r"未达|未过|未建立|未复现|未通过|无法区分|失败", line)),
                bool(re.search(r"增损|通过|下降|达标|增长|区间|验收", line)),
                bool(re.search(r"\d[.%]", line)))
    value = max(reversed(lines), key=score)
    value = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", value)
    return value[:160] + ("…" if len(value) > 160 else "")


def report_path(path: Path, output_dir: Path | None) -> str:
    resolved = path.resolve()
    value = os.path.relpath(resolved, output_dir) if output_dir is not None else str(resolved)
    return quote(value, safe='/')


def entries(log: Path, output_dir: Path | None = None):
    def evidence_target(target: str) -> str:
        if target.startswith('#'):
            return f'<{report_path(log, output_dir)}{target}>'
        path, suffix = link_path(target, log)
        return target if path is None else f'<{report_path(path, output_dir)}{suffix}>'

    text = reading_copy(log.read_text(encoding='utf-8'), evidence_target)
    visible = masked_prose(text)
    heads = []
    for h in ENTRY.finditer(visible):
        try:
            heads.append((h, month_day(h["day"])))
        except ValueError:
            continue  # A year alone is not an MMDD.
    if not heads:
        # A directory date is only a clue. It cannot date individual observations.
        folder = re.match(r"(\d{4})_", log.parent.name)
        if folder:
            try:
                day = month_day(folder[1])
            except ValueError:
                return
            yield day, "仅目录日期，逐条时间待核对", {"摘录": excerpt(visible)}, []
        return
    for i, (h, day) in enumerate(heads):
        stop = heads[i+1][0].start() if i+1 < len(heads) else len(text)
        body = text[h.end():stop]
        plain = visible[h.end():stop]
        fields, updates = {}, []
        for line, unmasked in zip(body.splitlines(), plain.splitlines()):
            if not unmasked.strip():
                continue
            match = FIELD.match(line) or BOLD_FIELD.match(line)
            if not match:
                continue
            label, value = match[1].strip(), match[2].strip()
            label = FIELD_NAMES.get(label, label)
            if not value:
                continue
            if label == "认识更新":
                updates.append(value)
            elif label in {"问题", "线索", "推导", "假设", "先验→模型→计算", "跑前预测", "判据",
                           "竞争解释", "结果", "研究者决定", "下一步", "AI 建议", "链条位置"}:
                fields[label] = " / ".join(filter(None, [fields.get(label), value]))
        if not fields and not updates:
            fields["摘录"] = excerpt(plain)
        title = text[h.start("title"):h.end("title")].strip()
        yield day, title, fields, updates


def build(root: Path, since: str, until: str, output_dir: Path | None = None) -> str:
    out = ['# 组会简报草稿（待研究者确认）', '',
           f'来源：`{root}` 下的探索日志，日期 {since}–{until}。本稿只汇总日志原文，不生成科学结论。', '']
    concl, hyp, analysis, review, pure = [], [], [], {}, 0
    review_count = 0
    total = 0
    topics = []
    for log in sorted(root.rglob('log.md')):
        source = f'[{log.parent.name}](<{report_path(log, output_dir)}>)'
        topic_added = False
        for day, title, f, ups in entries(log, output_dir):
            include = since <= day <= until if since <= until else day >= since or day <= until
            if not include:
                continue
            if not topic_added:
                with log.open(encoding="utf-8") as stream:
                    question = next((s[2:].strip() for s in stream if s.startswith("# ")), log.parent.name)
                topics.append(f'- {question}（{source}）')
                topic_added = True
            total += 1
            pure += '纯理解' in f.get('链条位置', '')
            for u in ups:
                concl.append(f'- {u}（{source} {day}）')
            if f.get("摘录"):
                review_count += 1
                review.setdefault((source, day), []).append((title, f["摘录"]))
                continue
            reasoning = [f"{key} {f[key]}" for key in
                         ("问题", "线索", "推导", "假设", "竞争解释", "先验→模型→计算", "跑前预测", "判据") if f.get(key)]
            if reasoning:
                hyp.append(f"- {source} {day} {title}　" + " / ".join(reasoning))
            details = [f"{key} {f[key]}" for key in
                       ("结果", "下一步", "AI 建议", "研究者决定", "链条位置") if f.get(key)]
            if details:
                analysis.append(f"- {source} {day} {title}　" + " / ".join(details))
    excerpts = []
    for (source, day), rows in review.items():
        excerpt_text = excerpt("\n".join(row[1] for row in rows))
        label = next((t for t, s in rows if s == excerpt_text), "")
        excerpts.append(f"- {source} {day} · {len(rows)} 段待核对 {label}　{excerpt_text}")
    for heading, items in (("问题出处", topics), ("认识更新", concl), ("问题、线索与推导", hyp),
                           ("实测与下一步", analysis), ("待核对的原文摘录（每题每天示一段）", excerpts)):
        if items:
            out += [f"## {heading}", "", *items, ""]
    out += [f"统计：{total} 条记录，其中 {review_count} 条需回看原文，纯理解 {pure} 条。",
            "未提取到字段不代表没有结果。未单独标日期的子段落请回原日志核实。", ""]
    return '\n'.join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('explore_root', type=Path)
    p.add_argument('--since', required=True, help='MMDD inclusive')
    p.add_argument('--until', default='1231', help='MMDD inclusive')
    p.add_argument('--output', type=Path)
    a = p.parse_args(argv)
    if not a.explore_root.is_dir():
        p.error("未找到探索日志目录")
    try:
        if any(not re.fullmatch(r"\d{4}", value) or month_day(value) != value for value in (a.since, a.until)):
            raise ValueError
    except ValueError:
        p.error("日期需要有效的 MMDD")
    text = build(a.explore_root, a.since, a.until, a.output.parent if a.output else None)
    if a.output:
        a.output.write_text(text, encoding='utf-8')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
