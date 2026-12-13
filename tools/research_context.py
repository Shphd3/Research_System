#!/usr/bin/env python3
"""Locate live research records, their direct dependencies and repeated prose.

Read only first-party records. A match or a link is a lead for inspection,
never a conclusion, a priority, or approval to run anything.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import sys

from research_paths import ROOT, local_links, masked_prose

RECORD = re.compile(r"(?:.*_)?anchor(?:_cn)?\.md|(?:log|protocol|summary|detailed|execution_record)(?:_cn)?\.md", re.I)
SKIP = {".git", "archive", "archives", "backup", "snapshots", "figures", "assets", "runs", "checkpoints"}


def paths(root: Path, project: str | None = None):
    for main in sorted((root / "research").glob("*/main")):
        if project and main.parent.name != project:
            continue
        if main.is_symlink() or main.parent.is_symlink():
            continue
        for section in ("problem_anchors", "explore", "experiments"):
            base = main / section
            if not base.is_dir() or base.is_symlink():
                continue
            for folder, dirs, names in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith("."))
                for name in sorted(names):
                    path = Path(folder, name)
                    if RECORD.fullmatch(name) and not path.is_symlink():
                        yield path


def read(path):
    try:
        return path, path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        print(f"未读到 {path} ({exc})", file=sys.stderr)
        return path, None


def canonical(path, root):
    """Map a local code alias only when the real owner agrees."""
    if path.is_relative_to(root / "Projects"):
        parts = path.relative_to(root).parts
        if len(parts) >= 4 and parts[2] == "main":
            owner = root / "research" / Path(*parts[1:])
            if path.resolve() == owner:
                return owner
    return path


def related(documents, source, root):
    # Keep both directions. A question waiting for this result can link to it
    # without appearing anywhere in the result itself.
    for path, text in documents:
        if text is None or (path != source and "](" not in text):
            continue
        seen = set()
        for link, target, _ in local_links(text, path, root):
            target = canonical(target, root)
            if target == path or target in seen:
                continue
            if path != source and target != source:
                continue
            if not target.is_relative_to(root / "research") or target.suffix != ".md":
                continue
            seen.add(target)
            number = text.count("\n", 0, link.start()) + 1
            yield path, number, target


def search(documents, terms):
    words = tuple(dict.fromkeys(word.casefold() for word in terms if word.strip()))
    if not words:
        return
    for path, text in documents:
        if not text:
            continue
        # Rank real passages above mentions in paths or lists of links.
        lower = text.casefold()
        title = next((s for s in lower.splitlines() if s.startswith("# ")), "")
        title_hits = sum(w in title for w in words)
        hits = [w for w in words if w in lower]
        # A different phrasing in the source may omit one term. Never mix these
        # candidates silently into documents that match the whole query.
        if len(hits) < min(len(words), max(2, len(words)-1)):
            continue
        best = None
        for number, line in enumerate(text.splitlines(), 1):
            line = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", line).strip()
            matched = sum(w in line.casefold() for w in words)
            if not matched:
                continue
            mentions = sum(min(3, line.casefold().count(w)) for w in words)
            score = (matched, not line.startswith(("#", "|")), mentions, number)
            if best is None or score > best[0]:
                best = score, number, line
        if best:
            score, number, line = best
            # Keep excerpt and precise file/line even when links or headings are long.
            start = max(0, min(line.casefold().find(w) for w in words if w in line.casefold()) - 45)
            excerpt = ("…" if start else "") + line[start:start+155]
            if start + 155 < len(line):
                excerpt += "…"
            density = min(lower.count(w) for w in hits) / len(lower)
            yield (len(hits), score[0], title_hits, score[1], density), path, number, excerpt


def duplicates(documents):
    """Exact repeated body paragraphs only. Do not rewrite historical evidence."""
    found = defaultdict(dict)
    for path, text in documents:
        if not text:
            continue
        for part in re.finditer(r"(?ms)^\S.*?(?=\n[ \t]*\n|\Z)", masked_prose(text)):
            original = text[part.start():part.end()].strip()
            if len(original) < 35 or original.startswith(("#", "[", "|", ">", "![", "```", "~~~")):
                continue
            found[original].setdefault(path, text.count("\n", 0, part.start()) + 1)
    return [(p, loc) for p, loc in found.items() if len(loc) > 1]


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terms", nargs="*", help="同时出现的线索词，如 历史 路由")
    parser.add_argument("--source", type=Path, help="查看一份原记录的直接引用和被引用处")
    parser.add_argument("--project", help="只查指定项目，如 small-model-moe")
    parser.add_argument("--limit", type=int, default=8, help="检索结果条数")
    parser.add_argument("--duplicates", type=Path, nargs="+", help="检查所选文档的相同正文段落")
    args = parser.parse_args(argv)
    if sum(map(bool, [any(x.strip() for x in args.terms), args.source, args.duplicates])) != 1 or args.limit < 1:
        parser.error("选择检索词、--source 或 --duplicates 之一，条数须为正。")
    if args.duplicates:
        if not all(p.is_file() and p.suffix == ".md" for p in args.duplicates):
            parser.error("请传入存在的 Markdown 文件。")
        docs = [read(p.resolve()) for p in args.duplicates]
        if any(text is None for _, text in docs):
            return 1
        matches = duplicates(docs)
        for paragraph, locations in matches[:args.limit]:
            print(paragraph[:70])
            for path, line in locations.items():
                print(f"  {os.path.relpath(path, root)}:{line}")
        print(f"发现 {len(matches)} 段重复正文。请核对职责，保留冻结证据。")
        return 0
    files = list(paths(root, args.project))
    if not files:
        parser.error("未找到可读的研究项目。")
    with ThreadPoolExecutor(max_workers=8) as pool:
        documents = pool.map(read, files)
        if args.source:
            source = args.source.resolve()
            if source not in files:
                parser.error("请指定所选项目中的 Anchor、日志或实验记录。")
            print(f"原件 {source.relative_to(root)}")
            for path, number, target in related(documents, source, root):
                if path == source:
                    state = "" if target.is_file() else "（路径待核对）"
                    print(f"引用 L{number} → {target.relative_to(root)}{state}")
                else:
                    print(f"被引用 ← {path.relative_to(root)}:{number}")
        else:
            terms = list(dict.fromkeys(" ".join(args.terms).casefold().split()))
            matches = sorted(search(documents, terms), key=lambda item: item[0], reverse=True)
            exact = sum(score[0] == len(terms) for score, *_ in matches)
            for index, (_, path, line, excerpt) in enumerate(matches[:args.limit]):
                if index == exact:
                    print("以下材料少命中一个词，仅作延伸线索。")
                print(f"{path.relative_to(root)}:{line}\n  {excerpt}")
            print(f"全部词命中 {exact} 份，含延伸线索显示 {min(len(matches), args.limit)} 份。")
    print(f"范围为 {len(files)} 份问题、日志和实验记录。只定位线索，判断请回到原文。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
