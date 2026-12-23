"""Select natural adjacent cue/answer pairs and swap whole cues in B."""
from collections import Counter, defaultdict
from itertools import accumulate, combinations, pairwise
import re

import numpy as np

from e113_pairs import (ARM_SEED, SELECT_SEED, SPANS, Group, Hit, Lexicon,
                        _grams, _group_keys, _prefix, arm_contexts, select_groups)


WORD = re.compile(rb'(?<![a-zA-Z0-9_])[a-zA-Z]+(?![a-zA-Z0-9_])')
WIDTH, MAX_CUE_BPE = 96, 4


def _pieces(row, lexicon):
    return [lexicon.pieces[token] for token in row]


def occurrences(row, lexicon, width):
    """Yield ((canonical cue, target ID), target position, cue start)."""
    pieces = _pieces(row, lexicon)
    text = b''.join(pieces)
    offsets = tuple(accumulate(map(len, pieces), initial=0))
    starts = {offsets[pos] + 1: pos for pos, piece in enumerate(pieces) if piece.startswith(b' ')}
    seen, previous = set(), None
    for match in WORD.finditer(text):
        raw = match[0]
        word = raw.lower()
        pos = starts.get(match.start())
        if (previous is not None and pos is not None and width <= pos < len(row) - 1
                and word not in seen and previous[2] and raw == word and len(raw) >= 3):
            cue, cue_span, _ = previous
            cue_pos = starts.get(cue_span.start())
            y = int(row[pos])
            if (cue_pos is not None and 1 <= pos - cue_pos <= MAX_CUE_BPE
                    and cue_span[0] == cue and len(cue) >= 3 and cue != word
                    and text[cue_span.end():match.start()] == b' '
                    and offsets[pos] == cue_span.end() and offsets[pos + 1] == match.end()
                    and lexicon.eligible[y] and lexicon.follow[row[pos + 1]]
                    and not np.any(row[:pos] == y)):
                yield (cue, y), pos, cue_pos
        previous = word, match, word not in seen
        seen.add(word)


def witnesses(rows, a_span, b_span, lexicon, width):
    """Keep the first A site and the first compatible B site for each key."""
    first, joined, audit = {}, {}, Counter()
    for row_id in range(*a_span):
        for key, pos, cue in occurrences(rows[row_id], lexicon, width):
            audit['a_sites'] += 1
            first.setdefault(key, Hit(row_id, pos, cue))
    for row_id in range(*b_span):
        row = rows[row_id]
        for key, pos, cue in occurrences(row, lexicon, width):
            audit['b_sites'] += 1
            if key not in first or key in joined:
                continue
            audit['b_for_open_keys'] += 1
            a = first[key]
            a_row = rows[a.row]
            if a_row[a.cue - 1] == row[cue - 1]:
                continue
            if not np.array_equal(a_row[a.cue:a.target], row[cue:pos]):
                continue
            b = Hit(row_id, pos, cue)
            if not _grams(_prefix(rows, a, width)).isdisjoint(_grams(_prefix(rows, b, width))):
                continue
            joined[key] = a, b
    return joined, dict(audit, a_documents=a_span[1] - a_span[0], b_documents=b_span[1] - b_span[0],
                        a_keys=len(first), witness_keys=len(joined))


def exposure(rows, lexicon, keys):
    """Count each queried lexical pair once per document in each exposure channel."""
    queries = defaultdict(set)
    words_for_y = {}
    for cue, y in keys:
        word = lexicon.pieces[y][1:]
        words_for_y[word] = y
        queries[word].add(cue)
    wanted = set(words_for_y) | {cue for cues in queries.values() for cue in cues}
    adjacent, together, documents = Counter(), Counter(), Counter()
    for row in rows:
        text = b''.join(_pieces(row, lexicon)).lower()
        words = [(match[0], match.start(), match.end()) for match in WORD.finditer(text)]
        present = {word for word, _, _ in words}
        documents.update(present & wanted)
        together.update((cue, words_for_y[word]) for word in present & words_for_y.keys()
                        for cue in present.intersection(queries[word]))
        adjacent.update({(cue, words_for_y[word])
                         for (cue, _, end), (word, start, _) in pairwise(words)
                         if word in queries and cue in queries[word] and text[end:start].isspace()})
    return dict(adjacent=adjacent, together=together, documents=documents)


def _visible_words(rows, hit, lexicon, width):
    pieces = _pieces(rows[hit.row], lexicon)
    lo = sum(map(len, pieces[:hit.target - width]))
    hi = sum(map(len, pieces[:hit.target]))
    return {match[0].lower() for match in WORD.finditer(b''.join(pieces))
            if lo <= match.start() and match.end() <= hi}


def candidate_groups(rows, index, lexicon, joined, parent, continuation, width):
    by_y, audit = defaultdict(dict), Counter()
    for (cue, y), sites in joined.items():
        key = cue, y
        if parent['adjacent'][key] <= 3:
            audit['parent_eligible_keys'] += 1
            if continuation['adjacent'][key] == 0:
                by_y[y][cue] = sites
                audit['continuation_eligible_keys'] += 1
    candidates = []
    for y, cues in sorted(by_y.items()):
        panels = {}
        for c0, c1 in combinations(sorted(cues), 2):
            audit['combinations'] += 1
            a0, b0 = cues[c0]
            a1, b1 = cues[c1]
            if a0.target - a0.cue != a1.target - a1.cue:
                continue
            audit['width_matched'] += 1
            count = parent['adjacent'][c0, y]
            if count != parent['adjacent'][c1, y]:
                continue
            audit['exposure_matched'] += 1
            low, high = sorted((parent['documents'][c0], parent['documents'][c1]))
            if high + 1 > 3 * (low + 1):
                continue
            audit['frequency_matched'] += 1
            sites = a0, b0, a1, b1
            keys = _group_keys(rows, index, sites)
            if len(set(keys)) != len(keys):
                continue
            audit['documents_distinct'] += 1
            for hit in sites:
                if hit not in panels:
                    panels[hit] = (_grams(_prefix(rows, hit, width)), _visible_words(rows, hit, lexicon, width))
            if any(other in panels[hit][1] for hit, other in zip(sites, (c1, c1, c0, c0), strict=True)):
                continue
            audit['other_cue_absent'] += 1
            if any(not panels[left][0].isdisjoint(panels[right][0]) for left, right in combinations(sites, 2)):
                continue
            candidates.append(Group(y, (c0, c1), (a0, a1), (b0, b1), count))
            break
    return candidates, dict(audit, eligible_targets=len(by_y), candidate_targets=len(candidates))


def export(groups, rows, lexicon, parent, continuation, width, *, panel=False):
    """Source axes are [group, split A/B, cue context 0/1]."""
    n = len(groups)
    y = np.asarray([group.y for group in groups], dtype=np.int64)
    cues = np.asarray([group.cues for group in groups], dtype='S').reshape(n, 2)
    sites = np.asarray([(group.a, group.b) for group in groups], dtype=np.int64).reshape(n, 2, 2, 3)
    source, target, cue = (sites[..., i] for i in range(3))
    starts = target - width
    widths = target[:, 0] - cue[:, 0]
    bpe = np.full((n, 2, MAX_CUE_BPE), -1, dtype=np.int64)
    last = np.empty((n, 2), dtype=np.int64)
    for i, group in enumerate(groups):
        for j, hit in enumerate(group.a):
            tokens = rows[hit.row, hit.cue:hit.target]
            bpe[i, j, :len(tokens)] = tokens
            last[i, j] = tokens[-1]
    result = dict(y=y, y_group=lexicon.groups[y], cues=cues, cue_bpe=bpe, cue_bpe_width=widths,
                  cue_last_bpe=last, cue_last_bpe_equal=last[:, 0] == last[:, 1], source_row=source,
                  target_pos=target, cue_pos=cue, prefix_start=starts, cue_offset=cue - starts)
    for scope, counts in (('parent', parent), ('continuation', continuation)):
        for channel in ('adjacent', 'together'):
            result[f'{scope}_{channel}_docs'] = np.asarray(
                [[counts[channel][c, group.y] for c in group.cues] for group in groups], dtype=np.int32).reshape(n, 2)
        result[f'{scope}_cue_docs'] = np.asarray(
            [[counts['documents'][c] for c in group.cues] for group in groups], dtype=np.int32).reshape(n, 2)
        result[f'{scope}_y_docs'] = np.asarray(
            [counts['documents'][lexicon.pieces[group.y][1:]] for group in groups], dtype=np.int32)
    if panel:
        prefixes = rows[source[..., None], starts[..., None] + np.arange(width)]
        b_cross = prefixes[:, 1].copy()
        for i, size in enumerate(widths[:, 0]):
            b_cross[i, :, -size:] = bpe[i, ::-1, :size]
        result.update(prefixes=prefixes, b_cross=b_cross, b_cross_offset=result['cue_offset'][:, 1].copy(),
                      arm_context=arm_contexts(n))
    return result


def _last_bpe_counts(table):
    equal = table['cue_last_bpe_equal']
    n = len(equal)
    return dict(same=int(equal.sum()), groups=n, fraction=float(equal.mean()) if n else None)


def build(tokenizer, groups, parent_rows, rows, index, *, spans=SPANS, width=WIDTH, limit=256):
    """Return selected arrays, all eligible target groups, and denominators.

    Cue BPE is padded with -1. Width gives the valid length. B_cross changes
    only the final cue span in B. The answer and original A/B stay fixed.
    """
    assert width > MAX_CUE_BPE
    a_span, b_span, c_span = spans
    lexicon = Lexicon(tokenizer, groups)
    joined, join_audit = witnesses(rows, a_span, b_span, lexicon, width)
    c_rows = rows[slice(*c_span)]
    parent = exposure(parent_rows, lexicon, joined)
    continuation = exposure(c_rows, lexicon, joined)
    candidates, match_audit = candidate_groups(rows, index, lexicon, joined, parent, continuation, width)
    selected, selection = select_groups(candidates, rows, index, limit=limit)
    panel = export(selected, rows, lexicon, parent, continuation, width, panel=True)
    evidence = export(candidates, rows, lexicon, parent, continuation, width)
    audit = dict(parent_documents=len(parent_rows), continuation_documents=len(c_rows), join=join_audit,
                 match=match_audit, selection=selection, selection_seed=SELECT_SEED, arm_seed=ARM_SEED,
                 last_bpe_equal=dict(selected=_last_bpe_counts(panel), candidates=_last_bpe_counts(evidence)))
    return panel, evidence, audit
