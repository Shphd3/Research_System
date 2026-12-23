"""Find controlled, naturally occurring cross-document cue/answer pairs."""
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate, combinations
import re
from typing import NamedTuple

import numpy as np


SPANS = ((330000, 380000), (380000, 430000), (430000, 495536))
SELECT_SEED, ARM_SEED = 1132026, 1132027
WORD = re.compile(rb'(?<![a-z0-9_])[a-z]{3,}(?![a-z0-9_])')
PIECE = re.compile(rb' ([a-z]{3,})')
BOUNDARY = b' \t\n\r\v\f.,!?:;()[]\"{}'


class Lexicon:
    """ByteLevel decoder and canonical word IDs for leading-space BPE tokens."""

    def __init__(self, tokenizer, groups):
        assert tokenizer['model']['type'] == 'BPE' and tokenizer['decoder']['type'] == 'ByteLevel'
        vocab = tokenizer['model']['vocab']
        assert sorted(vocab.values()) == list(range(len(groups)))
        direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
        decoder = {chr(value): value for value in direct}
        decoder.update({chr(256 + i): value
                        for i, value in enumerate(sorted(set(range(256)) - set(direct)))})
        specials = {entry['id'] for entry in tokenizer['added_tokens'] if entry['special']}
        self.groups = np.asarray(groups)
        self.pieces = [b''] * len(groups)
        self.words = {}
        for piece, token in vocab.items():
            decoded = b'\x00' if token in specials else bytes(decoder[letter] for letter in piece)
            self.pieces[token] = decoded
            match = PIECE.fullmatch(decoded)
            if match is not None:
                self.words[match[1]] = token
        self.whole = np.isin(np.arange(len(groups)), tuple(self.words.values()))
        self.eligible = self.whole & np.isin(self.groups, (2, 3, 4))
        self.follow = np.asarray([bool(piece) and piece[0] in BOUNDARY for piece in self.pieces])

    def document(self, row):
        """Return token byte offsets, canonical word spans, and complete token positions."""
        pieces = [self.pieces[token] for token in row]
        offsets = tuple(accumulate(map(len, pieces), initial=0))
        words = {}
        for match in WORD.finditer(b''.join(pieces).lower()):
            word = self.words.get(match[0])
            if word is not None:
                words[match.start()] = (match.end(), word)
        complete = {}
        for pos in np.flatnonzero(self.whole[row[:-1]] & self.follow[row[1:]]):
            pos = int(pos)
            token = int(row[pos])
            if words.get(offsets[pos] + 1) == (offsets[pos + 1], token):
                complete[pos] = token
        return offsets, words, complete


def document_cooccurrence(rows, lexicon):
    """Count int32 document incidences. The diagonal gives single-word support."""
    from scipy.sparse import csr_matrix

    wanted = {word: token for word, token in lexicon.words.items() if lexicon.eligible[token]}
    indices = array('i')
    indptr = [0]
    for row in rows:
        text = b''.join(lexicon.pieces[token] for token in row).lower()
        indices.extend(sorted({wanted[match[0]] for match in WORD.finditer(text) if match[0] in wanted}))
        indptr.append(len(indices))
    incidence = csr_matrix((np.ones(len(indices), dtype=np.int32), np.asarray(indices, dtype=np.int32), indptr),
                           shape=(len(rows), len(lexicon.groups)))
    counts = (incidence.T @ incidence).tocsr()
    counts.sort_indices()
    return counts


def _count(matrix, y, cue):
    lo, hi = matrix.indptr[y:y + 2]
    j = lo + np.searchsorted(matrix.indices[lo:hi], cue)
    return int(matrix.data[j]) if j < hi and matrix.indices[j] == cue else 0


class Hit(NamedTuple):
    row: int
    target: int
    cue: int


class Group(NamedTuple):
    y: int
    cues: tuple
    a: tuple
    b: tuple
    parent_docs: int


def _prefix_words(document, target, width):
    offsets, words, _ = document
    lo, hi = offsets[target - width], offsets[target]
    return Counter(token for start, (end, token) in words.items() if lo <= start and end <= hi)


def scan(rows, span, lexicon, parent, continuation, *, width, distances, wanted=None):
    """Gather admissible sites by (answer, cue), in absolute source-row order."""
    hits, audit = defaultdict(list), Counter()
    near, far = distances
    for row_id in range(*span):
        row = rows[row_id]
        document = lexicon.document(row)
        offsets, words, whole = document
        first_word = {}
        for offset, (_, token) in words.items():
            first_word.setdefault(token, offset)
        audit['documents'] += 1
        for pos, y in whole.items():
            if pos < width or not lexicon.eligible[y]:
                continue
            audit['complete_target_sites'] += 1
            if first_word[y] != offsets[pos] + 1 or np.any(row[:pos] == y):
                continue
            audit['novel_target_sites'] += 1
            visible = _prefix_words(document, pos, width)
            for cue_pos in range(pos - far, pos - near + 1):
                if cue_pos not in whole:
                    continue
                cue = whole[cue_pos]
                if not lexicon.eligible[cue] or cue == y or visible[cue] != 1:
                    continue
                audit['visible_unique_cue_sites'] += 1
                key = y, cue
                if wanted is not None and key not in wanted:
                    continue
                audit['requested_key_sites'] += 1
                if _count(parent, y, cue) > 3:
                    continue
                audit['parent_control_sites'] += 1
                if _count(continuation, y, cue) != 0:
                    continue
                hits[key].append(Hit(row_id, pos, cue_pos))
                audit['continuation_control_sites'] += 1
    audit['keys'] = len(hits)
    return hits, dict(audit)


def _prefix(rows, hit, width):
    return rows[hit.row, hit.target - width:hit.target]


def _grams(prefix):
    return {prefix[i:i + 5].tobytes() for i in range(len(prefix) - 4)}


def first_witnesses(rows, a_hits, b_hits, width):
    """Choose the first admissible A/B pair per key, ordered by row then position."""
    witnesses = defaultdict(dict)
    shared = a_hits.keys() & b_hits.keys()
    for y, cue in sorted(shared):
        for a in sorted(a_hits[y, cue]):
            ax = _prefix(rows, a, width)
            grams = _grams(ax)
            for b in sorted(b_hits[y, cue]):
                bx = _prefix(rows, b, width)
                if ax[-1] != bx[-1] and grams.isdisjoint(_grams(bx)):
                    witnesses[y][cue] = a, b
                    break
            else:
                continue
            break
    return witnesses, dict(joined_keys=len(shared), witness_keys=sum(map(len, witnesses.values())),
                           witness_targets=len(witnesses))


def _document_keys(rows, index, row_id):
    record = index[row_id]
    return (('row', row_id), ('physical', int(record['shard']), int(record['line'])),
            ('text', record['text'].tobytes()), ('tokens', record['tokens'].tobytes()),
            ('row_tokens', sha256(rows[row_id].tobytes()).digest()))


def _group_keys(rows, index, hits):
    return [key for hit in hits for key in _document_keys(rows, index, hit.row)]


def candidate_groups(rows, index, lexicon, parent, witnesses, width):
    """Keep the first matching cue combination for each supported target."""
    result, audit = [], Counter()
    for y, by_cue in sorted(witnesses.items()):
        documents = {}

        def evidence(hit):
            if hit not in documents:
                prefix = _prefix(rows, hit, width)
                words = _prefix_words(lexicon.document(rows[hit.row]), hit.target, width)
                documents[hit] = _grams(prefix), set(words) | set(prefix.tolist())
            return documents[hit]

        for c0, c1 in combinations(sorted(by_cue), 2):
            audit['cue_combinations'] += 1
            if lexicon.groups[c0] != lexicon.groups[c1]:
                continue
            audit['frequency_matched'] += 1
            parent_docs = _count(parent, y, c0)
            if parent_docs != _count(parent, y, c1):
                continue
            audit['parent_matched'] += 1
            a0, b0 = by_cue[c0]
            a1, b1 = by_cue[c1]
            sites = (a0, b0, a1, b1)
            panels = [evidence(hit) for hit in sites]
            if any(other in panel[1] for other, panel in zip((c1, c1, c0, c0), panels, strict=True)):
                continue
            audit['other_cue_absent'] += 1
            if any(not left[0].isdisjoint(right[0]) for left, right in combinations(panels, 2)):
                continue
            audit['prefix_isolated'] += 1
            keys = _group_keys(rows, index, sites)
            if len(set(keys)) != len(keys):
                continue
            result.append(Group(y, (c0, c1), (a0, a1), (b0, b1), parent_docs))
            break
    audit['candidate_targets'] = len(result)
    return result, dict(audit)


def select_groups(candidates, rows, index, *, limit=256, seed=SELECT_SEED):
    used, targets, cues = set(), set(), Counter()
    selected, audit = [], Counter()
    for i in np.random.default_rng(seed).permutation(len(candidates)):
        if len(selected) == limit:
            break
        group = candidates[i]
        audit['considered'] += 1
        if group.y in targets:
            audit['target_conflict'] += 1
            continue
        if any(cues[cue] >= 2 for cue in group.cues):
            audit['cue_limit'] += 1
            continue
        keys = _group_keys(rows, index, (*group.a, *group.b))
        if len(set(keys)) != len(keys) or not used.isdisjoint(keys):
            audit['document_conflict'] += 1
            continue
        selected.append(group)
        targets.add(group.y)
        cues.update(group.cues)
        used.update(keys)
    return selected, dict(audit, requested=limit, selected=len(selected), shortfall=limit - len(selected))


def arm_contexts(n, *, seed=ARM_SEED):
    """Map [group, arm X/Y] to which cue context supplies the training row."""
    flip = np.random.default_rng(seed).integers(0, 2, size=n)
    return np.stack((flip, 1 - flip), axis=1)


def _unrelated(rows, lexicon, group, distances):
    near, far = distances
    excluded = {group.y, *group.cues}
    choices = []
    for hit in group.b:
        _, _, whole = lexicon.document(rows[hit.row])
        choices.append([(pos, token) for pos, token in whole.items()
                        if near <= hit.target - pos <= far and token not in excluded])
    matches = ((abs(group.b[0].target - p0 - (group.b[1].target - p1)), p0, p1, t0, t1)
               for p0, t0 in choices[0] for p1, t1 in choices[1] if t0 != t1)
    return min(matches, key=lambda item: (lexicon.groups[item[3]] != lexicon.groups[item[4]], *item), default=None)


def export(groups, rows, lexicon, parent, continuation, *, width, distances, controls=False):
    """Return arrays with source axes [group, split A/B, cue context 0/1]."""
    n = len(groups)
    y = np.asarray([group.y for group in groups], dtype=np.int64)
    cues = np.asarray([group.cues for group in groups], dtype=np.int64).reshape(n, 2)
    sites = np.asarray([(group.a, group.b) for group in groups], dtype=np.int64).reshape(n, 2, 2, 3)
    source, target_pos, cue_pos = (sites[..., i] for i in range(3))
    result = dict(y=y, cues=cues, source_row=source, target_pos=target_pos, cue_pos=cue_pos,
                  prefix_start=target_pos - width, cue_offset=cue_pos - (target_pos - width),
                  cue_distance=target_pos - cue_pos, y_group=lexicon.groups[y], cue_group=lexicon.groups[cues],
                  parent_pair_docs=np.repeat(np.asarray([g.parent_docs for g in groups], dtype=np.int32)[:, None], 2, axis=1),
                  continuation_pair_docs=np.asarray([[_count(continuation, g.y, c) for c in g.cues] for g in groups],
                                                     dtype=np.int32).reshape(n, 2))
    for scope, matrix in (('parent', parent), ('continuation', continuation)):
        diagonal = matrix.diagonal()
        result[f'{scope}_y_docs'] = diagonal[y]
        result[f'{scope}_cue_docs'] = diagonal[cues]
    if controls:
        prefixes = rows[source[..., None], result['prefix_start'][..., None] + np.arange(width)]
        b = prefixes[:, 1]
        target_swap, unrelated_swap = b.copy(), b.copy()
        ii, jj = np.arange(n)[:, None], np.arange(2)
        target_swap[ii, jj, result['cue_offset'][:, 1]] = cues[:, ::-1]
        valid = np.zeros(n, dtype=bool)
        positions = np.full((n, 2), -1, dtype=np.int64)
        for i, group in enumerate(groups):
            match = _unrelated(rows, lexicon, group, distances)
            if match is None:
                continue
            _, p0, p1, t0, t1 = match
            positions[i] = np.asarray([p0, p1]) - result['prefix_start'][i, 1]
            unrelated_swap[i, jj, positions[i]] = (t1, t0)
            valid[i] = True
        result.update(prefixes=prefixes, b_target_swap=target_swap, b_unrelated_swap=unrelated_swap,
                      b_unrelated_valid=valid, b_unrelated_offset=positions, arm_context=arm_contexts(n))
    return result


def build(tokenizer, groups, parent_rows, rows, index, *, spans=SPANS, width=96, distances=(8, 64), limit=256):
    """Return selected arrays, evidence for every matched target, and count receipts.

    The caller supplies the exact parent training slice and handles sealing.
    A short selection stays explicit in the receipt so it can be rejected before sealing.
    """
    a_span, b_span, c_span = spans
    assert 0 < distances[0] <= distances[1] <= width
    lexicon = Lexicon(tokenizer, groups)
    c_rows = rows[slice(*c_span)]
    parent = document_cooccurrence(parent_rows, lexicon)
    continuation = document_cooccurrence(c_rows, lexicon)
    a_hits, a_audit = scan(rows, a_span, lexicon, parent, continuation, width=width, distances=distances)
    b_hits, b_audit = scan(rows, b_span, lexicon, parent, continuation, width=width, distances=distances,
                           wanted=a_hits.keys())
    witnesses, join_audit = first_witnesses(rows, a_hits, b_hits, width)
    del a_hits, b_hits
    candidates, match_audit = candidate_groups(rows, index, lexicon, parent, witnesses, width)
    selected, selection_audit = select_groups(candidates, rows, index, limit=limit)
    output = export(selected, rows, lexicon, parent, continuation, width=width, distances=distances, controls=True)
    evidence = export(candidates, rows, lexicon, parent, continuation, width=width, distances=distances)
    audit = dict(parent_documents=len(parent_rows), continuation_documents=len(c_rows),
                 eligible_tokens=int(lexicon.eligible.sum()), a=a_audit, b=b_audit, join=join_audit,
                 match=match_audit, selection=selection_audit, selection_seed=SELECT_SEED, arm_seed=ARM_SEED,
                 unrelated_valid_groups=int(output['b_unrelated_valid'].sum()))
    return output, evidence, audit
