"""Profile held-out cluster hits by domain, token ID, and token surface."""

import csv
import hashlib
import json
import re
import sys
import unicodedata as ud
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from cluster_config import FIGURES, GROUPS, N_POS, PANEL, RECORD, RUN
from measure_clusters import export
from token_domain_metadata import load_metadata

OUTPUT = RECORD / 'token_domain'
TOKENIZER = '/mnt/bucket/109_cache_dir/model_cache/Qwen/Qwen3.5-2B-Base/tokenizer.json'
MIN_DOMAIN_DOCS = 100
SEED = 120424
SENSITIVE_EXCERPT = re.compile(
    r'@|https?://|www\.|\b\d{5,}\b|\b\d{3}[- ]\d{3}[- ]\d{4}\b|'
    r'\b(?:phone|contact|address|email|copyright|author)\s*:|©|<\|', re.I,
)


def surface(text):
    clean = text.strip()
    if not clean:
        return 'Layout'
    if '�' in clean:
        return 'Byte fragment'
    if all(c.isnumeric() or ud.category(c).startswith(('P', 'S')) for c in clean) and any(c.isnumeric() for c in clean):
        return 'Number'
    letters = [c for c in clean if c.isalpha()]
    if not letters:
        return 'Punctuation/symbol'
    if all('LATIN' in ud.name(c, '') for c in letters):
        return 'Latin'
    if any(ud.name(c, '').startswith(('CJK', 'HIRAGANA', 'KATAKANA', 'HANGUL')) for c in letters):
        return 'CJK'
    return 'Other/mixed letters'


def slices(values):
    return [(name, values == name) for name in sorted(set(values))]


def rate_rows(hit, category, names, groups, rank_info):
    """Cluster-robust delta intervals on log-lift, counting documents as units."""
    n_docs, _, _ = hit.shape
    n_tokens = n_docs * N_POS
    outcomes = hit.sum(axis=1)
    corpus_hits = outcomes.sum(axis=0)
    corpus_rate = corpus_hits / n_tokens
    for name in names:
        mask = category == name
        doc_tokens = mask.sum(axis=1)
        doc_hits = np.einsum('dtg,dt->dg', hit, mask, dtype=np.int64)
        tokens, hits = int(doc_tokens.sum()), doc_hits.sum(axis=0)
        assert tokens
        rates = hits / tokens
        lifts = rates / corpus_rate
        for group, (rank, tier) in rank_info.items():
            lo = hi = None
            if hits[group] > 0:
                influence = (doc_hits[:, group] / hits[group] - doc_tokens / tokens
                             - outcomes[:, group] / corpus_hits[group] + 1 / n_docs)
                margin = 1.96 * np.linalg.norm(influence) * np.sqrt(n_docs / (n_docs - 1))
                lo, hi = lifts[group] * np.exp([-margin, margin])
            yield dict(groups=groups, rank=rank, group_id=group, tier=tier, category=name,
                       documents=int(np.count_nonzero(doc_tokens)), tokens=tokens, hits=int(hits[group]),
                       corpus_hit_rate=corpus_rate[group], hit_rate=rates[group], lift=lifts[group],
                       low=lo, high=hi, among_group_hits=hits[group]/corpus_hits[group])


def matched_domains(flat_hit, strata, domains, groups, rank_info):
    """Compare each domain to other domains at identical source, position bin and token ID."""
    size = int(strata.max()) + 1
    total = np.bincount(strata, minlength=size)
    global_hits = np.stack([np.bincount(strata[flat_hit[:, group]], minlength=size)
                            for group in range(groups)])
    for name, mask in slices(domains):
        here = strata[mask]
        domain_n = np.bincount(here, minlength=size)
        outside_n = total - domain_n
        support = outside_n[here] >= 10
        support_n = int(support.sum())
        if not support_n:
            continue
        supported_strata = here[support]
        stratum_weights = np.bincount(supported_strata, minlength=size)
        occupied = stratum_weights > 0
        for group, (rank, tier) in rank_info.items():
            inside = flat_hit[mask, group]
            inside_counts = np.bincount(here[inside], minlength=size)
            expected = np.sum(stratum_weights[occupied] *
                              ((global_hits[group] - inside_counts)[occupied] / outside_n[occupied]))
            observed = int(inside[support].sum())
            yield dict(groups=groups, rank=rank, group_id=group, tier=tier, category=name,
                       domain_tokens=int(mask.sum()), matched_tokens=support_n, match_coverage=support_n/mask.sum(),
                       observed_hits=observed, expected_hits=expected,
                       observed_hit_rate=observed/support_n, matched_hit_rate=expected/support_n,
                       context_lift=observed/expected if expected > 0 else None)


def excerpt(tokenizer, ids, position):
    start, end = max(position - 8, 0), min(position + 9, N_POS)
    before = tokenizer.decode(ids[start:position].tolist(), skip_special_tokens=False)
    center = tokenizer.decode(ids[position:position+1].tolist(), skip_special_tokens=False)
    after = tokenizer.decode(ids[position+1:end].tolist(), skip_special_tokens=False)
    whole = tokenizer.decode(ids[start:end].tolist(), skip_special_tokens=False)
    if before + center + after != whole or '�' in whole or SENSITIVE_EXCERPT.search(whole):
        return None
    if not 15 <= len(whole.strip()) <= 165 or any(ord(c) < 32 and c not in '\r\n\t' for c in whole):
        return None
    return ' '.join((before + '⟦' + center.strip() + '⟧' + after).split())


def lexical_rows(flat_hit, token_index, tokens, decoded, kinds, domains, rank_info, groups,
                 doc_ids, word_positions, native_ids, tokenizer, doc_fold, rng):
    """Select enriched token IDs on one document half and report both halves."""
    size = len(tokens)
    rows, examples = [], []
    masks = [('All', np.ones(len(domains), dtype=bool)), *slices(domains)]
    for name, mask in masks:
        if mask.sum() < MIN_DOMAIN_DOCS * N_POS:
            continue
        pos = np.flatnonzero(mask)
        fold_a = doc_fold[pos]
        token_subset = token_index[pos]
        splits = (token_subset[fold_a], token_subset[~fold_a])
        denominators = [np.bincount(part, minlength=size) for part in splits]
        keys = (pos//N_POS)*size + token_subset
        document_counts = [np.bincount(np.unique(keys[part])%size, minlength=size)
                           for part in (fold_a, ~fold_a)]
        trusted = ((denominators[0] >= 20) & (denominators[1] >= 20)
                   & (document_counts[0] >= 10) & (document_counts[1] >= 10))
        for group, (rank, tier) in rank_info.items():
            hits = flat_hit[pos, group]
            h1 = np.bincount(splits[0][hits[fold_a]], minlength=size)
            h2 = np.bincount(splits[1][hits[~fold_a]], minlength=size)
            baseline = (hits[fold_a].mean(), hits[~fold_a].mean())
            if not min(baseline):
                continue
            eligible = np.flatnonzero(trusted & (h1 >= 8))
            score = (h1[eligible] + 10 * baseline[0]) / (denominators[0][eligible] + 10) / baseline[0]
            common = eligible[np.argsort(-h1[eligible], kind='stable')][:10]
            enriched = eligible[np.argsort(-score, kind='stable')][:10]
            for selection, ids in [('most_hits', common), ('enriched', enriched)]:
                for order, token in enumerate(ids, 1):
                    select_rate = h1[token] / denominators[0][token]
                    valid_rate = h2[token] / denominators[1][token]
                    rows.append(dict(groups=groups, rank=rank, group_id=group, tier=tier, category=name,
                        selection=selection, order=order, token_id=tokens[token], token=repr(decoded[token]),
                        surface=kinds[token], select_tokens=denominators[0][token], select_hits=h1[token],
                        select_documents=document_counts[0][token], validation_documents=document_counts[1][token],
                        select_lift=select_rate/baseline[0], validation_tokens=denominators[1][token],
                        validation_hits=h2[token], validation_hit_rate=valid_rate, validation_lift=valid_rate/baseline[1]))
            if tier == 'mid' or name == 'All':
                continue
            used = set()
            for token in enriched:
                if len(used) == 2:
                    break
                if h2[token] < 8 or h2[token]/denominators[1][token]/baseline[1] < 1.2:
                    continue
                if kinds[token] in ('Layout', 'Byte fragment'):
                    continue
                contenders = pos[(token_subset == token) & hits & ~fold_a]
                for choice in rng.permutation(contenders):
                    doc, position = divmod(int(choice), N_POS)
                    context = excerpt(tokenizer, native_ids[doc], position)
                    if doc not in used and context is not None:
                        break
                else:
                    continue
                used.add(doc)
                examples.append(dict(groups=groups, rank=rank, group_id=group, tier=tier, category=name,
                    doc=int(doc_ids[doc]), position=int(word_positions[choice]), token_id=int(tokens[token]),
                    token=repr(decoded[token]), context=context))
    return rows, examples


def identity_baseline():
    """Measure how well token ID alone predicts an activation in another document half."""
    with np.load(PANEL/'input_fresh.npz') as original:
        docs, ids = original['docs'], original['qwen35'][:, :N_POS]
    tokens, token_index = np.unique(ids.ravel(), return_inverse=True)
    fold_a = np.repeat(np.random.default_rng(SEED).permutation(len(docs)) < len(docs)//2, N_POS)
    partitions = [token_index[fold_a], token_index[~fold_a]]
    counts = [np.bincount(part, minlength=len(tokens)) for part in partitions]
    with (FIGURES/'03_cluster_frequency_distribution.csv').open() as stream:
        frequency = list(csv.DictReader(stream))
    rows = []
    for groups in GROUPS:
        with np.load(RUN/f'energy_overlap_groups{groups}.npz') as cache:
            assert np.array_equal(docs, cache['docs'])
            hits = cache['energy_hits']
        for row in frequency:
            if int(row['groups']) != groups or row['definition'] != 'energy10':
                continue
            group, rank = int(row['group_id']), int(row['rank'])
            outcomes = [np.bincount(part[mask], minlength=len(tokens))
                        for part, mask in zip(partitions, (hits[fold_a, group], hits[~fold_a, group]))]
            for train, test in ((0, 1), (1, 0)):
                prior = outcomes[train].sum()/counts[train].sum()
                score = (outcomes[train] + 20*prior) / (counts[train] + 20)
                n, positives = counts[test], outcomes[test]
                order = np.argsort(-score, kind='stable')
                boundaries = np.r_[np.flatnonzero(np.diff(score[order])), len(order) - 1]
                cum_pos = positives[order].cumsum()[boundaries]
                cum_n = n[order].cumsum()[boundaries]
                precision = np.divide(cum_pos, cum_n, out=np.zeros_like(cum_pos, float), where=cum_n > 0)
                ap = (np.diff(cum_pos, prepend=0) @ precision)/cum_pos[-1]
                baseline = positives.sum()/n.sum()
                error = (positives @ (1-score)**2 + (n-positives) @ score**2)/n.sum()
                prior_error = baseline*(1-prior)**2 + (1-baseline)*prior**2
                tier = 'high' if rank <= groups//4 else 'low' if rank > groups*3//4 else 'mid'
                rows.append(dict(groups=groups, rank=rank, group_id=group, tier=tier, validation_fold=test,
                                 baseline_ap=baseline, token_id_ap=ap, ap_lift=ap/baseline,
                                 brier_reduction=1-error/prior_error))
    export(OUTPUT/'token_id_baseline.csv', rows)
    illustrative_contexts(docs, ids)


def illustrative_contexts(docs, ids):
    """Audit selected, post-hoc examples with the same context matching rule."""
    with (OUTPUT/'document_domains.csv').open() as stream:
        metadata = list(csv.DictReader(stream))
    assert np.array_equal(docs, [int(row['doc']) for row in metadata])
    domains = np.repeat([row['domain'] for row in metadata], N_POS)
    source = np.repeat([int(row['source']) for row in metadata], N_POS)
    strata = 4*source + np.tile(np.arange(N_POS)//16, len(docs))
    with np.load(RUN/'energy_overlap_groups32.npz') as cache:
        assert np.array_equal(docs, cache['docs'])
        hits = cache['energy_hits']
    tokenizer = Tokenizer.from_file(TOKENIZER)
    rows = []
    for rank, group, domain, pieces in (
        (30, 5, 'Reference', (' from', ' (', '.', ',')),
        (5, 3, 'News / media', (' for', ' in', ' to', 'The')),
        (32, 7, 'Community / Q&A', (' but', ' so', ' also')),
    ):
        for piece in pieces:
            token_id, = tokenizer.encode(piece, add_special_tokens=False).ids
            token = ids.ravel() == token_id
            inside = token & (domains == domain)
            outside = token & (domains != domain)
            inside_n, outside_n = [np.bincount(strata[mask], minlength=12) for mask in (inside,outside)]
            supported = (inside_n > 0) & (outside_n >= 10)
            n = inside_n[supported].sum()
            if not n:
                continue
            inside_hits, outside_hits = [np.bincount(strata[mask & hits[:, group]], minlength=12)
                                        for mask in (inside,outside)]
            observed = inside_hits[supported].sum()
            expected = np.dot(inside_n[supported], outside_hits[supported]/outside_n[supported])
            motif_tokens = motif_hits = None
            if rank == 30 and piece == ' from':
                locations = np.flatnonzero(inside & supported[strata])
                windows = [ids[doc, max(pos - 5, 0):min(pos + 7, N_POS)].tolist()
                           for doc, pos in (divmod(int(location), N_POS) for location in locations)]
                motif = np.array(['redirected from' in window.casefold()
                                  for window in tokenizer.decode_batch(windows, skip_special_tokens=False)])
                motif_tokens = int(motif.sum())
                motif_hits = int(np.count_nonzero(motif & hits[locations, group]))
            rows.append(dict(groups=32, rank=rank, group_id=group, category=domain, token=repr(piece),
                             token_id=token_id, domain_tokens=int(inside.sum()), matched_tokens=n,
                             observed_hits=observed, expected_hits=expected, observed_hit_rate=observed/n,
                             matched_hit_rate=expected/n, redirected_from_tokens=motif_tokens,
                             redirected_from_hits=motif_hits))
    export(OUTPUT/'same_token_examples.csv', rows)


def main():
    tokenizer = Tokenizer.from_file(TOKENIZER)
    with np.load(PANEL/'input_fresh.npz') as original:
        docs, full_ids = original['docs'], original['qwen35']
    assert full_ids.shape == (len(docs), N_POS + 1)
    ids = full_ids[:, :N_POS]
    manifest = json.loads((RUN/'qwen35/extraction.json').read_text())
    assert hashlib.sha256(Path(TOKENIZER).read_bytes()).hexdigest() == manifest['tokenizer_sha256']
    metadata = load_metadata('fresh', docs, full_ids, tokenizer)
    assert len(metadata) == len(docs)
    export(OUTPUT/'document_domains.csv', [dict(doc=int(doc), **{key: value for key, value in row.items() if key != 'doc'})
                                          for doc, row in zip(docs, metadata)])
    domain_labels = np.array([row['domain'] for row in metadata])
    registers = np.array([row['register'] for row in metadata])
    source_labels = np.array([str(row['source']) for row in metadata])
    print('Domains:', {name: int(mask.sum()) for name, mask in slices(domain_labels)}, flush=True)
    domains = np.repeat(domain_labels, N_POS)
    source_index = np.unique(source_labels, return_inverse=True)[1]
    positions = np.tile(np.arange(N_POS), len(docs))
    tokens, token_index = np.unique(ids.ravel(), return_inverse=True)
    decoded = tokenizer.decode_batch([[int(token)] for token in tokens], skip_special_tokens=False)
    kinds = np.array([surface(text) for text in decoded])
    types = kinds[token_index].reshape(ids.shape)
    strata = (np.repeat(source_index, N_POS) * 4 + positions//16) * len(tokens) + token_index
    rng = np.random.default_rng(SEED)
    doc_fold = np.repeat(rng.permutation(len(docs)) < len(docs)//2, N_POS)
    with (FIGURES/'03_cluster_frequency_distribution.csv').open() as stream:
        frequency = list(csv.DictReader(stream))
    all_rows = {key: [] for key in ('domain_affinity', 'surface_affinity', 'source_affinity', 'register_affinity',
                                     'matched_context', 'lexical_affinity', 'examples')}
    for groups in GROUPS:
        with np.load(RUN/f'energy_overlap_groups{groups}.npz') as cache:
            assert np.array_equal(docs, cache['docs'])
            flat_hit = cache['energy_hits']
        lookup = {int(row['group_id']): row for row in frequency
                  if int(row['groups']) == groups and row['definition'] == 'energy10'}
        assert all(flat_hit[:, g].sum() == int(lookup[g]['heldout_hits']) for g in range(groups))
        rank_info = {}
        for group, row in lookup.items():
            rank = int(row['rank'])
            tier = 'high' if rank <= groups//4 else 'low' if rank > groups*3//4 else 'mid'
            rank_info[group] = rank, tier
        hit = flat_hit.reshape(ids.shape + (groups,))
        for key, mat in [('domain_affinity', np.broadcast_to(domain_labels[:, None], ids.shape)),
                         ('register_affinity', np.broadcast_to(registers[:, None], ids.shape)),
                         ('surface_affinity', types),
                         ('source_affinity', np.broadcast_to(source_labels[:, None], ids.shape))]:
            all_rows[key].extend(rate_rows(hit, mat, np.unique(mat), groups, rank_info))
        all_rows['matched_context'].extend(matched_domains(flat_hit, strata, domains, groups, rank_info))
        lexical, examples = lexical_rows(flat_hit, token_index, tokens, decoded, kinds, domains, rank_info, groups,
                                         docs, positions, ids, tokenizer, doc_fold, rng)
        all_rows['lexical_affinity'].extend(lexical)
        all_rows['examples'].extend(examples)
        print(f'{groups} groups complete', flush=True)
    for name, rows in all_rows.items():
        export(OUTPUT/f'{name}.csv', rows)


if __name__ == '__main__':
    if sys.argv[1:] == ['--identity-only']:
        identity_baseline()
    else:
        main()
        identity_baseline()
