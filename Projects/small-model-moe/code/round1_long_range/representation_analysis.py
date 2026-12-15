#!/usr/bin/env python3
"""Discovery-fit representation analysis for the frozen Round 1 panels."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits


RANKS = (1, 4, 16, 64)
MODES = ("mean", "end")
CONDITIONS = ("raw", "centered", "minus_pc1", *(f"minus_top_{rank}" for rank in RANKS),
              *(f"minus_rand_{rank}" for rank in RANKS))
PRIMARY = "minus_top_16"
LEXICAL_TOLERANCE = 0.05
MIN_RANK_FAMILIES = 6
MIN_EDGE_FAMILIES = 3
CONTEXT_ROLES = {"fact", "rule", "context", "premise", "source", "given_fact", "given_rule"}


@dataclass
class Panel:
    texts: list
    operations: np.ndarray
    families: np.ndarray
    domains: np.ndarray
    documents: np.ndarray
    ids: list
    is_context: np.ndarray
    discovery: np.ndarray
    document_nodes: list
    edges: np.ndarray

    @classmethod
    def read(cls, path):
        docs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        texts, operations, families, domains, documents, ids, is_context, discovery = ([] for _ in range(8))
        document_nodes, edges = [], []
        assignments = {}
        seen_documents = set()
        for doc_index, doc in enumerate(docs):
            if doc['id'] in seen_documents:
                raise ValueError(f"Duplicate document ID {doc['id']}")
            seen_documents.add(doc['id'])
            family = str(doc['family'])
            split = doc['split']
            if split not in {'discovery', 'holdout'} or assignments.setdefault(family, split) != split:
                raise ValueError(f"Invalid or non-disjoint split for family {family}")
            nodes = {}
            for step in doc['steps']:
                start, end = step['start'], step['end']
                if not 0 <= start < end <= len(doc['text']):
                    raise ValueError(f"Invalid span {start}:{end} in document {doc['id']}")
                if step['id'] in nodes:
                    raise ValueError(f"Duplicate step ID {step['id']} in document {doc['id']}")
                nodes[step['id']] = len(texts)
                texts.append(doc['text'][start:end])
                label = str(step.get('operation', 'unlabeled')).strip().lower()
                operations.append(label)
                families.append(family)
                domains.append(str(doc.get('domain', 'unknown')))
                documents.append(doc_index)
                ids.append((doc['id'], step['id']))
                is_context.append(label in CONTEXT_ROLES or str(step.get('role', '')).lower() in CONTEXT_ROLES)
                discovery.append(split == 'discovery')
            document_nodes.append(list(nodes.values()))
            parsed_edges = {(nodes[edge['source']], nodes[edge['target']]) for edge in doc['edges']}
            edges.extend(sorted(parsed_edges))
        if not texts or len(set(discovery)) != 2:
            raise ValueError('A panel must have steps in both independent splits')
        return cls(texts, np.array(operations), np.array(families), np.array(domains), np.array(documents),
                   ids, np.array(is_context), np.array(discovery), document_nodes,
                   np.array(edges, dtype=np.int64).reshape(-1, 2))

    @property
    def state_rows(self):
        return np.flatnonzero(~self.is_context & ~np.isin(self.operations, ('', 'unlabeled', 'none', 'unknown')))


def read_vectors(path, panel):
    with np.load(path, allow_pickle=False) as arrays:
        vectors = {key: arrays[key] for key in arrays.files}
    for key in ('hidden_mean', 'hidden_end', 'pca_fit', 'step_token_start', 'step_token_end'):
        if key not in vectors:
            raise ValueError(f'{path} missing {key}')
    states = vectors['hidden_mean']
    if states.ndim != 2 or len(states) != len(panel.texts):
        raise ValueError(f'{path} vectors do not align to the panel')
    for key in ('hidden_mean', 'hidden_end', 'pca_fit', 'sae_recon_mean', 'sae_recon_end', 'sae_error_mean', 'sae_error_end'):
        if key not in vectors:
            continue
        matrix = vectors[key]
        if matrix.ndim != 2 or matrix.shape[1] != states.shape[1] or not np.isfinite(matrix).all():
            raise ValueError(f'{path} invalid {key}')
        if key != 'pca_fit' and matrix.shape != states.shape:
            raise ValueError(f'{path} {key} is not step-aligned')
        vectors[key] = matrix.astype(np.float32, copy=False)
    for key in ('step_token_start', 'step_token_end', 'sae_energy', 'sae_error_energy'):
        if key in vectors and vectors[key].shape != (len(states),):
            raise ValueError(f'{path} {key} is not step-aligned')
    start, end = vectors['step_token_start'], vectors['step_token_end']
    if np.any(start < 0) or np.any(end <= start):
        raise ValueError(f'{path} contains invalid token spans')
    if 'pca_fit_domain' in vectors and vectors['pca_fit_domain'].shape != (len(vectors['pca_fit']),):
        raise ValueError(f'{path} pca_fit_domain does not align to discovery tokens')
    return vectors


def conditions(fit, seed):
    mean = np.mean(fit, axis=0, dtype=np.float64).astype(np.float32)
    centered = fit - mean
    if min(centered.shape) <= max(RANKS):
        raise ValueError(f'Discovery token PCA requires over {max(RANKS)} samples and dimensions')
    _, values, pc = randomized_svd(centered, n_components=max(RANKS), n_oversamples=32,
                                    n_iter=7, random_state=seed)
    random_basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(fit.shape[1], max(RANKS))))
    random_basis = random_basis.T.astype(np.float32)
    basis = {'raw': None, 'centered': None, 'minus_pc1': pc[:1]}
    basis.update({f'minus_top_{r}': pc[:r] for r in RANKS})
    basis.update({f'minus_rand_{r}': random_basis[:r] for r in RANKS})
    diagonal = np.eye(max(RANKS))
    if max(np.max(abs(pc @ pc.T - diagonal)),
           np.max(abs(random_basis @ random_basis.T - diagonal))) > 5e-5:
        raise ArithmeticError('PCA or random subspace is not sufficiently orthonormal')
    total_energy = np.einsum('ij,ij->', centered, centered, dtype=np.float64)
    explained = {str(r): float(np.sum(values[:r].astype(np.float64) ** 2) / total_energy) for r in RANKS}
    return mean, basis, explained


def project(vectors, mean, name, basis):
    if name == 'raw':
        return vectors
    centered = vectors - mean
    return centered if basis is None else centered - (centered @ basis.T) @ basis


def path_indices(edges):
    by_source = defaultdict(list)
    for index, (source, _) in enumerate(edges):
        by_source[int(source)].append(index)
    paths_two, paths_three = [], []
    for first, (_, target) in enumerate(edges):
        for second in by_source[int(target)]:
            paths_two.append((first, second))
            for third in by_source[int(edges[second, 1])]:
                paths_three.append((first, second, third))
    return {2: np.array(paths_two, dtype=np.int64).reshape(-1, 2),
            3: np.array(paths_three, dtype=np.int64).reshape(-1, 3)}


def match_edges(panel, start, end):
    edges = panel.edges
    causal = end[edges[:, 0]] <= start[edges[:, 1]]
    edges = edges[causal]
    by_doc = defaultdict(list)
    by_source = defaultdict(set)
    for index, (source, target) in enumerate(edges):
        by_doc[int(panel.documents[source])].append(index)
    for source, target in panel.edges:
        by_source[int(source)].add(int(target))
    length = end - start
    distance = start[edges[:, 1]] - end[edges[:, 0]]
    candidates = {}
    for doc, indices in by_doc.items():
        nodes = panel.document_nodes[doc]
        nonedges = []
        for source in nodes:
            visited, pending = set(), list(by_source[source])
            while pending:
                target = pending.pop()
                if target not in visited:
                    visited.add(target)
                    pending.extend(by_source[target] - visited)
            for target in nodes:
                if source != target and target not in visited and end[source] <= start[target]:
                    nonedges.append((source, target))
        for idx in indices:
            source, target = edges[idx]
            gap = int(distance[idx])
            caliper = max(2, int(np.ceil(0.10 * gap)))
            options = []
            for i, j in nonedges:
                if panel.is_context[i] != panel.is_context[source] or panel.is_context[j] != panel.is_context[target]:
                    continue
                error = abs(int(start[j] - end[i]) - gap)
                length_error = abs(int(length[i] - length[source])) + abs(int(length[j] - length[target]))
                if error <= caliper and length_error <= max(4, int(0.4 * (length[source] + length[target]))):
                    options.append((error, int(j != target), length_error, i, j))
            candidates[idx] = sorted(options)
    results = {}
    for mode in ('exact', 'caliper'):
        options = {i: [o for o in choices if mode == 'caliper' or o[0] == 0] for i, choices in candidates.items()}
        used, pairs, positives = set(), [], []
        for i in sorted(options, key=lambda idx: (len(options[idx]), idx)):
            for _, _, _, source, target in options[i]:
                if (source, target) not in used:
                    used.add((source, target))
                    pairs.append((source, target))
                    positives.append(i)
                    break
        results[mode] = (np.array(positives, dtype=np.int64), np.array(pairs, dtype=np.int64).reshape(-1, 2))
    return edges, distance, results, int((~causal).sum())


def family_bootstrap(families, draws, rng):
    labels, inverse = np.unique(families, return_inverse=True)
    if len(labels) < 2:
        return labels, inverse, np.empty((0, len(labels)), dtype=np.int64)
    counts = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=draws)
    return labels, inverse, counts


def interval(samples):
    finite = np.asarray(samples)[np.isfinite(samples)]
    return (float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))) if len(finite) >= 20 else (None, None)


def report_ratio(values, families, rng, draws, strata=None, weights=None):
    values = np.asarray(values, dtype=np.float64)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=np.float64)
    if not len(values) or not weights.sum():
        return None, None, None, 0, 0
    strata = np.zeros(len(values), dtype=np.int64) if strata is None else np.unique(strata, return_inverse=True)[1]
    groups, inverse, bootstrap_samples = family_bootstrap(families, draws, rng)
    group_hits = np.zeros((len(groups), strata.max() + 1))
    group_total = np.zeros_like(group_hits)
    np.add.at(group_hits, (inverse, strata), values)
    np.add.at(group_total, (inverse, strata), weights)
    with np.errstate(divide='ignore', invalid='ignore'):
        estimate = float(np.mean(group_hits.sum(0) / group_total.sum(0)))
        sample_values = np.mean((bootstrap_samples @ group_hits) / (bootstrap_samples @ group_total), axis=1)
    return estimate, *interval(sample_values), len(values), len(groups)


def relation_rows(vectors, pairs):
    source, target = vectors[pairs[:, 0]], vectors[pairs[:, 1]]
    return normalize(np.column_stack((source, target, target - source))) if len(pairs) else np.empty((0, 3 * vectors.shape[1]), dtype=np.float32)


def fit_clusters(inputs, seed):
    if len(inputs) < 4:
        return None
    count = min(12, max(2, len(inputs) // 6))
    return KMeans(n_clusters=count, n_init=3, max_iter=60, random_state=seed).fit(inputs)


def readout(vectors, labels, discovery, families, seed):
    train, test = np.flatnonzero(discovery), np.flatnonzero(~discovery)
    if len(train) < 4 or len(np.unique(labels[train])) < 2:
        return None
    model = LogisticRegression(class_weight='balanced', C=10., max_iter=2000,
                               solver='liblinear', random_state=seed).fit(vectors[train], labels[train])
    cluster = fit_clusters(vectors[train], seed)
    mapping = {}
    for cluster_id in range(cluster.n_clusters):
        counts = Counter(labels[train][cluster.labels_ == cluster_id])
        if counts:
            mapping[cluster_id] = min(counts, key=lambda label: (-counts[label], label))
    prediction = model.predict(vectors[test]) if len(test) else np.array([])
    cluster_id = cluster.predict(vectors[test]) if len(test) else np.array([], dtype=int)
    majority = np.array([mapping.get(i, '') for i in cluster_id])
    return {'linear': prediction == labels[test], 'cluster': majority == labels[test],
            'labels': labels[test], 'families': families[test], 'test': test,
            'cluster_id': cluster_id, 'distances': cluster.transform(vectors[test]) if len(test) else np.empty((0, cluster.n_clusters)),
            'train_label_coverage': np.isin(labels[test], labels[train])}


def assignment(vectors, discovery, families, seed):
    result = np.full(len(vectors), -1, dtype=np.int64)
    if not len(vectors) or discovery.sum() < 4:
        return result
    cluster = fit_clusters(vectors[discovery], seed)
    cluster_distances = cluster.transform(vectors)
    closest = cluster_distances.argmin(1)
    for cluster_id in range(cluster.n_clusters):
        train_members = cluster.labels_ == cluster_id
        member_families = families[discovery][train_members]
        unique_families = np.unique(member_families)
        if train_members.sum() < 3 or len(unique_families) < 2:
            continue
        member_vectors = vectors[discovery][train_members]
        cross_family_distances = []
        for family in unique_families:
            selected = member_families == family
            other_family_center = member_vectors[~selected].mean(0)
            cross_family_distances.extend(np.linalg.norm(member_vectors[selected] - other_family_center, axis=1))
        radius = np.quantile(cross_family_distances, 0.95)
        assigned = (closest == cluster_id) & (cluster_distances[:, cluster_id] <= radius)
        # All discovery members describe the cluster support. Holdout uses its frozen radius.
        assigned[discovery] = train_members
        result[assigned] = cluster_id
    return result


def novelty_for_paths(labels, paths, discovery):
    array = labels[paths]
    available = (array >= 0).all(1)
    prior = {tuple(sequence) for sequence in array[discovery & available]}
    observed = np.array([tuple(sequence) not in prior for sequence in array[~discovery & available]], dtype=np.float64)
    return observed, available, len(prior)


def path_metrics(edge_assign, edges, gaps, paths, panel, shuffles, rng, draws, metric):
    if not len(edges):
        return
    families = panel.families[edges[:, 1]]
    discovery = panel.discovery[edges[:, 1]]
    if (~discovery).any():
        metric('edge_reuse', report_ratio(edge_assign[~discovery] >= 0, families[~discovery], rng, draws))
    bins = np.digitize(gaps, (1, 4, 8, 16, 32, 64, 128, 256, 512))
    strata = []
    for split in (True, False):
        for gap_bin in np.unique(bins):
            index = np.flatnonzero((edge_assign >= 0) & (discovery == split) & (bins == gap_bin))
            if len(index) > 1 and len(np.unique(edge_assign[index])) > 1:
                strata.append(index)
    permutable = sum(len(index) for index in strata)
    shuffles_labels = []
    if permutable:
        for _ in range(shuffles):
            shuffled = edge_assign.copy()
            for indices in strata:
                shuffled[indices] = rng.permutation(edge_assign[indices])
            shuffles_labels.append(shuffled)
    for hops, chain in paths.items():
        if not len(chain):
            continue
        path_is_discovery = discovery[chain[:, 0]]
        path_families = families[chain[~path_is_discovery, 0]]
        if not len(path_families):
            continue
        observed, eligible, distinct_discovery = novelty_for_paths(edge_assign, chain, path_is_discovery)
        heldout_eligible = eligible[~path_is_discovery]
        common = dict(hops=hops, distinct_discovery=distinct_discovery, n_eligible=int(heldout_eligible.sum()),
                      n_candidates=len(path_families), shuffled_edge_count=permutable)
        metric('path_coverage', report_ratio(heldout_eligible, path_families, rng, draws), **common)
        if not len(observed) or not distinct_discovery:
            continue
        eligible_families = path_families[heldout_eligible]
        metric('path_novelty', report_ratio(observed, eligible_families, rng, draws), **common)
        if not shuffles_labels:
            continue
        shuffled_novel = [novelty_for_paths(labels, chain, path_is_discovery)[0] for labels in shuffles_labels]
        null_expected = np.mean(shuffled_novel, axis=0)
        metric('shuffle_novelty', report_ratio(null_expected, eligible_families, rng, draws), **common)
        metric('novelty_excess', report_ratio(observed - null_expected, eligible_families, rng, draws), **common)


def lexical_terms(text):
    return set(re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", text.lower()))


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def cohort_similarity(indices, terms):
    values = [similarity(terms[a], terms[b]) for a, b in combinations(indices, 2)]
    return float(np.mean(values)) if values else 0.


def core_operations(labels):
    return np.array([re.sub(r'^(infer_(?:single_premise|conjunction))_(?:attribute|relation)$', r'\1', label)
                     for label in labels])


def rank_cohorts(panel, lengths, seed):
    rng = np.random.default_rng(seed)
    terms = list(map(lexical_terms, panel.texts))
    # The instantiated predicate type is a domain cue. H1 groups by the rule operation.
    operations = core_operations(panel.operations)
    state_rows = panel.state_rows
    holdout = state_rows[~panel.discovery[state_rows]]
    indices_by_family = defaultdict(list)
    for index in holdout:
        indices_by_family[panel.families[index]].append(index)
    cohorts = []
    for operation in np.unique(operations[holdout]):
        eligible = defaultdict(list)
        for index in holdout[operations[holdout] == operation]:
            group = panel.families[index]
            length = lengths[index]
            same_length = [candidate for candidate in indices_by_family[group]
                           if candidate != index and panel.domains[candidate] == panel.domains[index]
                           and abs(lengths[candidate] - length) <= max(2, 0.25 * length)]
            different_operation = [candidate for candidate in same_length if operations[candidate] != operation]
            if different_operation:
                eligible[group].append((index, same_length, different_operation))
        if len(eligible) < MIN_RANK_FAMILIES:
            continue
        chosen = [members[int(rng.integers(len(members)))] for members in eligible.values()]
        target = [index for index, _, _ in chosen]
        length_only = [int(rng.choice(members)) for _, members, _ in chosen]
        anchor_similarity = cohort_similarity(target, terms)
        lexical_pool = [sorted(members, key=lambda i: (-similarity(terms[index], terms[i]),
                                                       abs(lengths[index] - lengths[i]), i))[:5]
                        for index, _, members in chosen]
        alternatives = [[pool[0] for pool in lexical_pool]]
        alternatives += [[int(rng.choice(pool)) for pool in lexical_pool] for _ in range(32)]
        lexical_control = min(alternatives, key=lambda c: (abs(cohort_similarity(c, terms) - anchor_similarity),
                                                            -sum(similarity(terms[i], terms[j]) for i, j in zip(target, c))))
        groups = panel.families[target]
        cohorts.append({'operation': operation, 'target': target, 'length_only': length_only,
                        'lexical': lexical_control, 'n_domains': len(np.unique(panel.domains[target])),
                        'families': groups, 'similarity_target': anchor_similarity,
                        'similarity_length': cohort_similarity(length_only, terms),
                        'similarity_lexical': cohort_similarity(lexical_control, terms),
                        'length_distinct_operations': len(set(operations[length_only])),
                        'length_same_operation_fraction': float(np.mean(operations[length_only] == operation)),
                        'lexical_distinct_operations': len(set(operations[lexical_control])),
                        'target_holdout_steps': int(np.sum(operations[holdout] == operation))})
    return cohorts


def rank_gram(vectors):
    centered = vectors.astype(np.float64) - vectors.mean(0, dtype=np.float64)
    return centered @ centered.T


def effective_ranks(gram, bootstrap_indices):
    # Center the covariance after the family sampling, using its dual Gram matrix.
    kernel = gram[bootstrap_indices[:, :, None], bootstrap_indices[:, None, :]]
    col = kernel.mean(axis=1, keepdims=True)
    kernel = kernel - col - col.transpose(0, 2, 1) + col.mean(axis=2, keepdims=True)
    spectrum = np.linalg.eigvalsh(kernel).clip(0)
    denom = spectrum.sum(axis=1, keepdims=True)
    probability = np.divide(spectrum, denom, out=np.zeros_like(spectrum), where=denom > 0)
    entropy = -np.sum(probability * np.log(np.maximum(probability, 1e-300)), axis=1)
    return np.where(denom[:, 0] > 0, np.exp(entropy), np.nan)


def rank_metrics(vectors, cohorts, rng, draws, metric):
    for cohort in cohorts:
        count = len(cohort['target'])
        # Direct resampling repeats exact vectors and mechanically removes rank.
        # Bootstrap the same families for all three cohorts using jackknife influences.
        base_indices = np.arange(count)
        leave_one_out = np.array([np.delete(base_indices, i) for i in base_indices])
        weights = rng.multinomial(count, np.full(count, 1 / count), size=draws) / count
        estimates = {}
        for key in ('target', 'length_only', 'lexical'):
            gram = rank_gram(vectors[cohort[key]])
            point = effective_ranks(gram, base_indices[None, :])[0]
            leave_one_out_rank = effective_ranks(gram, leave_one_out)
            influence = -(count - 1) * (leave_one_out_rank - leave_one_out_rank.mean())
            samples = point + weights @ influence
            estimates[key] = np.concatenate(([point], samples))
        good_match = abs(cohort['similarity_target'] - cohort['similarity_lexical']) <= LEXICAL_TOLERANCE
        comparators = {'same_operation': estimates['target'], 'length_matched': estimates['length_only'],
                       'lexical_matched': estimates['lexical'],
                       'same_minus_length': estimates['target'] - estimates['length_only'],
                       'same_minus_lexical': estimates['target'] - estimates['lexical']}
        for comparison, values in comparators.items():
            metric('effective_rank', (float(values[0]), *interval(values[1:]), count, count),
                   operation=cohort['operation'], comparison=comparison, n_domains=cohort['n_domains'],
                   lexical_match=good_match, target_jaccard=cohort['similarity_target'],
                   lexical_control_jaccard=cohort['similarity_lexical'],
                   length_control_jaccard=cohort['similarity_length'],
                   length_distinct_operations=cohort['length_distinct_operations'],
                   length_same_operation_fraction=cohort['length_same_operation_fraction'],
                   lexical_distinct_operations=cohort['lexical_distinct_operations'],
                   n_candidates=cohort['target_holdout_steps'])


def domain_transfer(panel, vectors, edges, matches, state, args, rng, record):
    domains = vectors.get('pca_fit_domain')
    if domains is None:
        return []
    checks = []
    for domain in np.unique(panel.domains[state]):
        token_mask = domains != domain
        if token_mask.sum() <= max(RANKS):
            continue
        center, bases, _ = conditions(vectors['pca_fit'][token_mask], args.seed)
        outside = panel.domains != domain
        # The held-out target domain supplies neither the PCA nor the probe fit.
        allowed = panel.discovery == outside
        state_subset = state[allowed[state]]
        checks.append({'target_domain': domain, 'fit_token_count': int(token_mask.sum()),
                       'holdout_state_steps': int((~panel.discovery[state_subset]).sum())})
        for aggregation in MODES:
            matched_results = {}
            for name in ('raw', 'centered', 'minus_pc1', PRIMARY, 'minus_rand_16'):
                context = dict(aggregation=aggregation, carrier='native', condition=name, evaluation_domain=domain)
                projected = project(vectors[f'hidden_{aggregation}'], center, name, bases[name])
                states = normalize(projected[state_subset]) if len(state_subset) else projected[state_subset]
                outcome = readout(states, core_operations(panel.operations[state_subset]), panel.discovery[state_subset],
                                  panel.families[state_subset], args.seed)
                if outcome is not None:
                    for result, metric in [('linear', 'state_linear_bacc'), ('cluster', 'state_cluster_purity')]:
                        values = report_ratio(outcome[result], outcome['families'], rng, args.bootstrap,
                                              strata=outcome['labels'] if result == 'linear' else None)
                        record(metric, values, **context)
                    record('state_label_coverage', report_ratio(outcome['train_label_coverage'], outcome['families'],
                                                                rng, args.bootstrap), **context)
                matched_results[name] = {}
                for mode, (edge_ids, negatives) in matches.items():
                    pos = edges[edge_ids]
                    subset = allowed[pos[:, 1]]
                    pos, neg = pos[subset], negatives[subset]
                    train = panel.discovery[pos[:, 1]]
                    families = panel.families[pos[:, 1]]
                    if min(len(set(families[train])), len(set(families[~train]))) < MIN_EDGE_FAMILIES:
                        continue
                    features = relation_rows(projected, np.concatenate((pos, neg)))
                    labels = np.repeat(['edge', 'nonedge'], len(pos))
                    outcome = readout(features, labels, np.tile(train, 2), np.tile(families, 2), args.seed)
                    matched_results[name][mode] = outcome
                    for result, metric in [('linear', 'relation_linear_bacc'), ('cluster', 'relation_cluster_purity')]:
                        values = report_ratio(outcome[result], outcome['families'], rng, args.bootstrap,
                                              strata=outcome['labels'] if result == 'linear' else None)
                        record(metric, values, match=mode, **context)
            for mode, outcome in matched_results[PRIMARY].items():
                random = matched_results['minus_rand_16'][mode]
                delta = outcome['linear'].astype(float) - random['linear']
                record('top_minus_random_relation_bacc', report_ratio(delta, outcome['families'], rng, args.bootstrap,
                                                                     strata=outcome['labels']),
                       aggregation=aggregation, carrier='native', rank=16, match=mode, evaluation_domain=domain)
    return checks


def analysis_rows(layer, panel, vectors, args, metrics, matching, cohort_rows, examples):
    mean, bases, explained = conditions(vectors['pca_fit'], args.seed)
    starts, ends = vectors['step_token_start'], vectors['step_token_end']
    edges, gaps, matches, noncausal = match_edges(panel, starts, ends)
    paths = path_indices(edges)
    state = panel.state_rows
    cohorts = rank_cohorts(panel, ends - starts, args.seed)
    attributes = dict(dataset=args.dataset, model=args.model, layer=layer)
    rng = np.random.default_rng(args.seed + layer)

    def record(metric, values, **kwargs):
        estimate, low, high, n, families = values
        metrics.append(dict(**attributes, metric=metric, estimate=estimate, ci_low=low, ci_high=high,
                            n=n, n_families=families, **kwargs))

    for mode, (indices, negative) in matches.items():
        positives = edges[indices]
        selection = set(indices)
        for i, pair in enumerate(edges):
            matching.append(dict(**attributes, match=mode, split='discovery' if panel.discovery[pair[1]] else 'holdout',
                                 family=panel.families[pair[1]], document=panel.ids[pair[1]][0],
                                 source=panel.ids[pair[0]][1], target=panel.ids[pair[1]][1], gap=int(gaps[i]),
                                 matched=i in selection))
        match_rows = [row for row in matching if row['layer'] == layer and row['match'] == mode and row['matched']]
        for row, i, pair in zip(match_rows, sorted(indices), negative[np.argsort(indices)]):
            row.update(nonedge_source=panel.ids[pair[0]][1], nonedge_target=panel.ids[pair[1]][1],
                       nonedge_gap=int(starts[pair[1]] - ends[pair[0]]),
                       source_tokens=int(ends[edges[i,0]] - starts[edges[i,0]]),
                       target_tokens=int(ends[edges[i,1]] - starts[edges[i,1]]),
                       nonedge_source_tokens=int(ends[pair[0]] - starts[pair[0]]),
                       nonedge_target_tokens=int(ends[pair[1]] - starts[pair[1]]))
        test = ~panel.discovery[edges[:, 1]]
        heldout_coverage = np.isin(edges[test, 1] * len(panel.texts) + edges[test, 0],
                                  positives[:, 1] * len(panel.texts) + positives[:, 0])
        record('edge_match_coverage', report_ratio(heldout_coverage, panel.families[edges[test, 1]], rng, args.bootstrap),
               match=mode, n_candidates=int(test.sum()), n_eligible=int(heldout_coverage.sum()))
    for cohort in cohorts:
        for target, length_control, lexical_control in zip(cohort['target'], cohort['length_only'], cohort['lexical']):
            cohort_rows.append(dict(**attributes, operation=cohort['operation'], family=panel.families[target],
                                    domain=panel.domains[target], target=str(panel.ids[target]),
                                    length_control=str(panel.ids[length_control]), lexical_control=str(panel.ids[lexical_control]),
                                    target_tokens=int(ends[target] - starts[target]),
                                    length_control_tokens=int(ends[length_control] - starts[length_control]),
                                    lexical_control_tokens=int(ends[lexical_control] - starts[lexical_control])))

    if 'sae_energy' in vectors and 'sae_error_energy' in vectors:
        holdout = ~panel.discovery
        record('dictionary_error_fraction', report_ratio(vectors['sae_error_energy'][holdout], panel.families[holdout], rng,
                                                  args.bootstrap, weights=vectors['sae_energy'][holdout]),
               carrier=args.dictionary)
    for aggregation in MODES:
        carriers = {'native': vectors[f'hidden_{aggregation}']}
        sae_key = f'sae_recon_{aggregation}'
        if sae_key in vectors:
            carriers[args.dictionary] = vectors[sae_key]
        for carrier, original in carriers.items():
            relation_predictions = {}
            states_by_condition = {}
            for name in CONDITIONS:
                if carrier != 'native' and name not in ('raw', 'centered', 'minus_pc1', PRIMARY, 'minus_rand_16'):
                    continue
                if name == 'minus_top_1':
                    repeated = [row for row in metrics if row.get('condition') == 'minus_pc1' and row.get('aggregation') == aggregation
                                and row.get('carrier') == carrier and all(row[key] == value for key, value in attributes.items())]
                    metrics.extend({**row, 'condition': name} for row in repeated)
                    relation_predictions[name] = relation_predictions.get('minus_pc1', {})
                    continue
                projected = project(original, mean, name, bases[name])
                if name == PRIMARY:
                    states_by_condition[name] = projected
                context = dict(aggregation=aggregation, carrier=carrier, condition=name)
                states = normalize(projected[state]) if len(state) else projected[state]
                outcome = readout(states, panel.operations[state], panel.discovery[state], panel.families[state], args.seed)
                if outcome is not None:
                    for result, metric_name in [('linear', 'state_linear_bacc'), ('cluster', 'state_cluster_purity')]:
                        record(metric_name, report_ratio(outcome[result], outcome['families'], rng, args.bootstrap,
                                                         strata=outcome['labels'] if result == 'linear' else None), **context)
                    record('state_label_coverage', report_ratio(outcome['train_label_coverage'], outcome['families'], rng, args.bootstrap), **context)
                    if name == PRIMARY and carrier == 'native':
                        for cluster_id in np.unique(outcome['cluster_id']):
                            members = np.flatnonzero(outcome['cluster_id'] == cluster_id)
                            members = members[np.argsort(outcome['distances'][members, cluster_id])]
                            used = set()
                            for member in members:
                                node = state[outcome['test'][member]]
                                if panel.families[node] in used:
                                    continue
                                used.add(panel.families[node])
                                examples.append(dict(**attributes, **context, cluster=int(cluster_id), family=panel.families[node],
                                                     id=panel.ids[node][0], step_id=panel.ids[node][1],
                                                     distance=float(outcome['distances'][member, cluster_id]),
                                                     operation=panel.operations[node], text=panel.texts[node]))
                                if len(used) == 3:
                                    break
                relation_predictions[name] = {}
                for matching_type, (indices, negatives) in matches.items():
                    positives = edges[indices]
                    if len(positives) < 2 * MIN_EDGE_FAMILIES:
                        continue
                    train, families = panel.discovery[positives[:, 1]], panel.families[positives[:, 1]]
                    if min(len(np.unique(families[train])), len(np.unique(families[~train]))) < MIN_EDGE_FAMILIES:
                        continue
                    edge_vectors = relation_rows(projected, np.concatenate((positives, negatives)))
                    labels = np.repeat(['edge', 'nonedge'], len(indices))
                    outcome = readout(edge_vectors, labels, np.tile(train, 2), np.tile(families, 2), args.seed)
                    if outcome is None:
                        continue
                    relation_predictions[name][matching_type] = outcome
                    for result, metric_name in [('linear', 'relation_linear_bacc'), ('cluster', 'relation_cluster_purity')]:
                        record(metric_name, report_ratio(outcome[result], outcome['families'], rng, args.bootstrap,
                                                         strata=outcome['labels'] if result == 'linear' else None),
                               match=matching_type, **context)
            for rank in RANKS:
                top, random = f'minus_top_{rank}', f'minus_rand_{rank}'
                for mode, top_outcome in relation_predictions.get(top, {}).items():
                    random_outcome = relation_predictions.get(random, {}).get(mode)
                    if random_outcome is not None:
                        delta = top_outcome['linear'].astype(float) - random_outcome['linear']
                        record('top_minus_random_relation_bacc', report_ratio(delta, top_outcome['families'], rng, args.bootstrap,
                                                                              strata=top_outcome['labels']),
                               aggregation=aggregation, carrier=carrier, rank=rank, match=mode)
            if carrier == 'native':
                projected = states_by_condition[PRIMARY]
                context = dict(aggregation=aggregation, carrier=carrier, condition=PRIMARY)

                def primary_metric(metric, values, **extra):
                    record(metric, values, **context, **extra)

                rank_metrics(projected, cohorts, rng, args.bootstrap, primary_metric)
                train = panel.discovery[state]
                state_assign = assignment(normalize(projected[state]) if len(state) else projected[state],
                                          train, panel.families[state], args.seed)
                primary_metric('state_reuse', report_ratio(state_assign[~train] >= 0, panel.families[state][~train], rng, args.bootstrap))
                edge_assign = assignment(relation_rows(projected, edges), panel.discovery[edges[:, 1]],
                                         panel.families[edges[:, 1]], args.seed)
                path_metrics(edge_assign, edges, gaps, paths, panel, args.shuffles, rng, args.bootstrap, primary_metric)
    domain_checks = domain_transfer(panel, vectors, edges, matches, state, args, rng, record) if layer in args.domain_layers else []
    return {'layer': layer, 'pca_discovery_token_count': len(vectors['pca_fit']), 'pca_explained_energy': explained,
            'causal_edges': len(edges), 'noncausal_edges_excluded': noncausal,
            'state_steps': len(state), 'h1_eligible_operation_cohorts': len(cohorts),
            'path_count': {str(hops): len(rows) for hops, rows in paths.items()}, 'domain_transfer': domain_checks}


def write_csv(path, rows, base_fields=()):
    fields = list(dict.fromkeys((*base_fields, *(key for row in rows for key in row))))
    with path.open('x', newline='') as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True, help='Directory with L00.npz, L01.npz, ...')
    parser.add_argument('--layers', nargs='+', type=int)
    parser.add_argument('--domain-layers', nargs='+', type=int, default=[],
                        help='Run additional strict domain-transfer comparisons on these analyzed layers')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--dictionary', choices=('a22', 'qwenscope'),
                        help='Readout dictionary label for the reconstruction arrays')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1130)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--shuffles', type=int, default=256)
    args = parser.parse_args()
    if args.dictionary is None:
        args.dictionary = 'a22' if args.model in ('qwen06', 'Qwen3-0.6B-Base') else 'qwenscope'
    panel = Panel.read(args.panel)
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = ('representation_metrics.csv', 'edge_matching.csv', 'h1_cohorts.csv', 'cluster_examples.csv', 'representation_manifest.json')
    if any((args.output / name).exists() for name in outputs):
        parser.error('Output dir already contains an analysis result')
    paths = [args.features / f'L{layer:02d}.npz' for layer in args.layers] if args.layers else sorted(args.features.glob('L[0-9][0-9].npz'))
    if not paths:
        parser.error('No layer feature files')
    metrics, matches, cohort_rows, examples, layers = [], [], [], [], []
    with threadpool_limits(limits=args.threads):
        for path in paths:
            layer = int(path.stem[1:])
            print(f'[representation] {args.dataset} {args.model} L{layer:02d}', flush=True)
            vectors = read_vectors(path, panel)
            details = analysis_rows(layer, panel, vectors, args, metrics, matches, cohort_rows, examples)
            details['source'] = str(path.resolve())
            layers.append(details)
    for name, data in zip(outputs[:4], (metrics, matches, cohort_rows, examples)):
        write_csv(args.output / name, data, ('dataset', 'model', 'layer'))
    manifest = {'panel': str(args.panel.resolve()), 'panel_sha256': hashlib.sha256(args.panel.read_bytes()).hexdigest(),
                'features': str(args.features.resolve()), 'dataset': args.dataset, 'model': args.model,
                'dictionary': args.dictionary,
                'layers': layers, 'n_docs': len(panel.document_nodes), 'n_steps': len(panel.texts),
                'n_families': {'discovery': len(set(panel.families[panel.discovery])),
                               'holdout': len(set(panel.families[~panel.discovery]))},
                'pca_ranks': RANKS, 'primary_condition_h1_h2': PRIMARY, 'discovery_fit': True,
                'seed': args.seed, 'bootstrap_draws': args.bootstrap, 'shuffle_draws': args.shuffles,
                'h1_bootstrap': 'family bootstrap of jackknife-linearized rank; shared weights across paired cohorts',
                'h2_radius': '95th-percentile discovery distance against leave-family-out cluster centroid',
                'lexical_jaccard_tolerance': LEXICAL_TOLERANCE}
    with (args.output / outputs[-1]).open('x') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
