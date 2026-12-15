"""Family-bootstrap summaries and out-of-family head selection."""
from collections import Counter, defaultdict
import hashlib

import numpy as np

from proof_cases import BASE, OUT, content, save_csv, save_jsonl
from representation_analysis import report_ratio


def metric(rows, key, values, families, **fields):
    average, low, high, n, n_family = report_ratio(values, families, np.random.default_rng(440), 1000)
    rows.append(dict(metric=key, mean=average, ci_low=low, ci_high=high, n=n, families=n_family, **fields))


def delta(row, cond):
    return row['conditions'][cond]['delta']


def signed_head(row, item):
    base, flip = delta(row, 'orig'), delta(row, 'flip_premise')
    forward = item['orig_donor_flip'] - base
    backward = flip - item['flip_donor_orig']
    return (forward + backward) / 2


def group_families(rows):
    return [r['family'] for r in rows]


def identity(i):
    return i['layer'], i['head']


def load(path):
    return content(path) if path.exists() else []


def gate1(model, rows, metrics, cases):
    controls = [r for r in rows if r['group'] == 'correct' and 'match' in cases[r['id']]]
    cutoff = 0.25 * float(np.median([r['sensitivity'] for r in controls])) if controls else 0
    result = []
    for row in rows:
        cond = row['conditions']
        sensitivity = row['sensitivity']
        label = ('Type I' if sensitivity > max(0, cutoff) else 'Type II' if sensitivity <= 0 else 'weak_positive')
        result.append(dict(id=row['id'], model=model, family=row['family'], group=row['group'],
                           match=cases[row['id']].get('match'),
                           distance_mismatch=cases[row['id']]['distance_mismatch'],
                           decision_tokens=row['decision_tokens'],
                           type=label if row['group'] == 'wrong' else 'reference',
                           cutoff=cutoff, sensitivity=sensitivity,
                           **{f'{c}_delta': outcome['delta'] for c, outcome in cond.items()},
                           **{f'{c}_prob': outcome['relative_gold'] for c, outcome in cond.items()}))
    for group in ('wrong', 'correct'):
        selected = [r for r in result if r['group'] == group]
        if not selected:
            continue
        family = group_families(selected)
        metric(metrics, 'premise_sensitivity', [r['sensitivity'] for r in selected], family, model=model, group=group)
        metric(metrics, 'directional_flip', [r['orig_delta'] - r['flip_premise_delta'] for r in selected],
               family, model=model, group=group)
        if group == 'wrong':
            for label in ('Type I', 'Type II', 'weak_positive'):
                metric(metrics, label, [r['type'] == label for r in selected], family, model=model, group=group)
    matches = defaultdict(dict)
    for row in result:
        if row['match']:
            matches[row['match']][row['group']] = row
    for caliper in (0, 4, 8, 999):
        diffs, fam = [], []
        for pair in matches.values():
            if len(pair) != 2:
                continue
            wrong, correct = pair['wrong'], pair['correct']
            a, b = cases[wrong['id']], cases[correct['id']]
            if abs(a['premise_dist'][model]-b['premise_dist'][model]) <= caliper:
                diffs.append(wrong['sensitivity']-correct['sensitivity'])
                fam.append('|'.join(sorted([wrong['family'], correct['family']])))
        metric(metrics,'wrong_minus_correct_S',diffs,fam,model=model,group='matched',distance_caliper=caliper)
    return result


def rank_heads(scan, omitted=None):
    scores = defaultdict(list)
    for row in scan:
        if row['family'] == omitted:
            continue
        if abs(delta(row, 'flip_premise')-delta(row, 'orig')) < 0.25:
            continue
        direction = np.sign(delta(row, 'flip_premise')-delta(row, 'orig'))
        for head in row['heads']:
            scores[identity(head)].append(direction * signed_head(row, head))
    return sorted(scores, key=lambda coord: (-np.mean(scores[coord]), *coord))


def head_metrics(model, scan, metrics, assignments, head_raw, cases):
    scan = [row for row in scan if row['heads']]
    if not scan:
        return
    consensus = rank_heads(scan)[:8]
    families = set(group_families(scan))
    ranking = {f: rank_heads(scan, f) for f in families}
    selected = []
    for row in scan:
        orig = delta(row, 'orig')
        flip = delta(row, 'flip_premise')
        total = flip - orig
        effect = {identity(h): signed_head(row, h) for h in row['heads']}
        attn = {identity(h): h for h in row['attention']}
        ranked = ranking[row['family']]
        top = ranked[:8]
        chosen = set(top)
        rr = np.random.default_rng(int.from_bytes(hashlib.sha256(row['id'].encode()).digest()[:4], 'big'))
        available = defaultdict(list)
        for l, h in sorted(effect):
            if (l, h) not in chosen:
                available[l].append((l, h))
        control = []
        for l, h in top:
            pool = [coord for coord in available[l] if coord not in control]
            if not pool:
                pool = [coord for coord in sorted(effect) if coord not in chosen and coord not in control]
            control.append(pool[rr.integers(len(pool))])
        assignments.append(dict(model=model, id=row['id'], family=row['family'], crossfit_heads=top,
                                same_layer_control=control, full_rank_heads=consensus))
        for h in row['heads']:
            k = identity(h)
            q = attn.get(k, {})
            head_raw.append(dict(model=model, id=row['id'], family=row['family'], group=row['group'], **h,
                                 total_flip=total, bidirectional_transfer=effect[k],
                                 recovery=effect[k] / total if abs(total) >= .25 else None,
                                 crossfit_top8=k in chosen, random_same_layer=k in control,
                                 **{f'nonfirst_attention_{key}': q.get(key) for key in ('premise','irrelevant','function')}))
        if not top or abs(total) < 0.25:
            continue
        direction = np.sign(total)
        aligned = {coord: direction * x for coord, x in effect.items()}
        denom = sum(max(0, x) for x in aligned.values())
        comparator = {k: [g for g in effect if g[0] == k[0] and g not in chosen] for k in top}
        def contrast(which, baseline):
            if not all(attn.get(k, {}).get(which) is not None for k in top):
                return None
            return np.mean([attn[k][which] - np.mean([attn[g][which] for g in groups])
                            for k, groups in zip(top, baseline) if groups
                            and all(attn.get(g, {}).get(which) is not None for g in groups)])
        selected.append(dict(
            family=row['family'], group=row['group'],
            top8_transfer=float(np.mean([aligned[k] for k in top])),
            random8_transfer=float(np.mean([aligned[k] for k in control])),
            top8_share=sum(max(0, aligned[k]) for k in top) / denom if denom else 0,
            random8_share=sum(max(0, aligned[k]) for k in control) / denom if denom else 0,
            premise_head_advantage=contrast('premise', list(comparator.values())),
            irrelevant_head_advantage=contrast('irrelevant', list(comparator.values())),
            local_head_advantage=contrast('function', list(comparator.values())),
            distance_mismatch=cases[row['id']].get('distance_mismatch')))
    if not selected:
        return
    for sample_name, dataset in [('all', selected), ('wrong', [r for r in selected if r['group'] == 'wrong']),
                                 ('reference', [r for r in selected if r['group'] == 'correct'])]:
        families = [r['family'] for r in dataset]
        for k in ('top8_transfer', 'random8_transfer', 'top8_share', 'random8_share'):
            metric(metrics, k, [r[k] for r in dataset], families, model=model, group=sample_name)
        metric(metrics, 'top8_minus_random_share', [r['top8_share'] - r['random8_share'] for r in dataset],
               families, model=model, group=sample_name)
        metric(metrics, 'top8_minus_random_transfer', [r['top8_transfer'] - r['random8_transfer'] for r in dataset],
               families, model=model, group=sample_name)
        for key in ('premise_head_advantage','irrelevant_head_advantage','local_head_advantage'):
            subset = [r for r in dataset if r[key] is not None and np.isfinite(r[key])]
            metric(metrics, key, [r[key] for r in subset], group_families(subset), model=model, group=sample_name)
        for caliper in (0, 8, 16, 999):
            subset = [r for r in dataset if r['distance_mismatch'] <= caliper and
                      all(r[k] is not None and np.isfinite(r[k])
                          for k in ('premise_head_advantage','irrelevant_head_advantage'))]
            metric(metrics, 'head_premise_minus_irrelevant_advantage',
                   [r['premise_head_advantage']-r['irrelevant_head_advantage'] for r in subset],
                   group_families(subset), model=model, group=sample_name, distance_caliper=caliper)


def main():
    stats, results, assigns, heads, natural = [], [], [], [], []
    cases = {r['id']: r for r in content(OUT / 'proofwriter_verified.jsonl')}
    for model in BASE:
        base = [r for r in load(OUT / f'proofwriter_{model}_base.jsonl') if r['id'] in cases]
        scan = [r for r in load(OUT / f'proofwriter_{model}_scan.jsonl') if r['id'] in cases]
        if base:
            results += gate1(model, base, stats, cases)
        if scan:
            head_metrics(model, scan, stats, assigns, heads, cases)
        for source in ('literal','verbal','audit'):
            for r in load(OUT / f'open{source}_{model}_base.jsonl'):
                natural.append(dict(id=r['id'], model=model, source=source, family=r['family'],
                                    correct=delta(r,'orig') > 0, sensitivity=r['sensitivity'],
                                    **{f'{k}_delta': v['delta'] for k, v in r['conditions'].items()}))
    save_csv(OUT / 'premise_sensitivity.csv', results)
    save_csv(OUT / 'head_patches.csv', heads)
    save_csv(OUT / 'core_metrics.csv', stats)
    save_csv(OUT / 'natural_candidate_scores.csv', natural)
    save_jsonl(OUT / 'head_assignments.jsonl', assigns)
    print(Counter((r['model'], r['type']) for r in results))
    print([r for r in stats if r['group']=='all' and r['metric'].startswith('top8_minus')])
    print(Counter((r['model'],r['correct']) for r in natural))


if __name__ == '__main__':
    main()
