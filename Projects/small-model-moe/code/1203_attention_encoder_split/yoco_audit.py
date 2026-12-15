"""Audit a frozen Qwen3-8B SAE dataset and the separate YOCO narrative, without importing archive code."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
from scipy.stats import hypergeom


class Archive:
    def __init__(self, path):
        self.archive = ZipFile(path)

    def read(self, suffix):
        names = [n for n in self.archive.namelist() if n.endswith('/' + suffix)]
        if len(names) != 1:
            raise ValueError(f'Ambiguous or missing file {suffix}')
        return self.archive.read(names[0])

    def rows(self, suffix):
        return list(csv.DictReader(io.StringIO(self.read(suffix).decode('utf-8-sig'))))

    def json(self, suffix):
        return json.loads(self.read(suffix))

    def tar(self, suffix):
        return tarfile.open(fileobj=io.BytesIO(self.read(suffix)))


def held_word_summaries(archive, tar, arms):
    # Rediscover candidate class and apply original per-word discovery thresholds before FDR.
    d = {}
    pvalues = []
    for arm in arms:
        with np.load(io.BytesIO(tar.extractfile('atlas_' + arm + '.npz').read()), allow_pickle=False) as a:
            discover = (a['natural_D'] >= 20) & (a['auc_D'] >= .75) & (a['pos_D'] >= 4) & (a['neg_D'] <= 12)
            assert np.array_equal(discover, a['discover_ok'])
            pvalues.append(np.where(discover, hypergeom.sf(a['pos_T'] - 1, 48, a['pos_T'] + a['neg_T'], 8), 1.))
            d[arm] = discover & (a['auc_T'] >= .75) & (a['pos_T'] >= 4) & (a['neg_T'] <= 12)
    values = np.concatenate(pvalues)
    order = np.argsort(values)
    q = np.empty_like(values)
    ascending = values[order] * len(values) / np.arange(1, len(values) + 1)
    q[order] = np.minimum(1., np.minimum.accumulate(ascending[::-1])[::-1])
    reports = {}
    for arm, corrected in zip(arms, np.split(q,len(arms))):
        rows = archive.rows('atlas/' + arm + '_8196.csv')
        assert [int(row['feature']) for row in rows] == list(range(8196))
        passed = d[arm] & (corrected <= .05)
        assert np.array_equal(passed, [int(row['passed_held_words']) for row in rows])
        natural = [r for r in rows if float(r['BH_q_natural']) <= .05]
        reports[arm] = {'features': len(rows), 'cross_word_pass': int(passed.sum()),
                        'cross_word_by_class': dict(Counter(rows[int(i)]['candidate_category'] for i in np.flatnonzero(passed))),
                        'natural_bh_pass': len(natural)}
    return reports


def census(archive):
    sources = ['census/main.json', 'census/supplement.json']
    records = [r for source in sources for r in archive.json(source)]
    seen, dose_ids, natural_ids = set(), set(), set()
    family = defaultdict(lambda: defaultdict(set))
    for r in records:
        fid = int(r['f'])
        seen.add(fid)
        dose = r['mono'] >= 24 and r['ratio'] >= 1.5 and r['foil_wins'] >= 24
        assert dose == r['pass_dose']
        if dose:
            family[r['family']]['dose'].add(fid)
            dose_ids.add(fid)
        for key in ('next', 'recent'):
            val = r[key]
            ok = (val['q'] is not None and val['n'] >= 24 and val['delta'] >= .1 and val['q'] <= .05 and
                  val['positive'] >= 8 and val['reductions'] >= .75 * val['positive'] and val['ablation_fold'] >= 1.2)
            if dose and ok:
                natural_ids.add(fid)
                family[r['family']]['natural'].add(fid)
    examples = archive.rows('census/自然原文词义逐项核对.csv')
    groups = defaultdict(list)
    for row in examples:
        groups[(int(row['f']), row['label'])].append(row['sense'])
    assert all(len(v) == 10 for v in groups.values())
    clear = sorted({i for (i, _), values in groups.items() if values.count('Y') >= 8})
    idx = archive.rows('最终层索引.csv')
    assert dose_ids == {int(r['feature']) for r in idx if r['概率干预门槛'] == '1'}
    assert natural_ids == {int(r['feature']) for r in idx if r['自然复核门槛'] == '1'}
    assert clear == sorted(int(r['feature']) for r in idx if r['词义明确门槛'] == '1')
    old = {int(r['feature']) for r in idx if r['早期跨词通过'] == '1'}
    return {'final_dictionary_size': len(idx), 'unique_dose_tested': len(seen), 'output_dose': len(dose_ids),
            'dose_and_natural': len(natural_ids), 'sense_records': len(examples), 'sense_labels': len(groups),
            'clear_sense_ids': clear, 'with_older_cross_word': sorted(natural_ids & old),
            'family_unique_counts': {f: {s: len(v) for s,v in stages.items()} for f,stages in family.items()}}


def dog(archive):
    cases = json.loads(gzip.decompress(archive.read('dog/data/cases.json.gz')))
    trials = defaultdict(lambda: [0, 0])
    with archive.tar('dog/data/primary_results.tar.gz') as tar:
        for m in tar.getmembers():
            if not m.name.endswith('.npz'):
                continue
            with np.load(io.BytesIO(tar.extractfile(m).read()), allow_pickle=False) as table:
                for case, pos, activation in zip(table['case'], table['position'], table['act']):
                    row = cases[int(case)]
                    if row['cohort'] in ('new_example', 'new_spelling') and int(pos) == row['positions'][-1]:
                        t = trials[(row['cohort'], row['label'])]
                        t[0] += int(activation > 0)
                        t[1] += 1
    raw = archive.rows('dog/report/犬类用法逐对核查.csv')
    literal = [r for r in raw if r['usage'] == 'literal_canine' and r['single'] == 'True' and r['label'] == 'positive']
    return {'cohort_label_active_and_n': {':'.join(k): v for k, v in trials.items()},
            'literal_exact_pairs': len(literal), 'positive_native_dog_probability_percent': 100 * np.mean([float(r['native_dog']) for r in literal]),
            'positive_zero_dog_probability_percent': 100 * np.mean([float(r['zero_dog']) for r in literal])}


def compare_pairs(tar, arm, metadata):
    buf = io.BytesIO(tar.extractfile('atlas_' + arm + '.npz').read())
    with np.load(buf, allow_pickle=False) as a:
        candidates = np.flatnonzero(a['discover_ok'])
        label = a['label'][candidates]
        z = np.zeros((len(metadata), 8196), dtype=bool)
        np.put_along_axis(z, a['probe_i'].astype(int), a['probe_a'] > 0, axis=1)
    ids = {s: [r['id'] for r in metadata if r.get('kind') == 'category' and r['split'] == s] for s in ['D','T']}
    freq = z[np.ix_(ids['D'], candidates)].mean(axis=0)
    held = z[np.ix_(ids['T'], candidates)].astype(float)
    centered = held - held.mean(0)
    condition = [(metadata[i]['label'], metadata[i]['template']) for i in ids['T']]
    residual = held.copy()
    for c in set(condition):
        selected = np.array([v == c for v in condition])
        residual[selected] -= residual[selected].mean(0)
    triples = []
    for i in range(len(candidates)):
        same = np.flatnonzero((label == label[i]) & (np.arange(len(candidates)) != i))
        other = np.flatnonzero(label != label[i])
        if not len(same) or not len(other):
            continue
        pos = same[np.argmin(abs(freq[same] - freq[i]))]
        neg = other[np.argmin(abs(freq[other] - freq[pos]))]
        triples.append((i,pos,neg))
    def aggregate(rows):
        if not len(rows):
            return {}
        i,p,n = np.array(rows).T
        metrics = {}
        for name, features in [('joint',held), ('excess_joint',centered), ('within_condition_cov',residual)]:
            stats = [(features[:,i] * features[:,peer]).mean() for peer in (p,n)]
            metrics[name] = {'same': stats[0], 'different': stats[1], 'same_minus_different_pp': 100*(stats[0]-stats[1])}
        metrics['mean_abs_development_partner_prevalence_gap_pp'] = 100 * abs(freq[p]-freq[n]).mean()
        return metrics
    each = {str(int(k)): aggregate([r for r in triples if label[r[0]] == k]) for k in np.unique(label)}
    combined = aggregate(triples)
    macro = {key: float(np.mean([v[key]['same_minus_different_pp'] for v in each.values() if key in v]))
             for key in ('joint','excess_joint','within_condition_cov') if combined}
    return {'discovery_only_candidates': len(candidates), 'n_anchors': len(triples), 'available_labels': len(each),
            'discover_prompts': len(ids['D']), 'held_prompts': len(ids['T']), 'unique_held_words':
            len({metadata[i]['cue'] for i in ids['T']}), 'aggregate': combined, 'label_balanced_deltas_pp': macro,
            'label_indexed': each, 'triples_anchor_same_different_id': [[int(candidates[j]) for j in r] for r in triples]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    archive = Archive(args.zip)
    arms = ('layer', 'kv5', 'h22', 'final')
    with archive.tar('atlas/semantic_8196.tar.gz') as tar:
        metadata = json.load(tar.extractfile('probes.json'))['rows']
        pairs = {arm: compare_pairs(tar, arm, metadata) for arm in arms}
        atlas = held_word_summaries(archive, tar, arms)
    audit = {'archive_sha256': hashlib.sha256(args.zip.read_bytes()).hexdigest(), 'archive_member_count':
             len(archive.archive.namelist()), 'atlas': atlas,
             'census': census(archive), 'example_4383': dog(archive), 'exploratory_activation_pairs': pairs}
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k != 'exploratory_activation_pairs'}, ensure_ascii=False))
    print(json.dumps({arm: [v['n_anchors'],v['aggregate'],v['label_balanced_deltas_pp']] for arm,v in pairs.items()}))


if __name__ == '__main__':
    main()
