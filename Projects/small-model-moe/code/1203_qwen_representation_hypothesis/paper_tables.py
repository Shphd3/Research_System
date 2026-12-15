"""Collect paired source-level tail coverage, tail membership drift, and data identity."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path('/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis')
ARMS = ('qwen3', 'qwen35')
METHODS = ('token_ppmi', 'token_ppmi_doc')


def write(path, rows):
    with path.open('w') as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def load_sources(folder):
    with (folder / 'document_provenance.csv').open() as stream:
        return {int(r['doc']): int(r['source_index']) for r in csv.DictReader(stream)}


def coverage_by_source(routing, data, model, scale):
    sources = load_sources(data)
    file = routing / f'{model}_coverage_raw.npz'
    if not file.is_file():
        return []
    output = []
    with np.load(file) as raw:
        ds = raw['docs']
        labels = np.array([sources[int(i)] for i in ds])
        rng = np.random.default_rng(533)
        for source in np.unique(labels):
            mask = labels == source
            n = int(mask.sum())
            boot = rng.integers(n, size=(700, n))
            for tail in ('refit','frozen','expanded'):
                k = tail + '__total'
                if k not in raw:
                    continue
                w = raw[k][0, mask]
                for method in METHODS:
                    k = f'{tail}__{method}__'
                    if k+'hidden' not in raw:
                        continue
                    real = raw[k+'hidden'][0,1,mask]
                    random = raw[k+'membership_random'][0,1,mask]
                    delta = (real-random)[boot].sum(axis=1) / w[boot].sum(axis=1).clip(1e-10)
                    lo, hi = np.quantile(delta, [.025,.975])
                    output.append(dict(scale=scale,split=routing.name,source_index=int(source),model=model,
                                       tail_set=tail, method=method, docs=n, tail_energy=float(w.sum()),
                                       top2_coverage=float(real.sum()/w.sum()),
                                       top2_random=float(random.sum()/w.sum()), gap=float((real-random).sum()/w.sum()),
                                       gap_low=float(lo),gap_high=float(hi)))
    return output


def tail_drift(routing, model, scale):
    current = routing / f'{model}_labels.npz'
    pilot = ROOT / 'routing' / 'pilot' / f'{model}_labels.npz'
    if not current.is_file():
        return None
    with np.load(current) as now, np.load(pilot) as prev:
        past, present = prev['tail_refit'].astype(bool), now['tail_refit'].astype(bool)
        freq = now['event_counts']
        n_doc = now['doc_counts']
        support = (freq >= 20) & (n_doc >= 10)
        intersection = (past & present).sum()
        return dict(scale=scale,model=model,discovery_docs=len(now['discovery_docs']),
                    pilot_tail=int(past.sum()),refit_tail=int(present.sum()),
                    intersection=int(intersection),jaccard=float(intersection/(past|present).sum()),
                    new_tail=int((present & ~past).sum()),
                    old_tail_now_high=int((past & ~present & support & ~now['shared'].astype(bool)).sum()),
                    old_tail_now_shared=int((past & now['shared'].astype(bool)).sum()),
                    old_tail_low_support=int((past & ~support & ~now['shared'].astype(bool)).sum()))


def main():
    out = ROOT / 'paper_tables'
    out.mkdir(exist_ok=True)
    thresholds, coverage, samples = [], [], []
    for scale in ('pilot','scale_1536','scale_8192'):
        data = ROOT if scale == 'pilot' else ROOT / scale
        routing = ROOT / 'routing' / scale
        if (data/'paired_activation_audit.json').is_file():
            counts = json.loads((data/'paired_activation_audit.json').read_text())
            for split, record in counts.items():
                if isinstance(record,dict) and 'documents' in record:
                    samples.append(dict(scale=scale,split=split,docs=record['documents'],
                                        source0=record['source_distribution'].get('0',0),
                                        source1=record['source_distribution'].get('1',0),
                                        source2=record['source_distribution'].get('2',0),
                                        inherited_1126=record['seen_in_named_1126_cohorts'],
                                        pilot_repeats=record['pilot_repeats']))
        for model in ARMS:
            cohort = tail_drift(routing, model, scale)
            if cohort:
                thresholds.append(cohort)
            coverage += coverage_by_source(routing,data,model,scale)
            coverage += coverage_by_source(routing/'fresh_independent',data,model,scale)
    for file, rows in [('scale_counts.csv',samples),('tail_membership_drift.csv',thresholds),
                       ('source_stratified_coverage.csv',coverage)]:
        if rows:
            write(out/file,rows)


if __name__ == '__main__':
    main()
