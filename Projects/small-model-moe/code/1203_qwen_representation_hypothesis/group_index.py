"""Join measured Qwen grouping rounds and check public tables against per-document data."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from group_fit import ROOT
from group_score import METRICS, TOP_K, summary


def verify_scores(frame, raw):
    for case in frame.itertuples(index=False):
        prefix = f'{case.tail_set}__{case.method}__'
        metric_id = METRICS.index(case.metric)
        top_id = list(TOP_K).index(case.k)
        if case.control.startswith('hidden_minus_'):
            other = {'hidden_minus_membership':'membership_random',
                     'hidden_minus_group_random':'full_group_random',
                     'hidden_minus_load':'load_random'}[case.control]
            counts = raw[prefix+'hidden'] - raw[prefix+other]
        else:
            counts = raw[prefix+case.control]
        denom = raw[f'{case.tail_set}__total'][metric_id].sum()
        assert np.isclose(denom, case.denominator, rtol=1e-9)
        value = counts[metric_id, top_id].sum() / denom if denom else np.nan
        assert np.isclose(value, case.score, rtol=1e-8, equal_nan=True)
    totals = frame.pivot(index=['method', 'metric', 'tail_set', 'k'], columns='control', values='score')
    assert np.all(totals.hidden <= totals.oracle+1e-8)
    assert np.all(totals.oracle <= totals.all_groups+1e-8)


def joined(base, verify):
    indexed = []
    cohorts = []
    validations = []
    for directory in ('pilot','scale_1536','scale_8192','scale_8192_k32'):
        for model in ('qwen3','qwen35'):
            home = base / directory
            labels_path = home / f'{model}_labels.npz'
            if not labels_path.exists():
                continue
            with np.load(labels_path) as labels:
                count_frozen = int(labels['tail_frozen'].sum())
                count_refit = int(labels['tail_refit'].sum())
                intersect = int((labels['tail_frozen'] & labels['tail_refit']).sum())
                manifest = ROOT / directory.removesuffix('_k32') / 'extraction_manifest.json'
                per_doc = 64
                if manifest.exists():
                    per_doc = json.loads(manifest.read_text())['tokens_per_document']
                token_positions = len(labels['discovery_docs'])*per_doc
                rates = labels['event_counts']/token_positions
                frozen_median = np.median(rates[labels['tail_frozen']])
                refit_low, refit_median, refit_high = np.quantile(rates[labels['tail_refit']], [.1,.5,.9])
                cohorts.append(dict(round=directory, model=model, n_groups=int(labels['n_groups']),
                                    discovery_docs=len(labels['discovery_docs']),
                                    discovery_token_positions=token_positions,
                                    frozen=count_frozen, refit=count_refit, common=intersect,
                                    refit_not_in_frozen=count_refit-intersect,
                                    jaccard=intersect / (count_frozen+count_refit-intersect),
                                    frozen_median_hit_rate=frozen_median, refit_10th_hit_rate=refit_low,
                                    refit_median_hit_rate=refit_median, refit_90th_hit_rate=refit_high))
            for split, path in (('fresh', home), ('fresh_independent', home/'fresh_independent')):
                score_path = path / f'{model}_coverage.csv'
                if not score_path.exists():
                    continue
                f = pd.read_csv(score_path)
                if verify:
                    with np.load(path / f'{model}_coverage_raw.npz') as raw:
                        verify_scores(f, dict(raw.items()))
                    validations.append(dict(round=directory, split=split, model=model, rows=len(f),
                                            holdout_docs=int(f.n_docs.iloc[0]),
                                            score_file=str(score_path.relative_to(base))))
                f.insert(0, 'split', split)
                f.insert(0, 'round', directory)
                indexed.append(f)
    pd.DataFrame(cohorts).to_csv(base / 'round_cohort_membership.csv', index=False)
    pd.concat(indexed, ignore_index=True).to_csv(base / 'round_coverage_index.csv', index=False)
    if verify:
        scripts = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(Path(__file__).resolve().parent.glob('group_*.py'))}
        audit = dict(raw_reaggregation=validations, replayed_rows=sum(p['rows'] for p in validations),
                     checked=['per-document source fraction', 'same denominator', 'hidden <= oracle <= all groups'],
                     script_sha256=scripts)
        (base/'coverage_reaggregation_audit.json').write_text(json.dumps(audit,indent=2)+'\n')


def common_panel(base):
    """Hold evaluation documents fixed when estimating sample-growth trends."""
    results = []
    for model in ('qwen3','qwen35'):
        with np.load(base/'pilot'/f'{model}_coverage_raw.npz') as f:
            common = f['docs']
        generator = np.random.default_rng(22399)
        bootstrap = generator.poisson(1, size=(1000,len(common)))
        for round_name in ('pilot','scale_1536','scale_8192','scale_8192_k32'):
            path = base/round_name/f'{model}_coverage_raw.npz'
            if not path.exists():
                continue
            with np.load(path) as f:
                raw = dict(f.items())
            index = {d:i for i,d in enumerate(raw['docs'])}
            if not set(common).issubset(index):
                continue
            positions = np.array([index[d] for d in common])
            for method in ('token_ppmi','token_ppmi_doc'):
                for cohort in ('refit','frozen','expanded'):
                    source = 'refit' if round_name == 'pilot' and cohort == 'frozen' else cohort
                    prefix = f'{source}__{method}__'
                    if prefix+'hidden' not in raw:
                        continue
                    denom = raw[f'{source}__total'][0, positions]
                    for k_idx,k in enumerate(TOP_K):
                        for control in ('hidden','oracle','all_groups','membership_random','hidden_minus_membership'):
                            if control == 'hidden_minus_membership':
                                val = raw[prefix+'hidden'][0,k_idx] - raw[prefix+'membership_random'][0,k_idx]
                            else:
                                val = raw[prefix+control][0,k_idx]
                            est,low,high = summary(val[positions], denom, bootstrap)
                            results.append(dict(round=round_name, model=model, method=method, tail_set=cohort,
                                                control=control, k=k, score=est, ci_low=low, ci_high=high,
                                                denominator=denom.sum(), n_docs=len(positions)))
    pd.DataFrame(results).to_csv(base/'common_panel_coverage.csv', index=False)


if __name__ == '__main__':
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'routing'
    joined(directory, verify=True)
    common_panel(directory)
