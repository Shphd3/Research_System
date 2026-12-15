"""Count held-out routing events directly from archived item predictions on CPU."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from data_panel import ROOT, load_text

SEEDS = (17, 29, 43)
CLUSTERS = ('spherical_raw', 'spherical_centered')
METHODS = ('linear_full', 'linear_question', *CLUSTERS)


def save_csv(path, rows):
    tmp = path.with_suffix('.partial')
    with tmp.open('w', newline='') as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def family_interval(truth):
    """Conditional on this rare wording, resample seeds and matched dossier IDs."""
    rng = np.random.default_rng(1203501)
    nseed, nitem = truth.shape
    ids = rng.integers(nitem, size=(1000, 1, nitem))
    seeds = rng.integers(nseed, size=(1000, nseed, 1))
    boot = truth[seeds, ids].mean(axis=(1, 2))
    return np.quantile(boot, [.025, .975])


def read_predictions(path):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    split = np.array([r['split'] for r in rows])
    fields = {k: np.array([r[k] for r in rows], dtype=np.int32) for k in rows[0] if k != 'split'}
    # The seed dimension is paired over identical rows in each split.
    packed = {}
    for dataset in ('val', 'test'):
        slices = [np.flatnonzero((split == dataset) & (fields['seed'] == s)) for s in SEEDS]
        byseed = [i[np.argsort(fields['row_id'][i])] for i in slices]
        rec = {k: np.stack([v[i] for i in byseed]) for k, v in fields.items()}
        for k in ('row_id', 'family', 'shell', 'gold_answer'):
            assert (rec[k] == rec[k][0]).all()
        assert np.array_equal(rec['row_id'][0], np.arange(len(byseed[0])))
        packed[dataset] = rec
    return packed


def paired_contrasts(packed, pairs):
    """Paired differences computed on the same four rules and the same three seeds."""
    rng = np.random.default_rng(120303)
    bseed = rng.integers(3, size=(1000, 3, 1))
    bfam = rng.integers(4, size=(1000, 1, 4))
    rows = []
    def summarize(split, subset, criterion, delta):
        bootstrap = delta[bseed, bfam].mean((1, 2))
        lo, hi = np.quantile(bootstrap, [.025, .975])
        rows.append(dict(split=split, subset=subset, comparison=criterion, paired_mean=delta.mean(),
                         paired_lo=lo, paired_hi=hi, seed17=delta[0].mean(),seed29=delta[1].mean(),seed43=delta[2].mean()))
    for split, rec in packed.items():
        f = rec['family'][0]; sh = rec['shell'][0]
        for label, mask in [('rare1', sh == 3), ('high16and8', sh < 2)]:
            diff=(rec['linear_full']==f).astype(float) - (rec['linear_question']==f)
            delta=np.stack([diff[:,mask&(f==q)].mean(1) for q in range(4)],axis=1)
            summarize(split,label,'family classification on full prefix minus question alone',delta)
        diff=np.empty((3,4))
        for ix, seed in enumerate(SEEDS):
            for q in range(4):
                ss=[r for r in pairs if r['split']==split and r['seed']==seed and r['rare_family']==q]
                gaps=[]
                for method in CLUSTERS:
                    rates=[]
                    for match in (0,1):
                        cohort=[r for r in ss if r['method']==method and r['same_family']==match]
                        rates.append(sum(v['same_cluster_pairs'] for v in cohort)/sum(v['all_ordered_pairs'] for v in cohort))
                    gaps.append(rates[1]-rates[0])
                diff[ix,q]=gaps[1]-gaps[0]
        summarize(split,'rare1_vs_high16and8','centered minus raw spherical cluster selectivity',diff)
    return rows


def detailed(out):
    packed = read_predictions(out / 'routing_probe_predictions.csv')
    conf, loads, pairs, metrics = [], [], [], []
    for dataset, rec in packed.items():
        family, shell = rec['family'][0], rec['shell'][0]
        scopes = {'all': shell >= 0, 'high16and8': shell < 2, 'rare1': shell == 3}
        scopes.update({f'shell{i}': shell == i for i in range(4)})
        for method in METHODS:
            pred = rec[method]
            for scope, mask in scopes.items():
                for si, seed in enumerate(SEEDS):
                    cross = np.zeros((4, 4), dtype=int)
                    np.add.at(cross, (family[mask], pred[si, mask]), 1)
                    base = dict(split=dataset, subset=scope, method=method, seed=seed)
                    for f in range(4):
                        for k in range(4):
                            conf.append(dict(**base, family=f, prediction=k,
                                             count=int(cross[f, k]), family_items=int(cross[f].sum())))
                    if method in CLUSTERS:
                        counts = cross.sum(0)
                        prob = counts[counts > 0] / counts.sum()
                        entropy = -float((prob * np.log(prob)).sum())
                        for k, count in enumerate(counts):
                            loads.append(dict(**base, cluster=k, count=int(count), total=int(counts.sum()),
                                              fraction=float(count / counts.sum()), entropy_nats=entropy,
                                              normalized_entropy=entropy / np.log(4)))
                if method.startswith('linear'):
                    for f in range(4):
                        correct = pred[:, mask & (family == f)] == f
                        lower, upper = family_interval(correct)
                        metrics.append(dict(split=dataset, subset=scope, method=method, family=f,
                                            items_per_seed=correct.shape[1], correct_seed17=int(correct[0].sum()),
                                            correct_seed29=int(correct[1].sum()), correct_seed43=int(correct[2].sum()),
                                            mean=correct.mean(), paired_item_seed_lo=lower, paired_item_seed_hi=upper))
            if method in CLUSTERS:
                for si, seed in enumerate(SEEDS):
                    for f in range(4):
                        rare = np.bincount(pred[si, (shell == 3) & (family == f)], minlength=4)
                        for other in range(4):
                            for high in (0, 1):
                                common = np.bincount(pred[si, (shell == high) & (family == other)], minlength=4)
                                matches = int(rare @ common)
                                total = int(rare.sum() * common.sum())
                                pairs.append(dict(split=dataset, method=method, seed=seed, rare_family=f,
                                                  frequent_family=other, frequent_shell=high,
                                                  same_family=int(f == other), same_cluster_pairs=matches,
                                                  all_ordered_pairs=total, pair_fraction=matches / total))
    delta = paired_contrasts(packed, pairs)
    save_csv(out / 'routing_method_contrasts.csv', delta)
    save_csv(out / 'routing_family_accuracy.csv', metrics)
    save_csv(out / 'routing_confusion_counts.csv', conf)
    save_csv(out / 'routing_cluster_loads.csv', loads)
    save_csv(out / 'routing_cocluster_pair_counts.csv', pairs)
    report = out / 'data_audit.md'
    base = report.read_text().split('\n## 哪一族最难识别')[0].rstrip()
    family_rows = [v for v in metrics if v['split'] == 'test' and v['method'] == 'linear_full' and v['subset'] == 'rare1']
    sel = next(j for j in json.loads((out / 'case_pairs.json').read_text())['pairs'] if j['family'] == 2)
    docs = load_text('test', root=out)
    common, rare = (docs[sel[k]] for k in ('common_row', 'rare_row'))
    values = packed['test']['linear_full']
    votes = lambda row: '、'.join('F' + str(j) for j in values[:, row['row_id']])
    facts = [line for line in rare['versions']['orig']['text'].splitlines()
             if line == f"{rare['person']} holds the {rare['u']}." or
             (' resist ' in line and ' ' + rare['u'] + ' ' in line)]
    assert len(facts) == 2
    tab = ['| 真实规则族 | 稀有题数 | 答对题数（17 / 29 / 43） | 跨种子平均 |',
           '|---|---:|---:|---:|']
    for r in family_rows:
        tab.append(f"| F{r['family']} | {r['items_per_seed']} | {r['correct_seed17']} / {r['correct_seed29']} / {r['correct_seed43']} | {100*r['mean']:.2f}% |")
    view=next(r for r in delta if r['split']=='test' and r['subset']=='rare1')
    contrast=(f"同一组稀有档案按家族和种子配对，给探针完整前缀相对只给问句，族号分类平均提高 {100*view['paired_mean']:.2f} 个百分点，"
              f"95% 区间为 [{100*view['paired_lo']:.2f}, {100*view['paired_hi']:.2f}] 个百分点。")
    sections = ['## 哪一族最难识别', '\n'.join(tab),contrast,
                f"F2 的检索路径是「人 → 物品 → 防护属性」。在预先选定的两道留出题中，"
                f"{rare['person']} 持有 {rare['u']}，两题原答案都是 {rare['answer']}，关键编辑后都变成 {sel['flip']}。"
                f"高频题 {common['id']} 问「{common['question']}」，三个种子的完整档案探针判为 {votes(common)}。"
                f"稀有题 {rare['id']} 的证据为「{facts[0]}」「{facts[1]}」，问「{rare['question']}」，三个种子判为 {votes(rare)}。"
                "随问法更换，探针把物品防护意图读成了队伍路线。两题分别抽取档案，逐字背景略有不同。",
                '簇编号各随机种子独立，混淆矩阵保留原始编号。每族每种子有 256 道稀有题，每一种高频壳、每族都有 256 道。'
                '同族抽稀有 × 两种高频得到 131,072 对，异族抽稀有 × 其余三族两种高频得到 393,216 对。'
                '每个分子都是这些题对中落入相同簇的实际对数。题对共享题档，统计区间在族和种子上重采样。',
                '[配对方法差及区间](routing_method_contrasts.csv) · [各族正确数与固定模板区间](routing_family_accuracy.csv) · [混淆矩阵整数计数](routing_confusion_counts.csv) · '
                '[各簇负载及熵](routing_cluster_loads.csv) · [同族与异族同簇的分子、分母](routing_cocluster_pair_counts.csv)']
    report.write_text(base + '\n\n' + '\n\n'.join(sections) + '\n')
    return family_rows


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--out', type=Path, default=ROOT)
    print(detailed(arg.parse_args().out))
