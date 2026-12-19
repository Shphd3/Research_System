"""Decompose the sealed E62 panel by causal exact-token suggestions."""
import argparse
import csv
import math
from itertools import combinations
from pathlib import Path
import shutil
import sys

import numpy as np


RUNS = ('e62f', 'e62h', 'e62d')
RULES = ('standard', 'rec_match_half', 'soft_detach')
BUCKETS = ('all', 'common', 'middle', 'tail_first', 'tail_seen')
STATES = ('none', 'hit', 'stale', 'wrong')
LEFT = ('same_left', 'diff_or_missing_left')
START, TOKENS, PER_STEP, SPAN = 1908, 500_000_000, 262144, 2048
STEPS = tuple(range(START, START + 25, 4))


def classify(x, y):
    """Classify the most recent same-token successor and its left neighbor."""
    assert x.ndim == 2 and x.shape == y.shape
    status = np.zeros(x.shape, dtype=np.uint8)
    same_left = np.zeros(x.shape, dtype=bool)
    for d, (inputs, targets) in enumerate(zip(x.tolist(), y.tolist(), strict=True)):
        last, successors = {}, {}
        for t, (token, gold) in enumerate(zip(inputs, targets, strict=True)):
            if t:
                # The transition into x[t] is visible before this prediction.
                successors.setdefault(inputs[t - 1], set()).add(token)
            if token in last:
                j = last[token]
                suggestion = inputs[j + 1]
                status[d, t] = 1 if suggestion == gold else 2 if gold in successors[token] else 3
                same_left[d, t] = j >= 1 and inputs[j - 1] == inputs[t - 1]
            last[token] = t
    return status, same_left


def group_masks(buckets, status, same_left):
    assert status.shape == same_left.shape
    states = {name: status == i for i, name in enumerate(STATES)}
    assert not (buckets['tail_first'] & (states['hit'] | states['stale'])).any()
    groups = {}
    for bucket in BUCKETS:
        whole = buckets[bucket]
        assert whole.shape == status.shape
        groups[bucket, 'total', 'all'] = whole
        for name, mask in states.items():
            selected = whole & mask
            groups[bucket, 'suggestion', name] = selected
            if name == 'none':
                groups[bucket, 'left', name] = selected
            else:
                for label, condition in zip(LEFT, (same_left, ~same_left), strict=True):
                    groups[bucket, 'left', f'{name}_{label}'] = selected & condition
    return groups


def sequence_sums(loss, groups):
    assert loss.shape == next(iter(groups.values())).shape
    assert np.isfinite(loss).all() and (loss >= 0.).all()
    return np.stack([np.where(mask, loss, 0.).sum(axis=1, dtype=np.float64) for mask in groups.values()], axis=1)


def check_partition(values, columns):
    """Check each layer against the total independently, with sequence axes intact."""
    for bucket in BUCKETS:
        total = values[..., columns.index((bucket, 'total', 'all'))]
        for layer in ('suggestion', 'left'):
            indices = [i for i, key in enumerate(columns) if key[:2] == (bucket, layer)]
            np.testing.assert_allclose(values[..., indices].sum(axis=-1), total, atol=1e-10, rtol=1e-12)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def interval(numerator, denominator):
    valid = denominator > 0
    values = numerator[valid] / denominator[valid]
    lo, hi = np.percentile(values, (2.5, 97.5)).tolist() if len(values) else (None, None)
    return lo, hi, int((~valid).sum())


def paired_statistics(delta, counts, columns, weights):
    """Use paired sequence multiplicities for group means and bucket contributions."""
    totals, n = delta.sum(axis=0), counts.sum(axis=0)
    boot_sums, boot_counts = weights @ delta, weights @ counts
    for i, (bucket, layer, group) in enumerate(columns):
        whole = columns.index((bucket, 'total', 'all'))
        mean_lo, mean_hi, mean_empty = interval(boot_sums[:, i], boot_counts[:, i])
        contrib_lo, contrib_hi, contrib_empty = interval(boot_sums[:, i], boot_counts[:, whole])
        yield dict(bucket=bucket, layer=layer, group=group, n=int(n[i]), bucket_n=int(n[whole]),
                   delta_nll_sum=float(totals[i]), delta_nats=ratio(totals[i], n[i]),
                   contribution_nats=ratio(totals[i], n[whole]), mean_lower_95=mean_lo, mean_upper_95=mean_hi,
                   contribution_lower_95=contrib_lo, contribution_upper_95=contrib_hi,
                   draws=len(weights), mean_zero_denominator_draws=mean_empty,
                   contribution_zero_denominator_draws=contrib_empty)


def curve_rows(run, sums, counts, columns):
    n = counts.sum(axis=0)
    totals = sums.sum(axis=1)
    for step, loss in zip(STEPS, totals, strict=True):
        offset = step - START
        for i, (bucket, layer, group) in enumerate(columns):
            yield dict(run=run, step=step, step_delta=offset, tokens_seen=TOKENS + PER_STEP * offset,
                       bucket=bucket, layer=layer, group=group, n=int(n[i]), nll_sum=float(loss[i]),
                       nll=ratio(loss[i], n[i]), start_nll=ratio(totals[0, i], n[i]),
                       delta_from_start_nats=ratio(loss[i] - totals[0, i], n[i]))


def check_panel_pair(rows, indexed, left, right):
    for bucket in BUCKETS:
        group = [row for row in rows if row['bucket'] == bucket]
        total, = (row for row in group if row['layer'] == 'total')
        saved = indexed[left, right, bucket]
        assert total['n'] == total['bucket_n'] == int(saved['n'])
        assert total['draws'] == int(saved['draws'])
        assert total['mean_zero_denominator_draws'] == int(saved['zero_denominator_draws'])
        for actual, expected in (('delta_nats', 'delta_nats'), ('mean_lower_95', 'delta_nats_lower_95'),
                                 ('mean_upper_95', 'delta_nats_upper_95')):
            assert math.isclose(total[actual], float(saved[expected]), abs_tol=1e-12, rel_tol=1e-12), (left, right, bucket)
        for layer in ('suggestion', 'left'):
            parts = [row for row in group if row['layer'] == layer]
            assert sum(row['n'] for row in parts) == total['n']
            assert math.isclose(math.fsum(row['contribution_nats'] for row in parts), total['delta_nats'],
                                abs_tol=1e-12, rel_tol=1e-12), (left, right, bucket, layer)


def load_arm(u, root, metadata, rule, ids, groups, eval_sha, denominators, masks, panel_metrics, initial):
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert digest == metadata['manifest_sha256'] and manifest['kind'] == 'v5_e62_run', root
    assert manifest['evaluated_steps'] == list(STEPS) and manifest['resume'] is None
    assert (manifest['start_step'], manifest['start_tokens'], manifest['step']) == (START, TOKENS, STEPS[-1])
    assert manifest['tokens'] == TOKENS + (STEPS[-1] - START) * PER_STEP
    stems = [f'heldout_{step:09d}' for step in STEPS]
    names = ['contract.json', *(f'{stem}.{suffix}' for stem in stems for suffix in ('npz', 'json'))]
    files = {name: manifest['files'][name] for name in names}
    u.check_files(root, files)
    receipt = u.read(root / 'contract.json')
    assert receipt == metadata['contract'] and receipt['sha256'] == manifest['contract_sha256']
    contract = receipt['contract']
    assert contract['rule'] == rule and contract['evaluation']['seq_ids'] == ids.tolist()
    assert contract['inputs']['files']['eval.npy'] == eval_sha
    assert contract['evaluation']['denominators'] == denominators
    sums = []
    for step, stem in zip(STEPS, stems, strict=True):
        tokens = TOKENS + (step - START) * PER_STEP
        name = f'{stem}.npz'
        with np.load(root / name, allow_pickle=False) as raw:
            assert (raw['step'].item(), raw['tokens'].item()) == (step, tokens)
            np.testing.assert_array_equal(raw['seq_ids'], ids)
            loss = raw['loss']
        assert loss.dtype == np.float32 and loss.shape == (len(ids), SPAN)
        saved = u.read(root / f'{stem}.json')
        assert (saved['step'], saved['tokens']) == (step, tokens)
        assert saved['source'] == eval_sha and saved['sha'] == files[name] and saved['bias_unchanged'] is True
        assert saved['metrics'] == panel_metrics(loss, masks)
        if step == START:
            if initial is None:
                initial = loss
            else:
                np.testing.assert_array_equal(loss, initial, err_msg=f'{root.name} step-zero positions')
        sums.append(sequence_sums(loss, groups))
    assert u.sha(path) == digest
    return np.stack(sums), initial, dict(manifest=str(path), manifest_sha256=digest, files=files, contract=receipt)


def run(tag, panel_tag):
    import a0_eval
    import e62_compare as compare
    import e62_run
    import universal as u

    assert tag.isidentifier() and panel_tag.isidentifier() and tag not in (panel_tag, *RUNS)
    analysis = u.ROOT / 'analysis'
    panel, out = analysis / panel_tag, analysis / tag
    out.mkdir(exist_ok=False)
    path = panel / 'manifest.json'
    panel_sha = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_e62_compare'
    u.check_files(panel, manifest['files'])
    settings = u.read(panel / 'settings.json')
    assert settings == manifest['settings']
    assert settings['order'] == list(RUNS) and settings['steps'] == list(STEPS)
    assert (settings['seed'], settings['draws'], settings['interval']) == (compare.SEED, compare.DRAWS, .95)
    assert (compare.SEED, compare.DRAWS, settings['full_update_targets']) == (121962, 2048, PER_STEP)
    for module in (compare, a0_eval):
        file = Path(module.__file__).resolve()
        assert u.sha(file) == manifest['files'][f'src/{file.name}'], file
    with (panel / 'paired.csv').open(newline='', encoding='utf-8') as handle:
        paired = {}
        for row in csv.DictReader(handle):
            if row['effect'] == 'last_three_mean' and row['bucket'] in BUCKETS:
                key = row['reference'], row['run'], row['bucket']
                assert key not in paired and row['step'] == '' and int(row['n_sequences']) == 256
                assert row['effect_steps'] == ' '.join(map(str, STEPS[-3:]))
                paired[key] = row
    pairs = tuple(combinations(RUNS, 2))
    assert paired.keys() == {(a, b, bucket) for a, b in pairs for bucket in BUCKETS}
    base = u.ROOT / 'inputs' / 'a0'
    assert base == a0_eval.BASE
    source = settings['source']
    base_manifest = base / 'manifest.json'
    assert u.sha(base_manifest) == source['manifest_sha256']
    assert u.read(base_manifest)['files'] == source['files']
    raw_files = {name: source['files'][name] for name in ('eval.npy', 'words.npy')}
    u.check_files(base, raw_files)
    raw = np.load(base / 'eval.npy', allow_pickle=False)
    assert raw.shape == (1024 * SPAN + 1,)
    ids = np.asarray(settings['evaluation']['seq_ids'])
    np.testing.assert_array_equal(ids, e62_run.evaluation_ids(256))
    x, y = (part.reshape(1024, SPAN)[ids] for part in (raw[:-1], raw[1:]))
    masks = {key: value[ids] for key, value in a0_eval.panels().items()}
    denominators = {key: int(mask.sum()) for key, mask in masks.items()}
    assert denominators == settings['evaluation']['denominators']
    assert denominators['all'] == settings['evaluation']['full_targets'] == len(ids) * SPAN
    groups = group_masks(masks, *classify(x, y))
    columns = tuple(groups)
    counts = np.stack([mask.sum(axis=1) for mask in groups.values()], axis=1)
    check_partition(counts, columns)
    arms, provenance = {}, {}
    initial = None
    for name, rule in zip(RUNS, RULES, strict=True):
        arms[name], initial, provenance[name] = load_arm(
            u, analysis / name, settings['arms'][name], rule, ids, groups, raw_files['eval.npy'],
            denominators, masks, e62_run.panel_metrics, initial)
        check_partition(arms[name], columns)
    weights = compare.bootstrap_weights(len(ids))
    summary = []
    for left, right in pairs:
        delta = (arms[right][-3:] - arms[left][-3:]).mean(axis=0)
        check_partition(delta, columns)
        rows = list(paired_statistics(delta, counts, columns, weights))
        check_panel_pair(rows, paired, left, right)
        summary.extend(dict(run=right, reference=left, **row) for row in rows)
    compare.write_csv(out / 'summary.csv', summary)
    compare.write_csv(out / 'curves.csv', (row for name in RUNS for row in curve_rows(name, arms[name], counts, columns)))
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    code = {}
    for file in (script, script.with_name('test_e62_recurrence.py'), script.with_name('e40_recall.py'),
                 *(Path(module.__file__).resolve() for module in (compare, a0_eval, e62_run, u))):
        dest = src / file.name
        shutil.copyfile(file, dest)
        code[f'src/{file.name}'] = u.sha(file)
        assert u.sha(dest) == code[f'src/{file.name}']
    assert u.sha(path) == panel_sha and u.sha(base_manifest) == source['manifest_sha256']
    assert u.sha(panel / 'paired.csv') == manifest['files']['paired.csv']
    record = dict(command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__, device='cpu',
                  panel_manifest=str(path), panel_manifest_sha256=panel_sha,
                  panel_settings_sha256=manifest['files']['settings.json'], paired_sha256=manifest['files']['paired.csv'],
                  a0_source=source, raw_files=raw_files, arms=provenance, code=code,
                  evaluation=settings['evaluation'], step_deltas=[step - START for step in STEPS],
                  paired_step_deltas=[step - START for step in STEPS[-3:]], seed=compare.SEED, draws=compare.DRAWS,
                  interval=.95, labels='Nearest strict same-input predecessor suggests its visible successor. '
                  'Hit uses the current gold only for scoring. Stale is a miss with an older correct successor. '
                  'Wrong is a miss without one. No predecessor is none. Left uses the nearest predecessor and '
                  'requires both left neighbors. None remains unsplit in the left layer.',
                  estimand='Later arm minus earlier arm. Average the last three checkpoints within each sequence. '
                  'Group means divide by group targets and contribution divides by original bucket targets, '
                  'including within bootstrap draws. Empty group means are blank. Partition contributions and '
                  'the total-bucket point and interval are checked against paired.csv.',
                  offline_only=True)
    u.save(out / 'settings.json', record)
    u.seal(out, dict(kind='v5_e62_recurrence', settings=record))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('panel')
    args = parser.parse_args(argv)
    return run(args.tag, args.panel)


if __name__ == '__main__':
    main()
