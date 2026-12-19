from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

import v06_report as report


def test_open_run_binds_model_label_and_exact_checkpoint(tmp_path):
    def save(path, data):
        path.write_text(json.dumps(data))

    def sha(path):
        return sha256(path.read_bytes()).hexdigest()

    def check_files(root, files):
        for name, digest in files.items():
            assert sha(root / name) == digest

    u = SimpleNamespace(ROOT=tmp_path, sha=sha, read=lambda path: json.loads(path.read_text()),
                        check_files=check_files)
    label = '2841_base_00_ph_heads_gg'
    n10 = tmp_path / 'remote/n10e/results'
    base = n10 / 'train' / label
    base.mkdir(parents=True)
    checkpoint = base / 'final.pt'
    checkpoint.write_bytes(b'synthetic checkpoint')
    checkpoint_sha = sha(checkpoint)
    upstream_files = {checkpoint.relative_to(n10).as_posix(): checkpoint_sha}
    save(n10 / 'manifest.json', dict(files=upstream_files))
    inputs = {str(n10): dict(files=upstream_files, manifest_sha256=sha(n10 / 'manifest.json'))}
    model = dict(label=label, lm='ph_heads_gg', root=base.relative_to(tmp_path).as_posix(),
                 root_seed=2841, hashes={'final.pt': checkpoint_sha})
    root = tmp_path / 'analysis/dev'
    root.mkdir(parents=True)
    cfg = dict(lm=label, mix=1, review=1, eval_steps=[0, 1, 2], arms=[dict(label='arm')],
               test_start=0, test_rows=1)
    for name, value in (('config.json', cfg), ('inputs.json', inputs), ('access.json', {}), ('stream.json', {})):
        save(root / name, value)
    np.savez(root / 'features.npz', prefix=np.zeros((1, 1, 6), dtype=np.float32))
    masks = {bucket: np.array([[bucket in ('all', 'common')]]) for bucket in report.nr.BUCKETS}
    line, index = np.array([0]), np.array([0])
    np.savez(root / 'test_masks.npz', **masks, line=line, index=index)
    counts = np.stack([mask.sum(1) for mask in masks.values()], axis=-1)
    np.savez(root / 'native_document_sums.npz', steps=[0], buckets=report.nr.BUCKETS, counts=counts,
             line=line, index=index, route_available=np.arange(4) < 1,
             **{metric: np.zeros((1, *counts.shape)) for metric in report.METRICS})

    def open_model(spec):
        refs = dict(model=spec, base_fingerprint='base-2841', inputs=inputs,
                    features_sha256=sha(root / 'features.npz'), stream_sha256=sha(root / 'stream.json'),
                    test_masks_sha256=sha(root / 'test_masks.npz'))
        save(root / 'references.json', refs)
        files = {path.name: sha(path) for path in root.iterdir() if path.name != 'manifest.json'}
        save(root / 'manifest.json', dict(kind='v5_v06_natural_continuation', config=cfg,
                                         references=refs, files=files, sources={}))
        return report.open_run(u, 'dev', {})

    assert open_model(model)['model'] == model
    with pytest.raises(AssertionError, match='model label differs from config'):
        open_model(dict(model, label='2842_base_00_ph_heads_gg'))
    with pytest.raises(KeyError, match='other'):
        open_model(dict(model, root=f'remote/n10e/results/other/{label}'))
    with pytest.raises(AssertionError, match='final[.]pt'):
        open_model(dict(model, hashes={'final.pt': '0' * 64}))


def test_paired_uses_document_counts_and_keeps_fixed_model_signs():
    counts = np.broadcast_to(np.array([[1], [3]]), (2, len(report.nr.BUCKETS)))
    empty = np.zeros_like(counts, dtype=np.float64)
    endpoints = []
    for factor in (1., -3.):
        delta = np.broadcast_to(np.array([[4.], [0.]]), counts.shape) * factor
        endpoints.append({
            'a': dict(mix={key: delta for key in report.METRICS}, final=dict(top1=delta * 2, mix=delta)),
            'b': dict(mix={key: empty for key in report.METRICS}, final=dict(top1=empty, mix=empty)),
        })
    rows = report.paired_rows(endpoints, np.stack([empty, empty]), ['a', 'b'], [('a', 'b')], counts, 7, draws=32)
    actual = {(row['arm'], row['base'], row['stage'], row['metric']): row for row in rows if row['bucket'] == 'all'}
    mix = actual['a', 'b', 'mix', 'top1']
    assert mix['point'] == -1. and mix['n'] == 4 and mix['n_models_negative'] == 1
    assert actual['a', 'b', 'final', 'top1']['point'] == -2.
    assert actual['a', 'b', 'retention_rise', 'top1']['point'] == -1.
    assert actual['a', 'native', 'mix', 'top1']['point'] == -1.
    assert mix['point'] != -.5 * 4


def test_selection_mode_order_and_label_tie_break():
    arms = [dict(label=label, mode=mode, lr={'gain': lr})
            for label, mode, lr in [('z', 'learned', .1), ('a', 'learned', .2), ('t', 'learned', .3),
                                    ('u', 'uniform', .4)]]
    rows = [dict(model='dev', arm=arm['label'], step=step, bucket=bucket,
                 top1_nll=1. if bucket == 'all' or arm['label'] != 't' else .9, uniform_nll=2.)
            for arm in arms for step in (96, 128) for bucket in ('all', 'tail')]
    ranked, selected = report.rank_variants(arms, rows)
    assert [row['arm'] for row in ranked] == ['t', 'a', 'z', 'u']
    assert selected == [arms[2], arms[3]]


def test_milestone_counts_scheduled_points_and_records_confirmation_cost():
    points = [(0, -.01), (16, -.006), (32, -.004), (48, -.006), (64, -.008), (80, -.003), (96, -.02), (112, -.02)]
    rows = [dict(model='m', lm='lm', arm='a', bucket='tail', n=24, step=step,
                 top1_minus_native_nll=delta, inputs=step * 8, answers=step * 7, tails=step * 3,
                 optimizer_seconds=step / 10) for step, delta in points]
    got, = report.milestone_rows(rows, 96)
    assert (got['first_step'], got['confirm_step']) == (48, 64)
    assert got['qualifying_fraction'] == 4 / 6 and got['sustained_fraction'] == .5
    assert (got['confirm_inputs'], got['confirm_answers'], got['confirm_tails']) == (512, 448, 192)
    assert got['confirm_optimizer_seconds'] == 6.4
    miss, = report.milestone_rows(rows, 32)
    assert miss['miss'] and miss['confirm_step'] is None and miss['sustained_fraction'] is None


def test_pairing_rejects_stream_duplicate_model_and_structured_index_changes():
    index = np.array([(4, 2)], dtype=[('shard', '<i4'), ('line', '<i8')])
    reference = dict(stream={'train': 'a'}, masks={'index': index}, cfg=dict(lm='a', arms=[1]),
                     fingerprint='base-a', model={'lm': 'a'})
    current = dict(reference, cfg=dict(lm='b', arms=[1]), fingerprint='base-b')
    seen = {'base-a': {'lm': 'a'}}
    report.check_pairing(reference, current, 'analyze', seen)
    for change in (dict(stream={'train': 'b'}), dict(fingerprint='base-a'), dict(cfg=dict(lm='a', arms=[1])),
                   dict(masks={'index': np.array([(4, 9)], dtype=index.dtype)}), dict(cfg=dict(lm='b', arms=[2]))):
        with pytest.raises(AssertionError):
            report.check_pairing(reference, dict(current, **change), 'analyze', seen)


@pytest.mark.parametrize('routes', [1, 4])
@pytest.mark.parametrize('n', [0, 8])
def test_route_bucket_schema(routes, n):
    fields = dict(gate_agreement='1.0' if n else '')
    for i in range(4):
        fields[f'route_available_{i}'] = str(i < routes)
        fields[f'route_count_{i}'] = fields[f'best_count_{i}'] = str(n if i == 0 else 0)
        for name in ('prior', 'posterior', 'route_ce'):
            fields[f'{name}_mean_{i}'] = str(1 / routes) if n and i < routes else ''
    parsed = report.route_metrics(fields, routes, n)
    assert parsed['route_count_0'] == n and parsed['route_available_3'] == (routes == 4)
    assert parsed['prior_mean_0'] == (1 / routes if n else None)
    assert parsed['prior_mean_3'] == (.25 if n and routes == 4 else None)
    fields['best_count_0'] = str(n + 1)
    with pytest.raises(AssertionError):
        report.route_metrics(fields, routes, n)
