from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

import e111_measure as measure


@pytest.mark.parametrize('design,t,s,count,dev_count', [
    ('pilot', 8, 1, 14, 14), ('core', 1024, 32, 46, 32), ('core', 2048, 32, 46, 32),
    ('layers', 2048, 32, 98, 0), ('stress', 2048, 32, 18, 18),
])
def test_jobs_and_dev_subset(design, t, s, count, dev_count):
    jobs = measure.jobs_for(design, t)
    assert len(jobs) == count
    assert all(job['t'] == t and job['seed'] == 111 for job in jobs)
    assert sum(measure.needs_dev(design, job) for job in jobs) == dev_count
    for reference in ('skip', 'neutral'):
        selected = [job for job in jobs if job['reference'] == reference]
        main = {(job['group'], job['mode']) for job in selected if job['s'] == s}
        assert ('all', 'native') in main
        if design == 'layers':
            assert main == {('all', 'native')} | set(product(
                (f'L{i}.{part}' for i in range(1, 7) for part in ('QK', 'VO', 'FFN', 'Router')),
                ('protect', 'random')))
        else:
            expected = {('all', mode) for mode in ('native', 'remove', 'sham', 'protect', 'random')}
            extras = {
                'pilot': {('FFN', 'protect')},
                'core': set(product(('body', 'lm_head', 'VO', 'FFN', 'QK', 'L5.QK', 'V', 'tok_emb'),
                                    ('protect', 'random'))),
                'stress': set(product(('FFN', 'QK'), ('protect', 'random'))),
            }
            assert main == expected | extras[design]
        early = [job for job in selected if job['s'] != s]
        assert {(job['s'], job['group'], job['mode']) for job in early} == {
            'pilot': {(0, 'all', 'protect')},
            'core': {(0, 'all', 'protect'), (0, 'all', 'random')},
            'layers': set(), 'stress': set(),
        }[design]
        assert len(selected) == len(main) + len(early)
    if design == 'core':
        assert {(job['s'], job['group'], job['mode']) for job in jobs if measure.needs_dev(design, job)} == (
            {(32, 'all', mode) for mode in ('native', 'remove', 'sham', 'protect', 'random')}
            | set(product((32,), ('FFN', 'VO', 'QK', 'body', 'lm_head'), ('protect', 'random')))
            | {(0, 'all', 'protect')})


@pytest.mark.parametrize('design,t', [('pilot', 2048), ('core', 8), ('layers', 1024), ('stress', 1024)])
def test_jobs_reject_target_outside_design(design, t):
    with pytest.raises(AssertionError):
        measure.jobs_for(design, t)


@pytest.mark.parametrize('changed', ['sham', 'native', 'random'])
def test_controls_detect_local_disagreement(changed):
    jobs = measure.jobs_for('pilot', 8)
    facts = [dict(margin=np.array([1.])) for _ in jobs]
    audits = [dict(actual_squared_norm=4., ideal_squared_norm=4., rounding_squared_norm=0.) for _ in jobs]
    i = next(i for i, job in enumerate(jobs) if job['reference'] == 'neutral' and job['mode'] == changed)
    if changed == 'random':
        audits[i]['ideal_squared_norm'] = 9.
    else:
        facts[i]['margin'][0] = 2.
    with pytest.raises(AssertionError):
        measure.check_controls(jobs, facts, audits, measure.DevTrace([]), 0)


@pytest.mark.parametrize('class_names', [
    ('tail', 'common'),
    np.array(['common', 'tail'], dtype='U8'),
], ids=['reordered', 'different-dtype'])
def test_dev_trace_rejects_misaligned_class_names(class_names):
    raw = dict(values=np.ones((1, 2, 1), dtype=np.float32), gold_class=np.array([[0, 1]]),
               metric_names=('nll',), class_names=('common', 'tail'), mask_names=('all',),
               masks=np.ones((1, 1, 2), dtype=bool))
    trace = measure.DevTrace([0, 1])
    trace.add(0, 0, raw)
    trace.add(1, 0, raw)
    with pytest.raises(AssertionError):
        trace.add(1, 1, dict(raw, class_names=class_names))


def test_pilot_point_uses_sealed_same_world_endpoints_and_aligned_outputs(tmp_path, monkeypatch):
    at, t = 512, 8
    cfg = dict(bf16=True)
    archive, out = tmp_path / 'review', tmp_path / 'out'
    out.mkdir()
    arrays = dict(entity=np.array([[1, 2]]), answer_x=np.array([[3, 4]]), answer_y=np.array([[4, 3]]),
                  template_names=np.array(['exact']), eval_source_row=np.arange(2).reshape(1, 1, 2, 1))
    dev_metadata = dict(gold_class=np.array([[0, 1]]), metric_names=('nll',),
                        class_names=('common', 'tail'), mask_names=('all',),
                        masks=np.ones((1, 1, 2), dtype=bool))

    def fact_values(value):
        scores = np.full((1, 1, 2, 1, 2), float(value))
        margin = scores[..., 0].copy()
        return dict(candidate_logits=scores, nll=scores.copy(), log_z=margin.copy(),
                    margin=margin, accuracy_x=np.ones_like(margin))

    def dev_values(value):
        return dict(values=np.full((1, 2, 1), float(value), dtype=np.float32), **dev_metadata)

    points, paths = {}, {}
    offsets = {'X': (7, 9, 10), 'Y': (13, 17, 20), 'skip': (1, 2, 3), 'neutral': (2, 4, 6)}
    for arm, offsets_at_k in offsets.items():
        folder = archive / arm
        folder.mkdir(parents=True)
        points[arm] = {}
        for k, offset in zip((0, 1, t), offsets_at_k, strict=True):
            state = dict(weight=torch.arange(4.).reshape(2, 2) + offset)
            if k == 1:
                path = folder / 'weights_1.pt'
                step, tokens = measure.start.coordinate(at, k)
                clock = dict(local=k, step=step, tokens=tokens)
                saved = state
            else:
                path = folder / ('final.pt' if k == t else 'pulse' / Path('final.pt'))
                path.parent.mkdir(exist_ok=True)
                clock = measure.start.checkpoint_clock(origin_step=at, arm=arm, review_steps=k,
                                                     active_count=0 if arm == 'skip' else measure.start.SLOTS)
                saved = dict(clock, model=state, config=cfg)
            torch.save(saved, path)
            paths[arm, k] = path
            points[arm][k] = dict(clock, path=str(path), sha256=measure.u.sha(path))
        clock = {key: points[arm][t][key] for key in ('step', 'tokens')}
        np.savez_compressed(folder / f'facts_{t}.npz', local=t, **clock, **arrays,
                            candidate_order=measure.WORLDS, **fact_values(offsets_at_k[-1]))
        np.savez_compressed(folder / f'dev_{t}.npz', local=t, **clock, **dev_values(offsets_at_k[-1]))

    def facts(model, data, *, batch, last, bf16):
        assert data is arrays and (batch, last, bf16) == (32, True, False)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        return fact_values(model.weight[0, 0].item())

    def evaluate(model, held, groups, tail, spec, *, batch, bf16):
        assert (held, groups, tail, spec, batch, bf16) == ('held', 'groups', 'tail', 'spec', 32, True)
        return dev_values(model.weight[0, 0].item()), {}

    calls = []
    load_weights = measure.keep.load_weights

    def load(context, arm, k):
        calls.append((arm, k))
        return load_weights(context, arm, k)

    monkeypatch.setattr(measure.swap, 'measure', facts)
    monkeypatch.setattr(measure.e99, 'evaluate', evaluate)
    monkeypatch.setattr(measure.keep, 'load_weights', load)
    context = dict(cfg=cfg, at=at, points=points, arrays=arrays, bindings={'review': {'path': str(archive)}},
                   held='held', groups='groups', spec='spec')
    models = tuple(torch.nn.Linear(2, 2, bias=False).eval() for _ in measure.WORLDS)
    definitions = dict(all=('weight',), FFN=('weight',), empty=())
    result = measure.measure_point(out, context, models, definitions, 'tail', 'pilot', t)
    assert result['jobs'] == result['dev_jobs'] == 14
    for i, arm in enumerate(measure.WORLDS):
        block = calls[9 * i:9 * (i + 1)]
        assert set(block) == set(product((arm, 'skip', 'neutral'), (0, 1, t)))
        torch.testing.assert_close(models[i].weight, torch.arange(4.).reshape(2, 2) + offsets[arm][-1])
    assert len(calls) == 18
    read = measure.review.review.train.read_npz
    jobs = measure.u.read(out / f'jobs_{t}.json')
    facts_trace = read(out / f'facts_{t}.npz')
    dev_trace = read(out / f'dev_{t}.npz')
    assert facts_trace['candidate_logits'].shape == facts_trace['nll'].shape == (14, 2, 1, 1, 2, 1, 2)
    assert dev_trace['values'].shape == (14, 2, 1, 2, 1)
    np.testing.assert_array_equal(dev_trace['job_index'], facts_trace['job_index'])
    for key, value in dev_metadata.items():
        np.testing.assert_array_equal(dev_trace[key], value)
    i = next(i for i, job in enumerate(jobs) if (job['reference'], job['s'], job['group'], job['mode']) ==
             ('skip', 1, 'all', 'protect'))
    np.testing.assert_array_equal(facts_trace['candidate_logits'][i, :, 0, 0, 0, 0, 0], [10., 18.])
    np.testing.assert_array_equal(dev_trace['values'][i, :, 0, 0, 0], [10., 18.])
    checks = measure.u.read(out / f'checks_{t}.json')
    stats = measure.u.read(out / f'metrics_{t}.json')
    for arm in measure.WORLDS:
        assert checks[arm]['restored_exact']
        assert set(checks[arm]['archived']) == {arm, 'skip', 'neutral'}
        assert all(report['facts']['exact'] and report['dev']['exact']
                   for report in checks[arm]['archived'].values())
        assert set(stats[arm]['skip']) == {'0', '1'}
        assert set(stats[arm]['skip']['1']) == set(definitions)
    paths['skip', 1].write_bytes(b'damaged')
    with pytest.raises(AssertionError):
        measure.measure_point(out, context, models, definitions, 'tail', 'pilot', t)
