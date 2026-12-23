from copy import deepcopy

import numpy as np
import pytest
import torch

import e109_measure as measure
from per_layer import PerLayer


def key(row):
    return tuple(row[name] for name in ('base', 'group', 'mode', 'seed'))


@pytest.mark.parametrize(('design', 'groups', 'count', 'dev_count'), [
    ('pilot', {'all', 'L5.QK'}, 15, 5),
    ('short', set(measure.SHORT), 41, 9),
    ('full', set(measure.SHORT) | {'tok_emb', 'VO', 'Router', 'Q', 'K', 'V', 'O'} |
     {f'L{i}.{part}' for i in range(1, 7) for part in ('QK', 'FFN', 'VO')}, 161, 9),
])
def test_jobs_are_ordered_unique_and_dev_is_a_subset(design, groups, count, dev_count):
    k = 1 if design == 'pilot' else 256
    jobs = measure.jobs_for(k, design)
    keys = list(map(key, jobs))
    assert len(keys) == len(set(keys)) == count and all(job['k'] == k for job in jobs)
    assert keys[:3] == [('early', 'all', 'native', 109), ('late', 'all', 'native', 109),
                       ('late', 'empty', 'replace', 109)]
    assert {group for base, group, mode, seed in keys[3:]} == groups
    for group in groups:
        assert {mode for base, name, mode, seed in keys if base == 'late' and name == group and mode != 'native'} == {
            'replace', 'zero', 'random', 'center'}
        assert ('early', group, 'replace', 109) in keys
        assert {seed for base, name, mode, seed in keys if name == group and mode == 'random'} == (
            {109, 110, 111} if group in measure.EXTRA_SEEDS else {109})
    selected = [key(job) for job in jobs if measure.needs_dev(job)]
    assert len(selected) == dev_count and ('late', 'all', 'random', 109) in selected
    assert all(row[3] == 109 for row in selected)


def test_steps_and_checkpoint_roles():
    assert measure.validate_steps([1], 'pilot') == (1,)
    assert measure.validate_steps([32, 2048], 'full') == (32, 2048)
    for steps, design in (([32], 'pilot'), ([1, 1], 'short'), ([64], 'full')):
        with pytest.raises(AssertionError):
            measure.validate_steps(steps, design)
    cfg, spec = {'model': 'native'}, {'rule': 'shared'}
    step, tokens = measure.review.coordinate(2048)
    assert step == 4608
    state = dict(step=step, data_cursor=step, tokens=tokens, config=cfg, fork_config=spec,
                 perm=None, coordinate=measure.e70.COORDINATE)
    measure.assert_full_checkpoint(state, cfg, spec, 2048)
    with pytest.raises(AssertionError):
        measure.assert_full_checkpoint(dict(state, data_cursor=2560), cfg, spec, 2048)
    step, tokens = measure.review.coordinate(32)
    binding = dict(path='/sealed', files={'X/weights_32.pt': 'a'})
    record = dict(weights={'weights_32.pt': dict(local=32, step=step, tokens=tokens, sha256='a')})
    assert measure.checkpoint_ref(binding, record, 'X', 32)['file'] == 'X/weights_32.pt'
    with pytest.raises(AssertionError):
        measure.checkpoint_ref(dict(binding, files={'X/weights_32.pt': 'b'}), record, 'X', 32)


class TinyReadout(PerLayer):
    def forward(self, x, *, last=False):
        assert last and not self.training and not torch.is_grad_enabled()
        return {'logits': self.lm_head(self.tok_emb(x[:, -1]))}


def test_pilot_writes_aligned_panels_and_reports_archive_difference(tmp_path, monkeypatch):
    model = TinyReadout(vocab=4, dim=2, heads=1, span=2, experts=3, hidden=2, depth=5,
                        balance='aux', rotary=True).eval()
    other = deepcopy(model)
    early = tuple(deepcopy(m.state_dict()) for m in (model, other))
    late = deepcopy(early)
    with torch.no_grad():
        early[0]['lm_head.weight'][0].add_(1.)
        late[0]['lm_head.weight'][0].add_(2.)
    pair = measure.delta.DeltaPair(model, other, early=early, late=late)
    arrays = dict(eval_x=np.zeros((1, 1, 2, 1, 2), dtype=np.uint16),
                  answer_x=np.array([[0, 1]]), answer_y=np.array([[1, 0]]), entity=np.array([[2, 3]]),
                  template_names=np.array(['exact']), eval_source_row=np.arange(2).reshape(1, 1, 2, 1))
    archive = {}
    for base in ('early', 'late'):
        with pair.intervene(base=base, group='all', mode='native') as models, measure.swap.full_precision():
            archive[base] = {world: measure.swap.measure(m, arrays) for world, m in zip(measure.WORLDS, models, strict=True)}
    archive['late']['X']['nll'] += 1.

    def evaluate(model, held, groups, tail, spec, *, batch, bf16):
        assert batch == 32 and bf16 and not torch.is_grad_enabled()
        return dict(values=np.full((2, 2, 1), model.lm_head.weight[0, 0].item()),
                    gold_class=np.zeros((2, 2), dtype=int), masks=np.ones((1, 2, 2), dtype=bool),
                    metric_names=['ce'], class_names=['D'], mask_names=['all']), {}

    monkeypatch.setattr(measure.e99, 'evaluate', evaluate)
    result = measure.measure_step(tmp_path, 1, 'pilot', pair, arrays, None, None, None, {'rule': 'shared'}, archive)
    jobs = measure.u.read(tmp_path / 'jobs_1.json')
    facts = measure.review.train.read_npz(tmp_path / 'facts_1.npz')
    dev = measure.review.train.read_npz(tmp_path / 'dev_1.npz')
    checks = measure.u.read(tmp_path / 'checks_1.json')
    assert result['jobs'] == 15 and result['dev_jobs'] == 5
    assert facts['nll'].shape == (len(jobs), 2, 1, 1, 2, 1, 2)
    np.testing.assert_array_equal(facts['margin'], facts['candidate_logits'][..., 0] - facts['candidate_logits'][..., 1])
    np.testing.assert_array_equal(facts['effect'], (facts['margin'][:, 0] - facts['margin'][:, 1]) / 2)
    np.testing.assert_array_equal(dev['job_index'], [i for i, job in enumerate(jobs) if measure.needs_dev(job)])
    assert dev['values'].shape == (5, 2, 2, 2, 1) and dev['masks'].shape == (5, 2, 1, 2, 2)
    assert all(row['exact'] for row in checks['controls'].values()) and checks['restored_exact']
    assert checks['native_vs_e108']['early']['X']['exact']
    error = checks['native_vs_e108']['late']['X']['fields']['nll']
    assert not error['exact'] and error['max_abs'] == pytest.approx(1., abs=1e-6)
    assert set(measure.u.read(tmp_path / 'metrics_1.json')) == set(pair.groups)
