import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e106_swap as swap
from test_e99_fork import X, fixture, one_thread


def panel():
    return dict(eval_x=X.repeat(6, 1).numpy().reshape(3, 1, 2, 2, -1),
                answer_x=np.array([[2, 3]]), answer_y=np.array([[3, 2]]),
                entity=np.array([[1, 4]]), eval_source_row=np.arange(12).reshape(3, 1, 2, 2),
                template_names=np.array(['exact', 'near', 'far']))


def test_symmetric_factor_and_world_exchange():
    x, y = np.array([4., -3.]), np.array([-2., 5.])
    a, b = np.array([2., 1.]), np.array([0., 3.])
    np.testing.assert_array_equal(swap.paired_effect(x, y), [3., -4.])
    np.testing.assert_array_equal(swap.contribution(x, y, a, b), [1., -1.5])
    np.testing.assert_array_equal(swap.contribution(y, x, b, a), -swap.contribution(x, y, a, b))
    np.testing.assert_array_equal(swap.contribution(x, y, y, x), swap.paired_effect(x, y))
    np.testing.assert_array_equal(swap.contribution(x, y, x, y), [0., 0.])


def test_partition_and_both_swap_directions_restore_even_on_error():
    x, _ = fixture()
    y, _ = fixture()
    with torch.no_grad():
        y.lm_head.weight.add_(.125)
        y.layers[4].attn.q_proj.weight.mul_(2.)
        y.layers[4].attn.k_proj.weight.mul_(3.)
    atoms, unions = swap.group_definitions(x)
    flat = [name for group in atoms.values() for name in group]
    assert len(flat) == len(set(flat)) and set(flat) == set(dict(x.named_parameters()))
    assert set(unions['QK']) == set(unions['Q']) | set(unions['K'])
    assert set(unions['FFN']) == set(unions['W1']) | set(unions['W2'])
    assert len(atoms['L5.norm']) == 2 and len(unions['L5']) == 9
    assert len(atoms) == 51 and len(unions) == 25
    for i in range(1, 7):
        layer = f'L{i}'
        assert unions[f'{layer}.QK'] == atoms[f'{layer}.Q'] + atoms[f'{layer}.K']
        assert f'{layer}.QK' not in atoms
    pair = swap.ParameterPair(x, y)
    for group, selected in (('all', unions['all']), ('empty', ()), ('query', atoms['L5.Q']),
                            ('joint_query_key', unions['L5.QK'])):
        with pair.swap(selected):
            for i, names in enumerate(pair.params):
                for name, value in names.items():
                    assert swap.same_bits(value, pair.original[1 - i if name in selected else i][name]), group
        pair.verify(())
    with pytest.raises(RuntimeError, match='measurement failed'):
        with pair.swap(atoms['L5.Q']):
            raise RuntimeError('measurement failed')
    pair.verify(())
    with pytest.raises(AssertionError, match='differs'):
        with pair.swap(atoms['L5.Q']), torch.no_grad():
            x.lm_head.weight.add_(1.)
    pair.verify(())


def test_last_only_matches_full_sequence_candidate_ce():
    model, _ = fixture()
    arrays = panel()
    fast = swap.measure(model, arrays, batch=2)
    slow = swap.measure(model, arrays, batch=2, last=False)
    for key in fast:
        np.testing.assert_allclose(fast[key], slow[key], atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        scores = model(X, last=True)['logits'].float()
        target = torch.tensor([2, 3])
        expected = F.cross_entropy(scores, target, reduction='none').numpy()
    np.testing.assert_allclose(fast['nll'][0, 0, 0, 0, 0], expected[0], atol=1e-6, rtol=1e-6)
    assert model.training


def test_pilot_keeps_all_prompts_and_audits_full_and_empty():
    models = tuple(fixture()[0] for _ in range(2))
    with torch.no_grad():
        models[1].lm_head.weight[2].mul_(-1.)
    arrays = panel()
    step, tokens = swap.parent.coordinate(swap.parent.END)
    archived = []
    for world, model in zip(swap.parent.WORLDS, models, strict=True):
        raw = swap.measure(model, arrays, batch=2, last=False, bf16=True)
        margin = raw['margin'] if world == 'X' else -raw['margin']
        archived.append(dict(raw, step=step, tokens=tokens, local=swap.parent.END,
                             log_odds=margin, accuracy=.5 * (1. + np.sign(margin)),
                             **{key: arrays[key] for key in ('entity', 'answer_x', 'answer_y', 'template_names')}))
    payload, report, groups = swap.swap_experiment(models, arrays, archived, pilot=True, batch=2)
    assert payload['group_names'].tolist() == ['all', 'empty', 'L5.Q']
    assert payload['effect'].shape == (3, 1, 2, 2) and report['compute']['prompts_per_measure'] == 12
    np.testing.assert_array_equal(payload['contribution'][0], payload['effect'])
    assert not payload['contribution'][1].any() and 'interaction' not in payload
    assert report['restored_exact'] and groups['atomic']['L5.Q'] == ('layers.4.attn.q_proj.weight',)
    assert report['bf16_vs_archive']['X']['margin']['max_abs'] == 0.
