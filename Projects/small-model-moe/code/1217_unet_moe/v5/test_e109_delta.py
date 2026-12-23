from copy import deepcopy
from math import sqrt

import pytest
import torch

from e109_delta import DeltaPair, transplant_tensor
from per_layer import PerLayer


NAME = 'layers.0.attn.q_proj.weight'


def matrix(*values):
    result = torch.zeros(4, 4)
    result.view(-1)[:len(values)] = torch.tensor(values)
    return result


def worlds(center, delta):
    return center + delta, center - delta


def make_pair(d0, dk, mu0, muk):
    x = PerLayer(vocab=8, dim=4, heads=2, span=4, experts=4, hidden=4, depth=2,
                 balance='aux', rotary=True)
    y = deepcopy(x)
    early, late = (tuple(deepcopy(model.state_dict()) for model in (x, y)) for _ in range(2))
    for states, center, delta in ((early, mu0, d0), (late, muk, dk)):
        for state, value in zip(states, worlds(center, delta), strict=True):
            state[NAME] = value.clone()
    return DeltaPair(x, y, early=early, late=late), early, late


@pytest.mark.parametrize(('dk', 'ratio', 'dot', 'orthogonal', 'cosine'), [
    (matrix(1.), .5, 2., 0., 1.),
    (matrix(4.), 2., 8., 0., 1.),
    (matrix(0., 3.), 0., 0., 3., 0.),
    (matrix(1., 3.), .5, 2., 3., 1. / sqrt(10.)),
])
def test_projection_retention_and_group_accounting(dk, ratio, dot, orthogonal, cosine):
    pair, _, _ = make_pair(matrix(2.), dk, matrix(2.), matrix(6.))
    metrics = pair.metrics()
    row = metrics['L1.Q']
    assert row['d0_norm'] == 2.
    assert row['dk_norm'] == pytest.approx(dk.norm().item())
    assert row['dot'] == dot and row['retention'] == ratio
    assert row['orthogonal_norm'] == pytest.approx(orthogonal)
    assert row['cosine'] == pytest.approx(cosine)
    assert row['center_shift_norm'] == 4. and row['parameters'] == 16
    for group in ('L1', 'all', 'no_lm_head', 'body'):
        assert metrics[group]['retention'] == ratio
        assert metrics[group]['center_shift_norm'] == 4.
    assert metrics['all']['parameters'] == sum(p.numel() for p in pair.models[0].parameters())
    assert pair.groups['L1.VO'] == pair.atoms['L1.V'] + pair.atoms['L1.O']
    assert pair.groups['L2.FFN'] == pair.atoms['L2.W1'] + pair.atoms['L2.W2']
    assert set(pair.groups['all']) - set(pair.groups['body']) == {'tok_emb.weight', 'lm_head.weight'}
    assert set(pair.groups['all']) - set(pair.groups['no_lm_head']) == {'lm_head.weight'}
    assert metrics['empty']['parameters'] == 0
    assert metrics['empty']['retention'] is None and metrics['empty']['cosine'] is None


def test_zero_reference_and_pure_common_drift():
    pair, _, _ = make_pair(matrix(), matrix(3.), matrix(), matrix())
    row = pair.metrics()['L1.Q']
    assert row['retention'] is None and row['cosine'] is None and row['orthogonal_norm'] == 3.
    pair, _, _ = make_pair(matrix(2.), matrix(2.), matrix(1.), matrix(5.))
    row = pair.metrics()['L1.Q']
    assert row['retention'] == row['cosine'] == 1.
    assert row['orthogonal_norm'] == 0. and row['center_shift_norm'] == 4.
    with pair.intervene(base='late', group='L1.Q', mode='center') as models:
        for model, expected in zip(models, worlds(matrix(1.), matrix(2.)), strict=True):
            torch.testing.assert_close(model.state_dict()[NAME], expected, rtol=0, atol=0)
    pair.verify_restored(base='late')


def test_random_column_signs_preserve_replace_row_norms_and_midpoint():
    delta = torch.arange(1., 33.).reshape(4, 8)
    zeros = torch.zeros_like(delta)
    center = torch.full_like(delta, 64.)
    base, other = worlds(center, zeros), worlds(zeros, delta)
    replaced = transplant_tensor(base, other, mode='replace', name=NAME)
    random = transplant_tensor(base, other, mode='random', name=NAME, seed=109)
    again = transplant_tensor(base, other, mode='random', name=NAME, seed=109)
    dx, dy = random[0] - base[0], random[1] - base[1]
    signs = dx / delta
    assert ((signs == -1) | (signs == 1)).all()
    assert torch.equal(signs, signs[:1].expand_as(signs))
    assert torch.equal(dx, -dy)
    assert torch.equal(.5 * (random[0] + random[1]), center)
    torch.testing.assert_close(dx.double().norm(dim=-1), (replaced[0] - base[0]).double().norm(dim=-1))
    assert all(torch.equal(a, b) for a, b in zip(random, again, strict=True))
    alternatives = [transplant_tensor(base, other, mode='random', name=NAME, seed=seed)[0]
                    for seed in range(110, 118)]
    assert any(not torch.equal(value, random[0]) for value in alternatives)


@pytest.mark.parametrize(('base', 'mode', 'center', 'delta'), [
    ('late', 'native', 6., 1.), ('late', 'replace', 6., 2.), ('early', 'replace', 2., 1.),
    ('late', 'zero', 6., 0.), ('early', 'center', 6., 2.),
])
def test_forward_and_reverse_intervention_keep_unselected_parameters(base, mode, center, delta):
    pair, early, late = make_pair(matrix(2.), matrix(1.), matrix(2.), matrix(6.))
    expected_base = early if base == 'early' else late
    with pair.intervene(base=base, group='L1.Q', mode=mode) as models:
        assert models == pair.models
        for model, reference, expected in zip(models, expected_base, worlds(matrix(center), matrix(delta)), strict=True):
            for name, value in model.state_dict().items():
                assert torch.equal(value, expected if name == NAME else reference[name])
    pair.verify_restored(base=base)


def test_empty_and_exception_restore_without_aliasing_snapshots():
    pair, early, late = make_pair(matrix(2.), matrix(1.), matrix(2.), matrix(6.))
    late[0][NAME].fill_(77.)
    early[1][NAME].fill_(-77.)
    with pair.intervene(base='late', group='empty', mode='replace') as models:
        pair.verify_restored(base='late')
        assert models[0].state_dict()[NAME][0, 0].item() == 7.
    with pytest.raises(RuntimeError, match='measurement failed'):
        with pair.intervene(base='early', group='L1.Q', mode='replace') as models:
            with torch.no_grad():
                models[0].lm_head.weight.add_(1.)
                models[1]._rope_cos.zero_()
            raise RuntimeError('measurement failed')
    pair.verify_restored(base='early')
    assert pair.models[1].state_dict()[NAME][0, 0].item() == 0.
    pair.set_base(base='late')
    pair.verify_restored(base='late')


def test_rejects_nonfinite_wrong_shape_and_unequal_buffers():
    pair, early, late = make_pair(matrix(2.), matrix(1.), matrix(2.), matrix(6.))
    with pytest.raises(AssertionError, match='Nonfinite'):
        bad = (dict(early[0], **{NAME: matrix(float('nan'))}), early[1])
        DeltaPair(*pair.models, early=bad, late=late)
    with pytest.raises(AssertionError):
        bad = (dict(early[0], **{NAME: torch.zeros(1)}), early[1])
        DeltaPair(*pair.models, early=bad, late=late)
    pair.models[1]._rope_sin.add_(1.)
    with pytest.raises(AssertionError, match='unequal fixed state'):
        DeltaPair(*pair.models, early=early, late=late)
