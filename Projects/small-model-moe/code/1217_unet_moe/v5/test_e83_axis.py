from copy import deepcopy

import numpy as np
import pytest
import torch

import e71_direct as direct
import e71_dynamics as dynamics
import e73_partition as partition
import e83_axis as axis
from per_layer import PerLayer


def test_frequency_direction_uses_count_weighted_checkpoint_rows():
    head = np.array([[1., 2., 0.], [3., 1., 0.], [5., 2., 1.], [0., 5., 1.]])
    norm = np.array([2., .5, 3.])
    counts = np.array([7, 1, 1, 3])
    tail = np.array([False, False, True, True])
    fixed = axis.fixed_directions(head, norm, counts, tail)
    expected = ((head[2] + 3 * head[3]) / 4 - (7 * head[0] + head[1]) / 8) * norm
    np.testing.assert_allclose(fixed['freq'], expected / np.linalg.norm(expected), atol=1e-14, rtol=0)
    _, _, vh = np.linalg.svd(head * norm, full_matrices=False)
    assert abs(fixed['pc'] @ vh[0]) == pytest.approx(1., abs=1e-14)
    rng = np.random.default_rng(8301).standard_normal(3)
    np.testing.assert_array_equal(fixed['random'], rng / np.linalg.norm(rng))
    changed = axis.fixed_directions(head[::-1], 2 * norm, counts, tail)
    np.testing.assert_array_equal(changed['random'], fixed['random'])


def test_output_projection_preserves_shape_and_energy():
    delta = np.arange(1., 13.).reshape(2, 3, 2)
    u = np.array([.6, .8])
    parallel, perp, fractions = axis.split_direction(delta, u)
    expected = np.stack([np.outer(expert @ u, u) for expert in delta])
    np.testing.assert_allclose(parallel, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(parallel + perp, delta, atol=1e-14, rtol=0)
    np.testing.assert_allclose(perp @ u, 0., atol=1e-14, rtol=0)
    assert np.vdot(parallel, perp) == pytest.approx(0., abs=1e-12)
    total = np.linalg.norm(delta) ** 2
    np.testing.assert_allclose(fractions, [np.linalg.norm(part) ** 2 / total for part in (parallel, perp)])
    np.testing.assert_allclose(fractions.sum(), 1., atol=1e-14, rtol=0)
    _, _, vh = np.linalg.svd(delta.reshape(-1, 2), full_matrices=False)
    assert abs(axis.leading_right(delta.reshape(-1, 2)) @ vh[0]) == pytest.approx(1., abs=1e-14)


def test_adam_values_l4_only_and_restore():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        model = PerLayer(vocab=7, dim=4, heads=2, span=4, experts=3, hidden=5,
                         depth=6, balance='aux', rotary=True)
    params = dict(model.named_parameters())
    optimizer = torch.optim.AdamW(params.values(), lr=.01, weight_decay=.1, foreach=False)
    for param in params.values():
        param.grad = torch.full_like(param, .01)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    checkpoint = {name: param.detach().clone() for name, param in params.items()}
    state = deepcopy(optimizer.state_dict())
    gradients = {name: torch.linspace(-.01, .02, param.numel()).reshape_as(param)
                 for name, param in params.items()}
    writes = dynamics.adamw_steps(model, optimizer, (gradients,))
    zero, actual = (writes[key].values for key in (None, 0))
    spec = partition.write_specs(model, [axis.LAYER_GROUP], [])[axis.LAYER_GROUP]
    names = w1, w2 = tuple(name for name, _ in spec)
    assert names == ('layers.4.expert_w1', 'layers.4.expert_w2')
    for name in names:
        assert not torch.equal(checkpoint[name], zero[name])
        assert not torch.equal(actual[name], zero[name])
    fixed = dict(zip(axis.AXES[:3], np.eye(4)[:3], strict=True))
    arms, record = axis.make_arms(actual, zero, names, fixed)
    assert tuple(arms) == axis.ARMS and len(arms) == 11
    for arm, expected in (('joint', (actual[w1], actual[w2])), ('w1', (actual[w1], zero[w2])),
                          ('w2', (zero[w1], actual[w2]))):
        for name, value in zip(names, expected, strict=True):
            torch.testing.assert_close(arms[arm][name], value, atol=0, rtol=0)
    torch.testing.assert_close(arms['freq_parallel'][w2][..., 0], actual[w2][..., 0], atol=0, rtol=0)
    torch.testing.assert_close(arms['freq_parallel'][w2][..., 1:], zero[w2][..., 1:], atol=0, rtol=0)
    torch.testing.assert_close(arms['freq_perp'][w2][..., 0], zero[w2][..., 0], atol=0, rtol=0)
    torch.testing.assert_close(arms['freq_perp'][w2][..., 1:], actual[w2][..., 1:], atol=0, rtol=0)
    np.testing.assert_allclose(record['cosine'].diagonal(), 1., atol=1e-12, rtol=0)
    np.testing.assert_allclose(record['energy_fraction'].sum(1), 1., atol=1e-12, rtol=0)
    delta2 = actual[w2].double() - zero[w2].double()
    for i, direction in enumerate(axis.AXES):
        p, q = (arms[f'{direction}_{part}'] for part in ('parallel', 'perp'))
        for values in (p, q):
            torch.testing.assert_close(values[w1], zero[w1], atol=0, rtol=0)
        reconstructed = p[w2].double() + q[w2].double() - 2 * zero[w2].double()
        error = (reconstructed - delta2).norm().item()
        assert error <= record['write_rounding_norm'][i].sum() + 1e-14
    for arm in axis.ARMS:
        with pytest.raises(RuntimeError, match='score failed'):
            with partition.applied_write(params, arms[arm], spec):
                for name, param in params.items():
                    expected = arms[arm][name] if name in names else checkpoint[name]
                    torch.testing.assert_close(param, expected, atol=0, rtol=0)
                raise RuntimeError('score failed')
        for name, param in params.items():
            torch.testing.assert_close(param, checkpoint[name], atol=0, rtol=0)
            assert param.grad is None
    direct._optimizer_equal(optimizer.state_dict(), state)


def test_net_gain_sign_and_replay_bound():
    zero = np.full((4, len(partition.METRICS)), 2.)
    ce = zero.copy()
    ce[0] -= .5
    ce[3] += .25
    net = partition.net_gain(ce, zero)
    np.testing.assert_array_equal(net[:, 0], [.5, 0., 0., -.25])
    rows = list(partition.metric_rows({}, 'w2', np.arange(4), np.stack([ce] * 4), zero, [2.] * 4, 1.))
    assert rows[0]['total'] == .5 and rows[3]['total'] == -.25
    assert rows[3]['source'] == 0 and rows[3]['target'] == 3 and rows[3]['n'] == 1
    lines = np.array([405, 406])
    expected = np.zeros((1, 2))
    assert axis.replay_error(np.array([0., 9e-6]), expected, 'joint', lines) == 9e-6
    with pytest.raises(AssertionError, match='joint: target row 1, line 406'):
        axis.replay_error(np.array([0., 1.1e-5]), expected, 'joint', lines)
