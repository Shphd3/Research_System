import numpy as np
import pytest
import torch

import e73_partition as partition
from test_e71_dynamics import model


def test_prefix_regimes_include_current_and_exclude_suffix():
    x = torch.tensor([[2, 4, 3, 2, 5, 1], [2, 2, 4, 7, 1, 3], [6, 2, 3, 4, 5, 7]])
    pos = torch.tensor([3, 1, 0])
    actual = partition.prefix_regimes(x, pos, 8)
    torch.testing.assert_close(actual, torch.tensor([[0, 0, 1, 1, 2, 0, 0, 0],
                                                     [0, 0, 2, 0, 0, 0, 0, 0],
                                                     [0, 0, 0, 0, 0, 0, 1, 0]]))
    edited = torch.where(torch.arange(x.shape[1]) > pos[:, None], 0, x)
    torch.testing.assert_close(partition.prefix_regimes(edited, pos, 8), actual)


def test_frequency_regime_and_word_nll():
    weights = torch.tensor([[2., 3., 5., 7., 11., 13.]], dtype=torch.float64)
    tail = torch.tensor([False, True, True, True, False, True])
    regimes = torch.tensor([[1, 0, 1, 2, 0, 2]])
    y = torch.tensor([3])
    loss = partition.decompose(weights.log(), y, tail, regimes)
    expected = torch.tensor([[41 / 7, 41 / 28, 28 / 20, 20 / 7, 28 / 7]], dtype=torch.float64).log()
    torch.testing.assert_close(loss, expected, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(partition.decompose(weights.log(), torch.tensor([0]), tail, regimes)[0, 3],
                               torch.tensor(0., dtype=torch.float64))


def test_joint_qk_head_rows_and_restore_on_error(model):
    spec = partition.write_specs(model, ['l1.qk'], [1])
    params = dict(model.named_parameters())
    q, k = (name for name, _ in spec['l1.qk'])
    before = {name: params[name].detach().clone() for name in (q, k)}
    values = {name: value + (1 if name == q else -2) for name, value in before.items()}
    select = model.head_dim
    with pytest.raises(RuntimeError, match='read failed'):
        with partition.applied_write(params, values, spec['l1.h1']) as norm:
            for name in (q, k):
                expected = before[name].clone()
                expected[select:2 * select] = values[name][select:2 * select]
                torch.testing.assert_close(params[name], expected, atol=0, rtol=0)
            assert norm == pytest.approx((5 * select * model.dim) ** .5)
            raise RuntimeError('read failed')
    for name in (q, k):
        torch.testing.assert_close(params[name], before[name], atol=0, rtol=0)


def test_net_gain_is_zero_ce_minus_adam_ce_by_target_class():
    kind = np.array([0, 1, 2, 3, 0])
    zero = np.tile(np.array([10., 1., 3., 6., 9.]), (5, 1))
    change = np.array([[1.], [-1.], [.5], [0.], [2.]]) * np.array([2., .5, .5, 1., 1.5])
    adam = np.stack([zero - change, zero, zero, zero])
    np.testing.assert_array_equal(partition.net_gain(adam[0], zero), change)
    result = list(partition.metric_rows({}, 'l4.qk', kind, adam, zero, [2., 2., 2., 2.], 1.))
    assert len(result) == 16
    assert result[0]['n'] == 2 and result[0]['total'] == 3. and result[0]['regime'] == .75
    assert result[1]['total'] == -2. and result[1]['within'] == -1.
    assert result[3]['total'] == result[4]['total'] == 0.
