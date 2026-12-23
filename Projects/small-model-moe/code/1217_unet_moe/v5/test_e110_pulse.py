from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e110_pulse as pulse
from test_e102_facts import build, fixture


def test_pulse_batch_uses_only_training_prefix_and_swapped_targets():
    arrays, _ = build(*fixture())
    batch = pulse.pulse_batch(arrays, round_index=1)
    source = arrays['injection_source_row'][1].ravel()
    local = source - arrays['train_source_row'][0]
    pos = int(arrays['answer_position'])
    np.testing.assert_array_equal(batch['source_rows'], source)
    assert batch['x'].shape == (2, pos) and batch['x'].dtype == np.int64
    assert batch['labels'].shape == (2, 2) and batch['labels'].dtype == np.int64
    for world in (0, 1):
        rows = arrays['train_rows'][world, local]
        np.testing.assert_array_equal(batch['x'], rows[:, :pos])
        np.testing.assert_array_equal(batch['labels'][:, world], rows[:, pos])
    np.testing.assert_array_equal(np.sort(batch['labels'], axis=0)[:, 0], np.sort(batch['labels'], axis=0)[:, 1])


@pytest.mark.parametrize('invalid', ('round', 'duplicate', 'bounds', 'coordinate', 'prefix', 'target', 'position'))
def test_pulse_batch_rejects_invalid_training_rows(invalid):
    arrays, _ = build(*fixture())
    source = arrays['injection_source_row'][0]
    start = arrays['train_source_row'][0]
    row = source[0, 0] - start
    pos = int(arrays['answer_position'])
    round_index = 0
    if invalid == 'round':
        round_index = -1
    elif invalid == 'duplicate':
        source[0, 1] = source[0, 0]
    elif invalid == 'bounds':
        source[0, 0] = start - 1
    elif invalid == 'coordinate':
        arrays['train_source_row'][row] += 1
    elif invalid == 'prefix':
        arrays['train_rows'][1, row, pos - 1] += 1
    elif invalid == 'target':
        arrays['train_rows'][1, row, pos] += 1
    else:
        arrays['answer_position'] = pos + 1
    with pytest.raises(AssertionError):
        pulse.pulse_batch(arrays, round_index)


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[.2, -.1, .3], [.1, .3, -.2]]))
        self.balance_updates = []

    def forward(self, x, *, last=False):
        assert not torch.backends.cuda.matmul.allow_tf32
        logits = self.weight[x[:, -1] if last else x]
        return dict(logits=logits, aux=self.weight.square().sum(), loads=self.weight.new_tensor([[.25, .75]]))

    def update_balance(self, loads):
        self.balance_updates.append(loads.clone())


def small_batch():
    return dict(x=np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0, 1]]),
                labels=np.array([[0, 2], [1, 0], [2, 1], [0, 2], [1, 0]]))


@pytest.mark.parametrize('arm', pulse.ARMS)
def test_microbatch_readout_and_gradients_match_full_with_fixed_loads(arm):
    model = SmallModel()
    batch = small_batch()
    small = pulse.compute_pulse(model, batch, arm, 'cpu', micro=2)
    grads = pulse.get_detached_grad(model)
    full = pulse.compute_pulse(model, batch, arm, 'cpu', micro=5)
    assert small['count'] == full['count'] == 5
    assert small['active_count'] == (0 if arm == 'skip' else 5)
    for name in ('ce', 'aux', 'objective', 'ce_xy'):
        np.testing.assert_allclose(small[name], full[name], atol=1e-7, rtol=4e-7)
    np.testing.assert_allclose(small['objective'], small['ce'] + .01 * small['aux'], atol=1e-7, rtol=4e-7)
    torch.testing.assert_close(small['loads'], full['loads'])
    torch.testing.assert_close(grads['weight'], model.weight.grad, atol=1e-7, rtol=1e-6)


def test_neutral_is_mean_and_skip_keeps_only_aux_without_changing_offline_grad_state():
    model = SmallModel()
    batch = small_batch()
    pulse.compute_pulse(model, batch, 'skip', 'cpu', micro=2)
    live = pulse.get_detached_grad(model)['weight']
    torch.testing.assert_close(live, .02 * model.weight.detach(), atol=1e-8, rtol=1e-6)
    ce = {arm: pulse.compute_pulse_ce_grad(model, batch, arm, 'cpu', micro=2)['weight'] for arm in pulse.ARMS}
    torch.testing.assert_close(ce['neutral'], (ce['X'] + ce['Y']) / 2)
    assert not ce['skip'].count_nonzero()
    torch.testing.assert_close(model.weight.grad, live, atol=0, rtol=0)
    x = torch.tensor([[0, 1], [1, 0]])
    y = torch.tensor([[2, -100], [2, -100]])
    measured = pulse.compute_common_grad(model, x, y)['weight']
    reference = F.cross_entropy(model.weight[x].flatten(0, 1), y.flatten(), reduction='sum') / 4
    expected, = torch.autograd.grad(reference, model.weight)
    torch.testing.assert_close(measured, expected)
    torch.testing.assert_close(model.weight.grad, live, atol=0, rtol=0)


def test_all_arms_take_one_adamw_step_from_the_same_state():
    model = SmallModel()
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.01))
    opt.param_groups[0]['scale'] = 2.
    model.weight.sum().backward()
    opt.step()
    opt.state[model.weight]['step'].fill_(2048)
    state = deepcopy((model, opt))
    for arm in pulse.ARMS:
        copy, adam = deepcopy(state)
        result = pulse.compute_pulse(copy, small_batch(), arm, 'cpu', micro=2)
        unclipped = copy.weight.grad.norm().item()
        before = copy.weight.detach().clone()
        receipt = pulse.apply_pulse(copy, adam, result)
        assert adam.state[copy.weight]['step'].item() == 2049
        assert adam.param_groups[0]['lr'].item() == pytest.approx(.0004)
        assert receipt['grad_norm'] == pytest.approx(unclipped)
        assert receipt['clip_factor'] == pytest.approx(min(1., 1. / (unclipped + 1e-6)))
        assert len(copy.balance_updates) == 1 and not torch.equal(copy.weight, before)
        torch.testing.assert_close(copy.balance_updates[0], receipt['loads'])


def test_signed_group_projection_and_zero_reference():
    left = dict(q=torch.tensor([2., 0.]), v=torch.tensor([0., 3.]))
    right = dict(q=torch.tensor([-1., 0.]), v=torch.zeros(2))
    groups = dict(Q=('q',), V=('v',), all=('q', 'v'), empty=())
    result = pulse.group_alignment(left, right, groups)
    assert result['Q'] == dict(left_norm=2., right_norm=1., dot=-2., cosine=-1.,
                               signed_projection=-2., projection_coefficient=-2.)
    assert result['all']['left_norm'] == pytest.approx(13 ** .5)
    assert result['all']['dot'] == -2.
    for name in ('V', 'empty'):
        assert result[name]['cosine'] is None and result[name]['signed_projection'] is None
        assert result[name]['projection_coefficient'] is None
