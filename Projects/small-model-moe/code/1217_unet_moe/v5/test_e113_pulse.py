import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e113_pulse as pulse


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.sin(torch.arange(25.).reshape(5, 5) / 3))
        self.seen = []
        self.balance = []

    def forward(self, x, *, last):
        assert last and not torch.backends.cuda.matmul.allow_tf32
        self.seen.append(x.detach().clone())
        logits = self.weight[x[:, 0]] + .2 * self.weight[x[:, -1]]
        return dict(logits=logits, aux=logits.mean().square(), loads=self.weight.new_tensor([[.25, .75]]))

    def update_balance(self, loads):
        self.balance.append(loads.clone())


def panel():
    prefixes = (np.arange(36).reshape(3, 2, 2, 3) % 5).astype(np.uint16)
    b = prefixes[:, 1]
    target, unrelated, matched = (b.copy() for _ in range(3))
    target[:, :, 0] = (target[:, :, 0] + 1) % 5
    unrelated[[0, 2], :, 1] = (unrelated[[0, 2], :, 1] + 2) % 5
    matched[1, :, 2] = (matched[1, :, 2] + 3) % 5
    return dict(prefixes=prefixes, y=np.array([1, 2, 4]), arm_context=np.array([[0, 1], [1, 0], [0, 1]]),
                source_row=np.arange(12).reshape(3, 2, 2), b_target_swap=target,
                b_unrelated_swap=unrelated, b_matched_swap=matched,
                b_unrelated_valid=np.array([True, False, True]), b_matched_valid=np.array([False, True, False]))


@pytest.mark.parametrize('arm,supervised,weight', [('X', 3, 1 / 3), ('Y', 3, 1 / 3),
                                                   ('neutral', 6, 1 / 6), ('skip', 0, 0.)])
def test_pulse_matches_full_ce_and_native_microbatch_aux(arm, supervised, weight):
    data = panel()
    batch = pulse.pulse_batch(data)
    model = Toy()
    x, y = torch.from_numpy(batch['x']), torch.from_numpy(batch['y'])
    mask = torch.from_numpy(batch['arm_mask'])
    logits = model.weight[x[:, 0]] + .2 * model.weight[x[:, -1]]
    losses = F.cross_entropy(logits, y, reduction='none')
    xy = torch.stack((losses[mask[:, 0]].mean(), losses[mask[:, 1]].mean()))
    ce = {'X': xy[0], 'Y': xy[1], 'neutral': losses.mean(), 'skip': losses.sum() * 0.}[arm]
    aux = sum(part.mean().square() * len(part) / len(x) for part in logits.split(4))
    expected, = torch.autograd.grad(ce + .01 * aux, model.weight)
    receipt = pulse.compute_pulse(model, batch, arm, 'cpu', micro=4)
    np.testing.assert_array_equal(batch['x'], data['prefixes'][:, 0].reshape(6, 3))
    np.testing.assert_array_equal(batch['y'].reshape(3, 2), np.repeat(data['y'][:, None], 2, axis=1))
    torch.testing.assert_close(torch.cat(model.seen), x)
    np.testing.assert_allclose(receipt['ce_xy'], xy.detach().numpy(), atol=2e-7)
    assert receipt['ce'] == pytest.approx(ce.item()) and receipt['aux'] == pytest.approx(aux.item())
    torch.testing.assert_close(model.weight.grad, expected, atol=1e-7, rtol=1e-6)
    assert receipt['count'] == 3 and receipt['active_count'] == (0 if arm == 'skip' else 3)
    assert (receipt['forward_rows'], receipt['forward_inputs'], receipt['supervised_rows']) == (6, 18, supervised)
    assert receipt['target_weight'] == weight and receipt['target_weight_sum'] == (0. if arm == 'skip' else 1.)
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.02))
    opt.param_groups[0]['scale'] = 1.
    applied = pulse.native.apply_pulse(model, opt, receipt)
    assert applied['count'] == 3 and len(model.balance) == 1
    assert opt.state[model.weight]['step'].item() == 1


def test_x_pulse_is_independent_of_b_and_unused_arm_mask():
    model = Toy()
    data = panel()
    before = pulse.pulse_batch(data)
    first = pulse.compute_pulse(model, before, 'X', 'cpu', micro=3)
    grad = model.weight.grad.clone()
    data['prefixes'][:, 1] = data['prefixes'][:, 1, ::-1].copy()
    data['b_target_swap'].fill(4)
    after = pulse.pulse_batch(data)
    for key in before:
        np.testing.assert_array_equal(after[key], before[key])
    after['arm_mask'][:, 1] = ~after['arm_mask'][:, 1]
    second = pulse.compute_pulse(model, after, 'X', 'cpu', micro=3)
    assert second['ce'] == first['ce'] and second['aux'] == first['aux']
    assert second['ce_xy'][0] == first['ce_xy'][0] and second['ce_xy'][1] != first['ce_xy'][1]
    torch.testing.assert_close(model.weight.grad, grad, rtol=0, atol=0)


def test_measure_preserves_variant_sites_and_full_vocabulary_decomposition():
    data = panel()
    model = Toy().train()
    model.weight.grad = torch.ones_like(model.weight)
    prior_grad = model.weight.grad.clone()
    groups = np.array([0, 2, 2, 0, 4])
    result = pulse.measure(model, data, groups)
    a, b = data['prefixes'].transpose(1, 0, 2, 3)
    expected = np.stack((a, b, data['b_target_swap'], data['b_unrelated_swap'], data['b_matched_swap']))
    np.testing.assert_array_equal(torch.cat(model.seen).numpy().reshape(expected.shape), expected)
    assert model.training and len(model.seen) == 1
    torch.testing.assert_close(model.weight.grad, prior_grad)
    assert result['nll'].shape == result['hit'].shape == (5, 3, 2)
    np.testing.assert_array_equal(result['variant_names'], pulse.VARIANTS)
    np.testing.assert_array_equal(result['source_row'][2:], np.broadcast_to(data['source_row'][:, 1], (3, 3, 2)))
    np.testing.assert_array_equal(result['valid'][3, :, 0], data['b_unrelated_valid'])
    np.testing.assert_array_equal(result['valid'][4, :, 1], data['b_matched_valid'])
    logits = model.weight.detach().numpy()[expected[..., 0]] + .2 * model.weight.detach().numpy()[expected[..., -1]]
    gold = np.broadcast_to(data['y'][None, :, None], (5, 3, 2))
    log_z = np.log(np.exp(logits).sum(axis=-1))
    target = np.take_along_axis(logits, gold[..., None], axis=-1)[..., 0]
    group_z = np.log((np.exp(logits) * (groups == groups[gold[..., None]])).sum(axis=-1))
    np.testing.assert_allclose(result['log_z'], log_z, atol=3e-7)
    np.testing.assert_allclose(result['target_logit'], target, atol=1e-7)
    np.testing.assert_allclose(result['nll'], log_z - target, atol=4e-7)
    np.testing.assert_allclose(result['class_nll'], log_z - group_z, atol=4e-7)
    np.testing.assert_allclose(result['within_nll'], group_z - target, atol=4e-7)
    np.testing.assert_allclose(result['class_nll'] + result['within_nll'], result['nll'], atol=4e-7)
    np.testing.assert_array_equal(result['hit'], logits.argmax(-1) == gold)
    np.testing.assert_array_equal(result['nll'][3, 1], result['nll'][1, 1])
    data['b_matched_swap'][0, 0, 0] = (data['b_matched_swap'][0, 0, 0] + 1) % 5
    with pytest.raises(AssertionError):
        pulse.measure(model, data, groups)


def test_contrasts_orientation_sign_and_mask():
    raw = pulse.measure(Toy(), panel(), np.array([0, 2, 2, 0, 4]))
    y_arm = dict(raw, nll=np.full(raw['nll'].shape, 4.))
    x_arm = dict(raw, nll=np.full(raw['nll'].shape, 2.))
    skip = dict(raw, nll=np.full(raw['nll'].shape, 5.))
    result = pulse.contrasts(x_arm, y_arm, skip)
    expected = np.broadcast_to([[2., -2.], [-2., 2.], [2., -2.]], raw['nll'].shape)
    np.testing.assert_array_equal(result['D'], expected)
    np.testing.assert_array_equal(result['H'] + result['W'], np.full(expected.shape, 4.))
    np.testing.assert_array_equal(result['valid'], raw['valid'])
    flipped = pulse.contrasts(*(dict(side, arm_context=side['arm_context'][:, ::-1]) for side in (x_arm, y_arm, skip)))
    np.testing.assert_array_equal(flipped['D'], -result['D'])
    with pytest.raises(AssertionError):
        pulse.contrasts(x_arm, dict(y_arm, source_row=y_arm['source_row'][:, :, ::-1]), skip)
