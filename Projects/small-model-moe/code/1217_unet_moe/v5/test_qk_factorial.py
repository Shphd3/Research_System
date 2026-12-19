from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

import qk_aggregate as agg
import qk_tournament as tournament
from test_qk_core import batch
from test_qk_tournament import RATES, fork, same, single_cpu_thread


CONDITION = ('A', 'B', 'gate_weight', 'gate_bias')
OPTIONS = dict(rates=RATES, read='probability', parts='k', value='shared')
CREDIT = (
    ('postpost', True, True, True, True),
    ('priorpost', False, True, True, True),
    ('postexpect', True, False, True, True),
    ('priorexpect', False, False, True, True),
    ('private', True, True, True, False),
    ('gateonly', True, True, False, True),
)


@torch.no_grad()
def set_admission(model, x, case):
    x[:, 42] = 71 + torch.arange(len(x)) % 2
    model.A[:, 0] = 1.
    model.A[1, 0] = -1.
    model.B[:, 0] = 1.
    model.gate.head.weight.zero_()
    model.gate.head.weight[0, 0] = 4.
    model.gate.head.bias.zero_()
    model.gate.head.bias[0] = {'all': -4., 'mixed': 4., 'none': 10.}[case]
    if case == 'mixed':
        return x[:, 42].eq(72)
    return torch.full((len(x),), case == 'all', dtype=torch.bool)


def reference_gradients(model, x, y, admit, k_post, gate_post, mask_k, mask_gate):
    log_pi, scores, _, _ = agg._read(model, x, 'probability', 'k', 'native')
    log_y = scores.log_softmax(-1)[torch.arange(len(x))[:, None], torch.arange(4), y[:, None]]
    joint = log_pi + log_y
    loss = -joint.logsumexp(-1).mean()
    pi, posterior = log_pi.exp(), joint.detach().softmax(-1)
    same(pi[:, 0].detach() < .95, admit)
    k_credit = posterior if k_post else pi.detach()
    k_terms = k_credit * log_y
    if mask_k:
        k_terms = k_terms[admit]
    k_grad, = torch.autograd.grad(-k_terms.sum() / len(x), model.K, retain_graph=True)
    gate_terms = posterior * log_pi if gate_post else pi * log_y.detach()
    if mask_gate:
        gate_terms = gate_terms[admit]
    tensors = (model.A, model.B, model.gate.head.weight, model.gate.head.bias)
    gate_grads = torch.autograd.grad(-gate_terms.sum() / len(x), tensors, retain_graph=True)
    v_grad, = torch.autograd.grad(loss, model.V)
    load = posterior[admit].sum(0) if mask_k else posterior.sum(0)
    return loss.detach(), load, dict(K=k_grad, V=v_grad, **dict(zip(CONDITION, gate_grads, strict=True)))


@pytest.mark.parametrize('case', ('all', 'mixed', 'none'))
@pytest.mark.parametrize('write,k_post,gate_post,mask_k,mask_gate', CREDIT)
def test_local_gradients_and_adam(fork, single_cpu_thread, case, write, k_post, gate_post, mask_k, mask_gate):
    warm, afree = fork
    model, adam = tournament.start(warm, afree, 700073, 'knear')
    x, y = batch()
    x = x.clone()
    admit = set_admission(model, x, case)
    loss, load, grads = reference_gradients(model, x, y, admit, k_post, gate_post, mask_k, mask_gate)
    before = deepcopy(model.state_dict())
    native, native_adam = deepcopy((model, adam))
    ordinary = agg.step(native, native_adam, x, y, **OPTIONS)
    with patch.object(agg, '_read', wraps=agg._read) as read:
        actual = agg.step(model, adam, x, y, write=write, **OPTIONS)
    assert read.call_count == 1
    same(actual['loss'], loss)
    same(actual['loss'], ordinary['loss'])
    same(actual['responsibility_mass'], ordinary['responsibility_mass'])
    torch.testing.assert_close(actual['assigned_load'], load)
    assert actual['admitted'] == int(admit.sum())
    k_steps = int(not mask_k or case != 'none')
    gate_steps = int(not mask_gate or case != 'none')
    assert adam.qk_steps.tolist() == [0, k_steps, k_steps, k_steps]
    assert adam.condition_steps.item() == gate_steps
    assert adam.value_steps.item() == 1
    assert not actual['grad_norm']['Q'].any()
    for name in ('Q', 'Q0', 'K0', 'W'):
        same(model.state_dict()[name], before[name])
    same(model.K[0], before['K'][0])
    same((adam.Q_m, adam.Q_v), (torch.zeros_like(adam.Q_m), torch.zeros_like(adam.Q_v)))
    for name, grad in grads.items():
        if name == 'K':
            grad = grad.clone()
            grad[0].zero_()
        torch.testing.assert_close(getattr(adam, name + '_m'), .1 * grad, atol=1e-8, rtol=1e-5)
        torch.testing.assert_close(getattr(adam, name + '_v'), .05 * grad.square(), atol=1e-10, rtol=1e-5)
    same((model.V, adam.V_m, adam.V_v), (native.V, native_adam.V_m, native_adam.V_v))
    if write == 'gateonly':
        same((model.K, adam.K_m, adam.K_v), (native.K, native_adam.K_m, native_adam.K_v))
    if write == 'private':
        same(model.gate.state_dict(), native.gate.state_dict())
        same((model.A, model.B), (native.A, native.B))
    if gate_steps == 0:
        for name in ('A', 'B', 'gate.head.weight', 'gate.head.bias'):
            same(model.state_dict()[name], before[name])
    if k_steps == 0:
        same(model.K, before['K'])
    if mask_gate and case == 'mixed':
        # The protected cue appears only in A row 0 of this batch.
        same(model.A[0], before['A'][0])
        same(adam.A_m[0], torch.zeros_like(adam.A_m[0]))
        same(adam.A_v[0], torch.zeros_like(adam.A_v[0]))


@pytest.mark.parametrize('case', ('all', 'mixed', 'none'))
def test_postpost_matches_both(fork, single_cpu_thread, case):
    warm, afree = fork
    model, adam = tournament.start(warm, afree, 700073, 'postpost')
    if case == 'all':
        model.double()
        adam.double()
    x, y = batch()
    x = x.clone()
    set_admission(model, x, case)
    reference, ref_adam = deepcopy((model, adam))
    expected = agg.step(reference, ref_adam, x, y, write='both', **OPTIONS)
    actual = agg.step(model, adam, x, y, write='postpost', **OPTIONS)
    same(actual['loss'], expected['loss'])
    same(actual['assigned_load'], expected['assigned_load'])
    if case == 'all':
        # Adam can amplify rounding in near-zero gradients by up to lr / eps on step one.
        torch.testing.assert_close(adam.state_dict(), ref_adam.state_dict(), atol=1e-14, rtol=0.)
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=5e-9, rtol=0.)
    else:
        same(model.state_dict(), reference.state_dict())
        same(adam.state_dict(), ref_adam.state_dict())


@pytest.mark.parametrize('write', (*agg.FACTORIAL_WRITES, 'gateonly'))
def test_zero_admission_preserves_paused_moments(fork, single_cpu_thread, write):
    warm, afree = fork
    model, adam = tournament.start(warm, afree, 700073, 'knear')
    x, y = batch()
    x = x.clone()
    set_admission(model, x, 'all')
    agg.step(model, adam, x, y, write=write, **OPTIONS)
    set_admission(model, x, 'none')
    before = deepcopy(adam.state_dict())
    weights = deepcopy(model.state_dict())
    blocked = agg.step(model, adam, x, y, write=write, **OPTIONS)
    assert blocked['admitted'] == 0
    assert adam.condition_steps.item() == 1 and adam.value_steps.item() == 2
    for name in CONDITION:
        for suffix in ('_m', '_v'):
            key = name + suffix
            same(adam.state_dict()[key], before[key])
    for name in ('A', 'B', 'gate.head.weight', 'gate.head.bias'):
        same(model.state_dict()[name], weights[name])
    if write == 'gateonly':
        assert adam.qk_steps.tolist() == [0, 2, 2, 2]
    else:
        same(adam.qk_steps, before['qk_steps'])
        same((model.K, adam.K_m, adam.K_v), (weights['K'], before['K_m'], before['K_v']))


@pytest.mark.parametrize('mode,write', (
    ('postpost', 'postpost'), ('priorpost', 'priorpost'), ('postexpect', 'postexpect'),
    ('priorexpect', 'priorexpect'), ('kprotect', 'private'), ('gprotect', 'gateonly'),
))
def test_new_modes_share_the_native_fork_and_priors(fork, mode, write):
    warm, afree = fork
    reference, ref_adam = tournament.start(warm, afree, 700073, 'knear')
    model, adam = tournament.start(warm, afree, 700073, mode)
    assert mode in tournament.MODES and mode in tournament.NEAR_K
    assert tournament.DESIGNS[mode] == ('probability', 'k', 'native', write)
    same(model.state_dict(), reference.state_dict())
    same(adam.state_dict(), ref_adam.state_dict())
    same((model.A, model.B), (afree.A, afree.B))


@pytest.mark.parametrize('write', (*agg.FACTORIAL_WRITES, 'gateonly'))
@pytest.mark.parametrize('read,parts,value,matcher', (
    ('expected', 'k', 'shared', None), ('channels', 'k', 'shared', None),
    ('probability', 'q', 'shared', None), ('probability', 'k', 'frozen', None),
    ('probability', 'k', 'shared', 'wbase'), ('probability', 'k', 'shared', 'free'),
))
def test_new_writes_reject_unsupported_paths(fork, write, read, parts, value, matcher):
    warm, _ = fork
    model, adam = agg.fork(warm, 700073, parts=parts, value=value, free_lr=.02 if matcher == 'free' else 0.)
    if matcher == 'wbase':
        agg.install_private_match(model, matcher, parts, 700073)
    x, y = batch()
    with pytest.raises(AssertionError):
        agg.step(model, adam, x, y, rates=RATES, read=read, parts=parts, value=value, write=write)
