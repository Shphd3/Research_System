from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from e1_model import E1
from g1_fork import episode, installed, score, token_nll
from per_layer import PerLayer


A = torch.tensor([[1, 2, 3, 4, 5]])
B = torch.tensor([[6, 3, 2, 5, 4]])
C = torch.tensor([[5, 4, 3, 2, 1]])


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(40)
        base = PerLayer(vocab=13, dim=8, heads=2, span=8, experts=3, hidden=12,
                        depth=3, balance='aux', rotary=True)
        model = E1(base, 'split')
    with torch.no_grad():
        model.adapters[1].gate.bias[1] += 2.
    opt = torch.optim.AdamW(base.parameters(), lr=torch.tensor(.002), betas=(.9, .95))
    out = model(C[:, :-1])
    (token_nll(out, C[:, 1:]).mean() + .01 * out['aux']).backward()
    torch.nn.utils.clip_grad_norm_(base.parameters(), 1.)
    opt.step()
    return model, opt


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


def test_delayed_episode_replays_and_leaves_source_and_optimizer_untouched():
    model, opt = fixture()
    original = deepcopy(model.state_dict())
    gradients = [p.grad.clone() for p in model.base.parameters()]
    moments = deepcopy(opt.state_dict())
    adapter = model.adapters[1]
    rng = torch.get_rng_state()
    args = dict(layer=1, expert=1, lr=.01)
    one = episode(model, opt, A, B, (rows for rows in (C, A)), **args)
    two = episode(model, opt, A, B, (C, A), **args)
    exact(one, two)
    exact(model.state_dict(), original)
    exact(opt.state_dict(), moments)
    exact([p.grad for p in model.base.parameters()], gradients)
    exact(torch.get_rng_state(), rng)
    assert model.training and model.adapters[1] is adapter
    assert all(value.device.type == 'cpu' for value in one.values())
    assert one['a_forwards'] == one['a_backwards'] == 1
    assert one['b_reference_forwards'] == one['b_reference_backwards'] == 1
    assert one['c_none'].shape == (2, 4)
    assert one['forwards_none'] == 6 and one['forwards_shared'] == one['forwards_private'] == 5
    assert all(one['backwards_' + branch] == 2 for branch in ('none', 'shared', 'private'))
    replay, replay_opt = deepcopy((model, opt))
    replay.eval()
    for words in (C, A):
        replay_opt.zero_grad(set_to_none=True)
        out = replay(words[:, :-1])
        (token_nll(out, words[:, 1:]).mean() + .01 * out['aux']).backward()
        torch.nn.utils.clip_grad_norm_(replay.base.parameters(), 1.)
        replay_opt.step()
    with torch.no_grad():
        native = token_nll(replay(B[:, :-1]), B[:, 1:])
    exact(one['b_free_none'], native)


def test_zero_amplitude_identical_across_branches_with_c():
    model, opt = fixture()
    row = episode(model, opt, A, B, [C, A], layer=1, expert=1, lr=0.)
    assert row['write_l2'] == 0.
    for action in ('shared', 'private'):
        exact(row['b_immediate_' + action], row['b_start'])
        exact(row['b_late_' + action], row['b_fixed_none'])
        exact(row['b_fixed_' + action], row['b_fixed_none'])
        exact(row['b_free_' + action], row['b_free_none'])
        exact(row['c_' + action], row['c_none'])


def test_zero_c_and_first_order_improvement_on_matched_documents():
    model, opt = fixture()
    row = episode(model, opt, A, A, (), layer=1, expert=1, lr=.001)
    assert row['a_selected'] == A.shape[1] - 1 and row['a_share'] == 1.
    exact(row['a_grad'], row['b_grad'])
    torch.testing.assert_close(row['b_grad_cosine'], torch.tensor(1.))
    assert row['b_predicted_improvement'] > 0.
    observed = (row['b_start'] - row['b_fixed_private']).mean()
    torch.testing.assert_close(observed, row['b_predicted_improvement'], rtol=.04, atol=2e-7)
    exact(row['b_fixed_none'], row['b_start'])
    exact(row['b_immediate_shared'], row['b_immediate_private'])
    for action in ('shared', 'private'):
        exact(row['b_late_' + action], row['b_immediate_' + action])
        exact(row['b_fixed_' + action], row['b_immediate_' + action])
        exact(row['b_free_' + action], row['b_fixed_' + action])
        assert row['c_' + action].shape == (0, 4)
        assert row['b_switch_' + action] == 0.


def test_mismatched_group_is_untouched_by_private_write_and_features_are_causal():
    model, opt = fixture()
    a = torch.tensor([[1, 1, 1, 1, 2]])
    b = torch.tensor([[2, 2, 2, 2, 1]])
    chosen = model.adapters[0]
    with torch.no_grad():
        first, other = model.base.layers[0].norm1(model.base.tok_emb(torch.tensor([1, 2])))
        direction = first - other
        chosen.gate.weight.zero_()
        chosen.gate.bias.copy_(torch.tensor([0., 0., -100., -100.]))
        chosen.gate.weight[1].copy_(direction)
        chosen.gate.bias[1].copy_(-direction.dot((first + other) / 2))
    row = episode(model, opt, a, b, (), layer=0, expert=1, lr=.03)
    assert row['a_routes'].eq(1).all() and row['b_routes'].eq(0).all()
    exact(row['b_immediate_private'], row['b_start'])
    assert not torch.equal(row['b_immediate_shared'], row['b_start'])
    assert row['b_predicted_improvement'] == 0. and row['b_grad_cosine'].isnan()
    changed = a.clone()
    changed[:, -1] = 5
    second = episode(model, opt, changed, b, (), layer=0, expert=1, lr=.03)
    for key in ('a_routes', 'a_selected', 'a_share', 'a_hidden', 'a_probs', 'a_relative_position', 'a_logit_norm'):
        exact(row[key], second[key])
    zero = torch.zeros(model.base.dim)
    model.eval()
    with torch.no_grad(), installed(model, 1, 1, 'none', zero) as prefix:
        expected = model(a[:, :2])['logits']
    with torch.no_grad(), installed(model, 1, 1, 'none', zero) as full:
        actual = model(b.clone().index_copy(1, torch.arange(2), a[:, :2])[:, :-1])['logits']
    exact(prefix.hard, full.hard[:, :2])
    torch.testing.assert_close(expected, actual[:, :2], atol=1e-6, rtol=1e-6)


def test_fixed_scores_keep_original_lane_when_free_gate_switches():
    model, _ = fixture()
    model.eval()
    zero = torch.zeros(model.base.dim)
    original, routes = score(model, B, 1, 1, 'none', zero)
    with torch.no_grad():
        model.adapters[1].gate.bias[2] += 10.
        assert model.adapters[1].bank()[1].ne(model.adapters[1].bank()[2]).any()
    fixed, natural = score(model, B, 1, 1, 'none', zero, routes)
    free, current = score(model, B, 1, 1, 'none', zero)
    exact(fixed, original)
    exact(current, natural)
    assert current.ne(routes).all() and not torch.equal(free, fixed)
    with torch.no_grad():
        exact(free, F.cross_entropy(model(B[:, :-1])['logits'].flatten(0, 1), B[:, 1:].flatten(),
                                    reduction='none').reshape_as(free))


def test_empty_a_group_returns_before_consuming_c():
    model, opt = fixture()

    def never():
        pytest.fail('C was consumed for an empty A group')
        yield C

    row = episode(model, opt, A, B, never(), layer=1, expert=3, lr=.01)
    assert row['a_selected'] == row['a_share'] == row['a_backwards'] == 0
    assert row['a_forwards'] == 1 and 'write' not in row and 'b_start' not in row
