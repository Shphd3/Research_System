from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from pair_response import responses
from per_layer import PerLayer, _apply_rotary
from sae_step import Direction, Stepper, _fp32, _rotate_query


def fixture(match='gg', lexical=False, first_window=None, *, condition=None, coupling=None):
    torch.manual_seed(192)
    model = PerLayer(vocab=31, dim=16, heads=4, span=23, experts=4, hidden=12, depth=3,
                     balance='aux', rotary=True, rotary_layers='rrr', last_phase='heads',
                     match=match, lexical=lexical, first_window=first_window,
                     condition=condition, coupling=coupling)
    model.eval().requires_grad_(False)
    rows = torch.randint(31, (4, 24))
    pos = torch.tensor([0, 3, 16, 22])
    return model, rows, pos


def native(model, rows, pos):
    index = torch.arange(len(rows))
    out = model(rows[:, :-1], trace=True)
    logits = out['logits'][index, pos]
    return out, logits, F.cross_entropy(logits, rows[index, pos + 1], reduction='none')


def group_parameters(model, stepper, group):
    return tuple(model.layers[-1].get_parameter(name.removeprefix('last.')) for name in stepper.groups[group])


def test_selected_query_rope_is_exactly_native_with_float64_phases():
    model, rows, pos = fixture()
    q = torch.randn(len(rows), model.heads, model.span, model.head_dim, dtype=torch.float32)
    cos, sin = model._phase_cos, model._phase_sin
    assert cos.dtype == sin.dtype == torch.float64
    index = torch.arange(len(rows))
    selected = q.transpose(1, 2)[index, pos]
    expected = _apply_rotary(q, cos, sin).transpose(1, 2)[index, pos]
    actual = _rotate_query(selected, cos.transpose(0, 1)[pos], sin.transpose(0, 1)[pos])
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(('match', 'lexical', 'window', 'condition', 'coupling'), [
    ('gg', True, 16, None, None),
    ('fg', True, 16, 'g', 'stack'),
    ('gf', False, 4, None, None),
])
def test_selected_position_matches_native_logits_nll_features_and_gradients(match, lexical, window, condition, coupling):
    model, rows, pos = fixture(match, lexical, window, condition=condition, coupling=coupling)
    stepper = Stepper(model)
    cache = stepper.cache(rows, pos)
    result = stepper.read(cache)
    index = torch.arange(len(rows))
    last = model.layers[-1]
    expected_groups = {
        'qk': (*last.attn.q_proj.parameters(), last.attn.k_proj.weight),
        'v': (last.attn.v_proj.weight,),
        'ffn': (last.expert_w1, last.expert_w2),
        'router': (last.router.weight,),
    }
    for group, parameters in expected_groups.items():
        assert tuple(map(id, group_parameters(model, stepper, group))) == tuple(map(id, parameters))
    torch.testing.assert_close(cache.target, rows[index, pos + 1])
    assert result['logits'].dtype == result['nll'].dtype == torch.float32
    with torch.no_grad(), _fp32(torch.device('cpu')):
        trace, logits, nll = native(model, rows, pos)
        norm = last.norm1
        torch.testing.assert_close(cache.q, norm(trace['q_input'][index, pos]), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(cache.k, norm(trace['k_input']), atol=2e-6, rtol=1e-5)
        v_source = model.tok_emb(rows[:, :-1]) if lexical else trace['context']
        torch.testing.assert_close(cache.v, norm(v_source), atol=2e-6, rtol=1e-5)
        if condition is None:
            assert cache.condition is None
        else:
            torch.testing.assert_close(cache.condition, norm(trace['q_condition'][index, pos]), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(cache.F, norm(trace['fine'][index, pos]), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(cache.G, norm(trace['context'][index, pos]), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(result['logits'], logits, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(result['nll'], nll, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(result['scores'], trace['scores'][index, pos, -1], atol=3e-6, rtol=2e-5)
    chosen = trace['weights'][index, pos, -1].ne(0).nonzero()[:, 1].reshape(-1, 2)
    torch.testing.assert_close(result['top2'].sort(-1).values, chosen)
    losses, pairs = responses(model, result['h'], result['X'], result['scores'], cache.target)
    torch.testing.assert_close(pairs, result['pair'])
    torch.testing.assert_close(losses[index, pairs], result['nll'], atol=3e-6, rtol=2e-5)
    for group in stepper.groups:
        reference = deepcopy(model)
        params = group_parameters(reference, stepper, group)
        for p in params:
            p.requires_grad_(True)
        with _fp32(torch.device('cpu')):
            _, _, target_losses = native(reference, rows, pos)
            grads = torch.autograd.grad(target_losses.mean(), params)
        direction = stepper.gradient(cache, group, batch_size=2)
        for actual, expected in zip(direction.values, grads, strict=True):
            torch.testing.assert_close(actual * direction.grad_norm, expected, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize('group', ['qk', 'v', 'ffn', 'router'])
def test_cross_sample_sweep_matches_explicit_full_model_update(group):
    model, rows, pos = fixture('fg', True, 16, condition='g', coupling='stack')
    stepper = Stepper(model)
    source = stepper.cache(rows[:2], pos[:2])
    target = stepper.cache(rows[2:], pos[2:])
    directions = stepper.gradient(source, group, per_sample=True, batch_size=2)
    original = deepcopy(model.state_dict())
    result = stepper.sweep(target, directions, etas=(0., .03), batch_size=1)
    assert result['improvement'].shape == (2, 2, 2)
    assert not result['improvement'][:, 0].any() and not result['switched'][:, 0].any()
    torch.testing.assert_close(result['applied_norm'][:, 1], torch.full((2,), .03), atol=3e-6, rtol=0)
    with torch.no_grad(), _fp32(torch.device('cpu')):
        for index, direction in enumerate(directions):
            reference = deepcopy(model)
            for parameter, delta in zip(group_parameters(reference, stepper, group), direction.values, strict=True):
                parameter.sub_(.03 * delta)
            trace, _, after = native(reference, rows[2:], pos[2:])
            score = trace['scores'][torch.arange(2), pos[2:], -1]
            _, expected_pair = responses(model, stepper.read(target)['h'], stepper.read(target)['X'], score, target.target)
            torch.testing.assert_close(result['improvement'][index, 1], result['before'] - after, atol=4e-6, rtol=2e-5)
            torch.testing.assert_close(result['pair'][index, 1], expected_pair)
            assert torch.equal(result['switched'][index, 1], expected_pair != result['baseline_pair'])
    for name, value in model.state_dict().items():
        assert torch.equal(value, original[name])
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


def test_improvement_sign_and_causality():
    model, rows, pos = fixture('gf', True, 3)
    stepper = Stepper(model)
    cache = stepper.cache(rows, pos)
    changed = rows.clone()
    future = torch.arange(rows.shape[1])[None] > pos[:, None]
    changed[future] = (changed[future] + 1) % model.vocab
    changed_cache = stepper.cache(changed, pos)
    torch.testing.assert_close(changed_cache.target, (cache.target + 1) % model.vocab)
    torch.testing.assert_close(stepper.read(changed_cache)['logits'], stepper.read(cache)['logits'],
                               atol=3e-6, rtol=2e-5)
    # A same-example update is used here only to test the sign convention.
    source = cache[:1]
    result = stepper.sweep(source, (stepper.gradient(source, 'v'),), etas=(.001,))
    assert result['improvement'][0, 0, 0] > 0


def test_zero_gradient_and_router_tie():
    model, rows, pos = fixture()
    with torch.no_grad():
        model.layers[-1].router.weight.zero_()
        model.lm_head.weight.zero_()
    stepper = Stepper(model)
    cache = stepper.cache(rows, pos)
    direction = stepper.gradient(cache[:2], 'router')
    assert direction.grad_norm.item() == 0 and not direction.values[0].any()
    result = stepper.sweep(cache[2:], (direction,))
    assert not result['applied_norm'].any() and not result['improvement'].any()
    assert not result['baseline_margin'].any() and not result['switched'].any()
    ordinary = stepper.read(cache[2:])
    _, pair = responses(model, ordinary['h'], ordinary['X'], ordinary['scores'], cache[2:].target)
    torch.testing.assert_close(pair, ordinary['pair'])
    weight = model.layers[-1].router.weight
    row = ordinary['X'][0]
    alternatives = [i for i in range(4) if i not in ordinary['top2'][0].tolist()]
    delta = torch.zeros_like(weight)
    delta[alternatives[0]] = -row / row.norm()
    forced = Direction('router', (delta,), torch.ones(()))
    shifted = stepper.sweep(cache[2:3], (forced,))
    assert shifted['switched'][0, 0, 0] and not weight.any()
