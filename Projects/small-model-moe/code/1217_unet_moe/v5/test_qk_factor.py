from copy import deepcopy
import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import qk_factor as factor
import qk_factor_run as runner
from test_qk_bridge import exact, fixture


def make(read, site='all', *, init='identity', guard=False):
    base, _, _, words = fixture()
    tables = (torch.full((12, 32), .1), torch.full((12, 32), .2))
    lookup = torch.rand((base.vocab, 2), generator=torch.Generator().manual_seed(13))
    arm = dict(label='toy', read=read, site=site, init=init, guard=guard, table='public_attention',
               prior='causal', lr=.02, router_lr=.01)
    return factor.Factor(base, tables, lookup, arm, 7), base, words, arm, tables, lookup


def test_seeded_learned_gate_initialization():
    _, base, _, arm, _, lookup = make('four')
    seed = 82400
    shape = (factor.data.PAIR_WORDS, factor.TABLE_WIDTH)
    rng = torch.Generator(device='cpu').manual_seed(19)
    tables = tuple(F.normalize(torch.randn(shape, generator=rng, dtype=torch.float32), dim=-1)
                   * math.sqrt(factor.TABLE_WIDTH) for _ in range(2))

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        reference = torch.nn.Linear(factor.TABLE_WIDTH, factor.ROUTES, device='cpu', dtype=torch.float32)
        torch.nn.init.normal_(reference.weight, mean=0., std=.01)
    bias = torch.tensor([math.log(.55 / .45) + math.log(3), 0., 0., 0.], dtype=torch.float32)

    before = torch.random.get_rng_state()
    for read in factor.LEARNED:
        for init in ('identity', 'cancel'):
            model = factor.Factor(base, tables, lookup, dict(arm, read=read, init=init), seed)
            assert torch.equal(torch.random.get_rng_state(), before), (read, init)
            torch.testing.assert_close(model.gate.weight, reference.weight, atol=0., rtol=0.)
            torch.testing.assert_close(model.gate.bias, bias, atol=0., rtol=0.)
            with torch.no_grad():
                grid = model.gate_grid()
            assert grid.shape == (shape[0], shape[0], factor.ROUTES)
            assert grid.argmax(-1).eq(0).all(), (read, init)


@pytest.mark.parametrize('read', factor.READS)
@pytest.mark.parametrize('site', ['first', 'all'])
@pytest.mark.parametrize('bf16', [False, True])
def test_initial_hard_logits_and_attention_match_native(read, site, bf16):
    model, base, x, _, _, _ = make(read, site, init='cancel' if read in factor.LEARNED else 'identity')
    group = torch.zeros(len(x), dtype=torch.long) if read == 'oracle' else None
    native, mass = factor.standard.evaluate(base, x, bf16=bf16)
    with patch('per_layer.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as call:
        actual = factor.evaluate(model, x, group, bf16=bf16)
        assert call.call_count == base.depth
        assert all(item.args[0].shape[0] == len(x) for item in call.call_args_list)
    exact(actual, (native, mass))
    if read in factor.LEARNED:
        assert model.gate_grid().argmax(-1).eq(0).all()
        assert (model.private < 0).all()


@pytest.mark.parametrize('site', ['first', 'all'])
@torch.no_grad()
def test_vectorized_reads_blend_and_signed_query_site(site):
    model, base, x, _, tables, lookup = make('four', site, init='cancel')
    raw, _, log_gate, _ = model(x, training_read=True)
    oracle, _, _, _, _, _ = make('oracle', site)
    oracle.private.copy_(model.private)
    for route in range(factor.ROUTES):
        logits, _, _, _ = oracle(x, torch.full((len(x),), route))
        torch.testing.assert_close(raw[:, route], logits, atol=1e-6, rtol=1e-5)
    blend, _, _, _, _, _ = make('blend', site, init='cancel')
    direct, _, _, _, _, _ = make('direct', site)
    effect = log_gate.exp() @ model.coefficients()
    got, _, _, _ = blend(x, training_read=True)
    direct.direct.bias.copy_(effect[0])
    expected, _, _, _ = direct(x)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
    assert model.components(x).dtype == torch.float32
    with patch('per_layer.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as call:
        base(x, last=True)
        oracle(x, torch.ones(len(x), dtype=torch.long))
    q, k, v = call.call_args_list[0].args
    qp, kp, vp = call.call_args_list[base.depth].args
    exact(q[:, :, :-1], qp[:, :, :-1])
    exact((k, v), (kp, vp))
    assert not torch.equal(q[:, :, -1], qp[:, :, -1])


@pytest.mark.parametrize('read', factor.LEARNED)
def test_guard_skips_adam_after_nonzero_moments(read):
    model, _, x, arm, _, _ = make(read, init='cancel', guard=True)
    optimizer = factor.optimizer_for(model, arm)
    y = torch.tensor([0, 2, 5])
    first = factor.update(model, optimizer, x, y, bf16=False)
    assert first['admitted'] == len(x)
    assert any(state['exp_avg'].count_nonzero() for state in optimizer.state.values())
    with torch.no_grad():
        model.gate.bias[0] = 100
    before = runner.compact_state(model)
    adam = deepcopy(optimizer.state_dict())
    blocked = factor.update(model, optimizer, x, y, bf16=False)
    assert blocked['admitted'] == 0 and blocked['update_ce'] == 0 and blocked['ce'] > 0
    exact(runner.compact_state(model), before)
    factor.standard.assert_state_equal(optimizer.state_dict(), adam)
    runner.verify_clock(optimizer, 1)


def test_marginal_ce_and_posterior_use_observed_answer_only():
    raw = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4).remainder(7).requires_grad_()
    gate = torch.tensor([[.1, .2, .3, .4], [.4, .3, .2, .1]]).log()
    target = torch.tensor([1, 3])
    answer = raw.softmax(-1)[torch.arange(2)[:, None], torch.arange(4), target[:, None]]
    joint = answer * gate.exp()
    loss, posterior = factor.answer_terms(raw, target, gate)
    torch.testing.assert_close(loss, -joint.sum(-1).log())
    torch.testing.assert_close(posterior, joint / joint.sum(-1, keepdim=True))
    assert not posterior.requires_grad
    loss.mean().backward()
    assert raw.grad.abs().sum() > 0


@pytest.mark.parametrize('read', ['direct', *factor.LEARNED])
def test_learned_dispatch_never_accepts_a_rule_or_label(read):
    model, _, x, _, _, _ = make(read)
    with pytest.raises(AssertionError):
        model(x, torch.ones(len(x), dtype=torch.long))
    with pytest.raises(TypeError):
        model(x, target=torch.ones(len(x), dtype=torch.long))
    changed = x.clone()
    changed[:, 0] = 94
    for actual, expected in zip(model(x), model(changed), strict=True):
        if expected is None:
            assert actual is None
        else:
            exact(actual, expected)


def test_anonymous_factor_permutations():
    model, base, x, _, _, _ = make('four')
    ids = factor.evidence.query_ids(x)
    embedding = base.tok_emb.weight
    components = factor.anonymous_components(ids, embedding, model.lookup)
    exact(components, factor.anonymous_components(ids[:, [2, 0, 3, 1]], embedding, model.lookup))
    swapped = factor.anonymous_components(ids, embedding, model.lookup.flip(-1))
    coeff = torch.tensor([[[.5, -.25]]]).expand(len(x), -1, -1)
    exact(coeff @ components, coeff.flip(-1) @ swapped)


def test_budget_and_compact_adapter_optimizer_roundtrip(tmp_path):
    model, base, x, arm, tables, lookup = make('four', init='cancel')
    budget = model.budget()
    native = factor.standard.budget(base)['forward_mac_per_example']
    d = base.dim
    assert budget['trainable_parameters'] == 2 * 12 * 32 + 4 * 33 + 6
    assert budget['stored_parameters'] - budget['effective_parameters'] == base.vocab * 2
    assert budget['forward_mac_per_example'] == native + 32 * 4 + 8 * d + 2 * d
    assert budget['train_forward_mac_per_example'] == 4 * (native + 2 * d) + 32 * 4 + 8 * d
    assert budget['hard_private_active_parameters'] == budget['hard_public_active_parameters'] + 2
    optimizer = factor.optimizer_for(model, arm)
    factor.update(model, optimizer, x, torch.tensor([0, 2, 5]), bf16=False)
    state = runner.compact_state(model)
    assert set(state) == {'A', 'B', 'private', 'lookup', 'gate.weight', 'gate.bias'}
    path = tmp_path / 'adapter.pt'
    torch.save(dict(adapter=state, optimizer=optimizer.state_dict()), path)
    saved = torch.load(path, weights_only=True)
    restored = factor.Factor(base, tables, lookup, arm, 7)
    runner.restore_compact(restored, saved['adapter'])
    opt = factor.optimizer_for(restored, arm)
    opt.load_state_dict(saved['optimizer'])
    runner.verify_clock(opt, 1)
    factor.standard.assert_state_equal(opt.state_dict(), optimizer.state_dict())
    exact(restored(x)[0], model(x)[0])
    exact(restored.gate_grid(), model.gate_grid())
    assert all(not p.requires_grad and p.grad is None for p in model.backbone.parameters())
    exact(model.backbone.state_dict(), base.state_dict())


def test_config_rejects_guard_or_cancel_on_oracle_and_direct():
    _, _, _, arm, _, _ = make('four')
    cfg = dict(worlds=[82400], warm_run='q4d', warm_label='rows08', prior_run='q6c', arms=[arm])
    runner.validate_config(cfg)
    for read in ('oracle', 'direct'):
        for incompatible in (dict(guard=True), dict(init='cancel')):
            with pytest.raises(AssertionError):
                runner.validate_config(dict(cfg, arms=[dict(arm, read=read, **incompatible)]))


def test_neutral_is_oracle_only_in_config_and_model():
    _, base, _, arm, tables, lookup = make('oracle', init='neutral')
    cfg = dict(worlds=[82400], warm_run='q4d', warm_label='rows08', prior_run='q6c', arms=[arm])
    runner.validate_config(cfg)
    for read in ('direct', *factor.LEARNED):
        wrong = dict(arm, read=read)
        with pytest.raises(AssertionError):
            runner.validate_config(dict(cfg, arms=[wrong]))
        with pytest.raises(AssertionError):
            factor.Factor(base, tables, lookup, wrong, 7)


def oracle_panels(x):
    return {'tail_held': {'x': [x] * factor.ROUTES,
                          'e': [torch.full((len(x),), route) for route in range(factor.ROUTES)]}}


@pytest.mark.parametrize('site', ['all', 'first'])
@pytest.mark.parametrize('init, private_value', [('identity', 0.), ('neutral', -1.)])
def test_oracle_start_and_parity_record(site, init, private_value):
    model, base, x, arm, tables, lookup = make('oracle', site, init=init)
    other_seed = factor.Factor(base, tables, lookup, arm, 81)
    expected = torch.full((factor.ROUTES, factor.FACTORS), private_value)
    expected[0].zero_()
    exact(model.coefficients(), expected)
    exact(other_seed.coefficients(), expected)
    assert runner.verify_warm(base, model, oracle_panels(x)) == dict(
        warm_parity=init == 'identity', public_parity=True,
        heldout_private_route_step0_parity_guaranteed=init == 'identity',
    )
    with pytest.raises(AssertionError):
        model(x)


@pytest.mark.parametrize('init', ['identity', 'neutral'])
def test_warm_verification_rejects_wrong_private_initialization(init):
    model, base, x, _, _, _ = make('oracle', init=init)
    with torch.no_grad():
        model.private[2, 1] += .125
    with pytest.raises(AssertionError, match='Oracle initial coefficients differ'):
        runner.verify_warm(base, model, oracle_panels(x))


@pytest.mark.parametrize('check', ['forced_public', 'true_public', 'forced_private'])
def test_warm_verification_rejects_required_prediction_mismatches(check):
    init = 'identity' if check == 'forced_private' else 'neutral'
    model, base, x, _, _, _ = make('oracle', init=init)
    panels = oracle_panels(x)
    panel = panels['tail_held']
    panel['x'][1] = x.clone()
    evaluate = factor.evaluate

    def corrupted(model, words, group):
        logits, mass = evaluate(model, words, group)
        wrong = (
            (check == 'forced_public' and words is panel['x'][1] and group.eq(0).all())
            or (check == 'true_public' and group is panel['e'][0])
            or (check == 'forced_private' and words is panel['x'][1] and group.eq(3).all())
        )
        return (logits + 1., mass) if wrong else (logits, mass)

    with patch.object(factor, 'evaluate', side_effect=corrupted), pytest.raises(AssertionError):
        runner.verify_warm(base, model, panels)
