import pytest
import torch

import e131_pool as pool


@pytest.mark.parametrize('rule', pool.POOL_RULES)
@pytest.mark.parametrize('mix', [.4, 1.])
def test_pool_reference_and_native_expert_norm(rule, mix):
    v = torch.tensor([[[1., 4., 3.], [2., 8., 7.]], [[9., 3., 1.], [2., 1., 4.]],
                      [[0., 0., 0.], [0., 0., 0.]]])
    m = torch.tensor([[[.4, 0., -.3], [0., 0., 0.]], [[-.1, .3, .5], [1., -.4, -.2]],
                      [[0., 0., 0.], [0., 0., 0.]]])
    e_count, h_count, d_count = v.shape
    ref = v.double()
    q = torch.ones(e_count, d_count, dtype=torch.float64)
    for e in range(e_count):
        total = ref[e].sum().item()
        if total:
            q[e] = ref[e].sum(dim=0) * d_count / total
    p = q.sum(dim=0) / e_count
    candidate = torch.empty_like(ref)
    for e in range(e_count):
        for h in range(h_count):
            row = ref[e, h].sum() / d_count
            for d in range(d_count):
                if rule == 'row':
                    star = row
                elif rule == 'allrow':
                    star = ref[e, :, d].sum() / h_count
                elif rule == 'factor':
                    star = row * q[e, d]
                elif rule == 'factor_pool':
                    star = row * p[d]
                else:
                    shared = 1. if rule == 'flat' else p[(d - 97) % d_count] if rule == 'roll' else p[d]
                    star = ref[e, h, d] * (shared + 1e-8) / (q[e, d] + 1e-8)
                candidate[e, h, d] = star
    torch.testing.assert_close(pool.candidate_variance(v, rule).expand_as(v), candidate.float())
    u = m.double() / (ref.sqrt() + 1e-8)
    c = m.double() / (((1 - mix) * ref + mix * candidate).sqrt() + 1e-8)
    for e in (0, 1):
        c[e] *= u[e].flatten().norm() / c[e].flatten().norm()
    lr = torch.tensor(.003)
    delta = pool.pooled_delta(m, v, lr, rule, mix)
    torch.testing.assert_close(delta, (-lr * (c - u)).float(), atol=1e-9, rtol=1e-5)
    torch.testing.assert_close((u.float() - delta / lr).flatten(1).norm(dim=1), u.float().flatten(1).norm(dim=1))
    assert delta[2].count_nonzero() == 0 and delta[0, 1].count_nonzero() == 0


def test_beta_replaces_only_the_active_second_moment_and_matching_step():
    weight = torch.nn.Parameter(torch.tensor([[.4, -.7], [.2, -.1]]))
    weight.grad = torch.tensor([[.2, -.4], [0., .6]])
    prev = torch.tensor([[.1, .02], [0., .4]])
    m = torch.tensor([[.09, -.12], [0., .18]])
    native_v = .95 * prev + .05 * weight.grad.square()
    state = dict(step=torch.tensor(2050.), exp_avg=m, exp_avg_sq=native_v.clone())
    before = weight.detach().clone()
    lr = torch.tensor(.002)
    pool.apply_beta(weight, state, prev, lr, .99, 2050)
    assert torch.equal(weight, before) and torch.equal(state['exp_avg_sq'], native_v)
    state['step'].add_(1)
    slot = state['exp_avg_sq']
    expected_v = .99 * prev + .01 * weight.grad.square()
    expected_weight = before - lr * m / (expected_v.sqrt() + 1e-8) + lr * m / (native_v.sqrt() + 1e-8)
    pool.apply_beta(weight, state, prev, lr, .99, 2050)
    torch.testing.assert_close(weight, expected_weight)
    torch.testing.assert_close(slot, expected_v, atol=0, rtol=0)
    assert state['exp_avg_sq'] is slot and state['exp_avg'] is m and state['step'] == 2051


@pytest.mark.parametrize('site', pool.SITES[1:])
def test_layout_and_layer_selection(site):
    arch = dict(engine='per_layer', vocab=16, dim=16, hidden=5, heads=4, span=4, experts=4,
                depth=6, rotary=True, balance='aux')
    model = pool.base.engine.build(arch)
    all_weights = pool.selected_weights(model, site, 'all')
    assert len(all_weights) == 6
    for name, expected in (('early', all_weights[:3]), ('late', all_weights[3:])):
        actual = pool.selected_weights(model, site, name)
        assert [id(w) for w, _ in actual] == [id(w) for w, _ in expected]
    layer = model.layers[0]
    expected_weight = {'w1': layer.expert_w1, 'w2': layer.expert_w2, 'router': layer.router.weight,
                       **{k: getattr(layer.attn, k + '_proj').weight for k in ('q', 'k', 'v', 'o')}}
    weight, count = all_weights[0]
    assert weight is expected_weight[site]
    raw = torch.arange(weight.numel()).reshape(weight.shape)
    aligned = pool.coordinates(raw, site, count)
    expected_hidden = {'w1': 5, 'w2': 5, 'router': 1, 'o': 4, 'q': 4, 'k': 4, 'v': 4}
    assert aligned.shape == (4, expected_hidden[site], 16)
    for e, h, d in ((0, 0, 0), (3, expected_hidden[site] - 1, 15)):
        if site == 'o':
            expected = raw[d, e * 4 + h]
        elif site in ('q', 'k', 'v'):
            expected = raw[e * 4 + h, d]
        elif site == 'w1':
            expected = raw[e, d, h]
        elif site == 'w2':
            expected = raw[e, h, d]
        else:
            expected = raw[e, d]
        assert aligned[e, h, d] == expected
    assert torch.equal(pool.restore_layout(aligned + 1, site, raw.shape), raw + 1)


def test_pool_delay_lr_and_clock_with_native_iteration():
    model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.experts, layer.hidden, layer.dim = 2, 2, 3
    layer.expert_w1 = torch.nn.Parameter(torch.zeros(2, 3, 2))
    model.layers = torch.nn.ModuleList([layer])
    weight = layer.expert_w1
    lr = torch.tensor(.003)
    opt = torch.optim.AdamW([weight], lr=lr, betas=pool.base.BETAS)
    state = opt.state[weight]
    state.update(step=torch.tensor(2048.), exp_avg=torch.ones_like(weight),
                 exp_avg_sq=torch.arange(1, 13).reshape_as(weight).float())
    moments = state['exp_avg'].clone(), state['exp_avg_sq'].clone()
    # Use a one-layer selector for this synthetic update fixture.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(pool.LAYERS, 'early', range(1))

        @torch.no_grad()
        def native(cfg, model, opt, x, y, rate, guard):
            state['step'].add_(1)
            weight.add_(.5)
            return y

        wrapped = pool.corrected_iteration(native, site='w1', rule='aligned', mix=.8, delay=1, layers='early')
        assert wrapped(None, model, opt, None, 'step', torch.tensor(.9)) == 'step'
        assert torch.equal(weight, torch.full_like(weight, .5)) and state['step'] == 2049
        wrapped(None, model, opt, None, None, torch.tensor(.9))
    expected = 1. + pool.pooled_delta(*(t.transpose(1, 2) for t in moments), lr, 'aligned', .8).transpose(1, 2)
    torch.testing.assert_close(weight, expected, atol=0, rtol=0)
    assert state['step'] == 2050 and not torch.equal(weight, torch.ones_like(weight))
    for key, value in zip(('exp_avg', 'exp_avg_sq'), moments, strict=True):
        assert torch.equal(state[key], value)


@pytest.mark.parametrize('site,rule,mix', [('head', 'native', .3), ('w1', 'aligned', 0.), ('head', 'beta', .95)])
def test_exact_identity_uses_native_iteration(site, rule, mix):
    native = pool.base.engine.iteration
    policy = pool.options(site, rule, mix, 0, 'all')
    assert pool.corrected_iteration(native, **policy) is native


@pytest.mark.parametrize('args', [('head', 'aligned', .5, 0, 'all'), ('q', 'beta', .97, 0, 'all'),
                                  ('head', 'beta', 1., 0, 'all'), ('head', 'beta', .94, 0, 'all'),
                                  ('head', 'native', .5, 0, 'early'), ('w2', 'row', 1.1, 0, 'late'),
                                  ('w1', 'flat', float('nan'), 0, 'all'), ('o', 'roll', .5, -1, 'all'),
                                  ('v', 'unknown', .5, 0, 'all'), ('k', 'row', .5, 0, 'middle')])
def test_invalid_options(args):
    with pytest.raises(AssertionError):
        pool.options(*args)


@pytest.mark.parametrize('pilot', [False, True])
def test_continuation_scope_records_policy_and_restores_after_error(monkeypatch, pilot):
    receipts = []
    base = pool.base
    monkeypatch.setattr(base.u, 'seal', lambda out, metadata: receipts.append(metadata))
    original = (base.options, base.snapshot_code, base.u.seal, base.corrected_iteration)
    policy = pool.options('router', 'factor_pool', .4, 2, 'late')
    with pytest.raises(RuntimeError, match='probe'):
        with pool.continuation_scope(policy, pilot):
            fork = base.options('e70a2', 430000, .0002, 'native', 1., 0, 'identity', 0., 'all', pilot)
            assert fork['e131'] == policy and fork['e129']['mode'] == 'native'
            assert base.corrected_iteration(base.engine.iteration, 'native', 1., 0) is not base.engine.iteration
            assert base.snapshot_code is not original[1]
            suffix = '_pilot' if pilot else ''
            base.u.seal(None, dict(kind='v5_e129_continue' + suffix, settings=dict(fork=fork)))
            assert receipts[0]['kind'] == 'v5_e131_pool' + suffix
            assert receipts[0]['settings']['fork']['e131'] == policy
            raise RuntimeError('probe')
    assert (base.options, base.snapshot_code, base.u.seal, base.corrected_iteration) == original
