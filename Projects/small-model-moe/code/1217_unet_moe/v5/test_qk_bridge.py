import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from qk_bridge import Bridge
import qk_rows
import qk_standard as standard


ARM = dict(layout='rows', d=8, h=2, depth=3, hidden=12, experts=4, balance='aux')
VISIBLE = {2, 4, 7, 10, 12, 15, 18, 20, 23, 26, 28, 31, 37, 40, 42, 43}


def fixture():
    with torch.random.fork_rng(devices=[]):
        native = standard.make_model(ARM, 17, 'cpu')
    rng = torch.Generator().manual_seed(29)
    A, B = (torch.randn(12, 32, generator=rng) for _ in range(2))
    x = torch.zeros(3, 45, dtype=torch.long)
    x[:, 2:32:8] = torch.tensor([15, 15, 16, 16])
    x[:, 4:32:8] = torch.tensor([39, 40, 39, 40])
    x[:, 7:32:8] = torch.tensor([55, 57, 61, 60])
    x[:, 37] = torch.tensor([39, 40, 39])
    x[:, 40] = torch.tensor([23, 24, 25])
    x[:, 42] = torch.tensor([71, 76, 82])
    x[:, 43] = torch.tensor([83, 89, 94])
    x[:, 44] = 14
    return native, A, B, x


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize('mode', ['direct', 'route'])
@pytest.mark.parametrize('site', ['query', 'input', 'first'])
@pytest.mark.parametrize('channels', ['role', 'vector', 'state', 'offset'])
def test_zero_correction_replays_native(mode, site, channels):
    native, A, B, x = fixture()
    before = torch.random.get_rng_state()
    model = Bridge(native, A, B, mode, site, channels, seed=23)
    exact(torch.random.get_rng_state(), before)
    assert model.balance == 'aux' and model.mode == 'standard'
    assert set(model(x)) == {'logits', 'aux', 'loads'}
    for last in (False, True):
        want = native(x, last=last, trace=True)
        got = model(x, last=last, trace=True)
        for key in want:
            exact(got[key], want[key])
        assert not got['effect'].count_nonzero()
        if mode == 'direct':
            assert got['route_probs'] is None
        else:
            expected = model.gate(A[x[:, 42] - 71] * B[x[:, 43] - 83]).softmax(-1)
            exact(got['route_probs'], expected)
        torch.testing.assert_close(got['attention'], standard.position_attention(native, want))
        assert (got['attention'].sum(-1) < 1).all()
    for old, copied in zip(native.parameters(), model.backbone.parameters(), strict=True):
        assert old.data_ptr() != copied.data_ptr() and old.requires_grad and not copied.requires_grad
        exact(copied, old)
    for old, copied in ((A, model.A), (B, model.B)):
        assert old.data_ptr() != copied.data_ptr()
        exact(copied, old)


@pytest.mark.parametrize('site', ['query', 'input', 'first'])
@pytest.mark.parametrize('channels', ['role', 'vector', 'state', 'offset'])
def test_nonzero_correction_placement_and_causal_attention(site, channels):
    native, A, B, x = fixture()
    model = Bridge(native, A, B, 'direct', site, channels)
    with torch.no_grad():
        width = model.adapter.out_features
        model.adapter.bias.copy_(torch.linspace(-.6, .9, width))
        model.adapter.weight[:, 0] = .12
        native_trace = native(x, trace=True)
        h0 = native.tok_emb(qk_rows.pack_rows(x, 'rows')) + native.pos_emb
        z = A[x[:, 42] - 71] * B[x[:, 43] - 83]
        effect = z @ model.adapter.weight.T + model.adapter.bias
        if channels == 'state':
            delta = effect * h0[:, -1]
        elif channels == 'offset':
            delta = effect * qk_rows.EMBED_STD
        else:
            u, v = effect.chunk(2, -1)
            weight = native.tok_emb.weight
            delta = (u * weight[x[:, 40]] + v * weight[x[:, 37]]) / 2

        h = h0
        if site == 'input':
            h = torch.cat((h[:, :4], (h[:, 4] + delta)[:, None]), dim=1)
        projected = []
        for index, layer in enumerate(native.layers):
            q = h
            if site == 'query' or (site == 'first' and index == 0):
                q = torch.cat((h[:, :4], (h[:, 4] + delta)[:, None]), dim=1)
            qkv = [project(layer.norm1(source)).reshape(len(x), 5, native.heads, native.head_dim).transpose(1, 2)
                   for project, source in ((layer.attn.q_proj, q), (layer.attn.k_proj, h), (layer.attn.v_proj, h))]
            projected.append(qkv)
            h = layer(h, 2, None, q_source=q)[0]

        with patch('per_layer.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read:
            actual = model(x, trace=True)
        assert read.call_count == native.depth
        for call, expected in zip(read.call_args_list, projected, strict=True):
            assert call.kwargs == dict(attn_mask=None, is_causal=True)
            for value, compare in zip(call.args, expected, strict=True):
                torch.testing.assert_close(value, compare)
        q, k, _ = read.call_args_list[-1].args
        scores = torch.einsum('bhd,bhtd->bht', q[:, :, -1], k) / math.sqrt(native.head_dim)
        torch.testing.assert_close(actual['attention'], scores.softmax(-1)[..., :4].mean(1))
        assert (actual['attention'].sum(1) < 1).all()
        torch.testing.assert_close(actual['effect'], effect)
        torch.testing.assert_close(actual['logits'], native.lm_head(native.final_norm(h)))
        for key in ('logits', 'fine', 'context', 'scores', 'weights', 'values'):
            exact(actual[key][:, :4], native_trace[key][:, :4])
        assert not torch.allclose(actual['logits'][:, -1], native_trace['logits'][:, -1])
        if site == 'query':
            control = Bridge(native, A, B, 'direct', 'input', channels)
            control.adapter.load_state_dict(model.adapter.state_dict())
            assert not torch.allclose(actual['logits'][:, -1], control(x, last=True)['logits'])


@pytest.mark.parametrize('channels', ['role', 'vector'])
@pytest.mark.parametrize('device', [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')),
])
@torch.no_grad()
def test_role_embedding_delta_matches_reference(channels, device):
    native, A, B, x = fixture()
    model = Bridge(native, A, B, 'direct', channels=channels).to(device)
    x = x.to(device)
    weight = model.backbone.tok_emb.weight
    h0 = model.backbone.tok_emb(qk_rows.pack_rows(x, 'rows')) + model.backbone.pos_emb
    width = model.adapter.out_features
    effect = torch.linspace(-.6, .9, len(x) * width, device=device).reshape(len(x), width)
    delta = model._delta(x, h0, effect)
    if device == 'cuda':
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            delta = model._delta(x, h0, effect)
        x[:, 40] = x[:, 40].roll(1)
        x[:, 37] = x[:, 37].roll(-1)
        graph.replay()
    u, v = effect.chunk(2, dim=-1)
    exact(delta, (u * weight[x[:, 40]] + v * weight[x[:, 37]]) / 2)


@pytest.mark.parametrize(('train_base', 'train_tables'), [(False, False), (False, True), (True, True)])
def test_optimizer_groups_and_budget(train_base, train_tables):
    native, A, B, _ = fixture()
    model = Bridge(native, A, B, 'route', channels='vector', train_base=train_base, train_tables=train_tables)
    groups = model.optimizer_groups()
    names = (['base'] if train_base else []) + (['tables'] if train_tables else []) + ['adapter', 'gate']
    assert list(groups) == names
    grouped = [id(p) for params in groups.values() for p in params]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == {id(p) for p in model.parameters() if p.requires_grad}
    assert groups['adapter'][0] is model.adapter
    assert groups['gate'][0] is model.gate.weight
    count = model.budget()
    total = sum(p.numel() for p in model.parameters())
    assert count['stored_parameters'] == count['effective_parameters'] == total
    assert count['trainable_parameters'] == sum(p.numel() for params in groups.values() for p in params)
    assert count['nominal_active_parameters'] == total - 3 * 2 * 2 * 8 * 12
    assert count['table_lookups_per_example'] == 2 and count['table_parameters'] == 2 * 12 * 32
    assert count['adapter_mac_per_example'] == 4 * 16 and count['gate_mac_per_example'] == 32 * 4
    assert count['forward_mac_per_example'] == standard.budget(native)['forward_mac_per_example'] + 4 * 16 + 32 * 4
    direct = Bridge(native, A, B, 'direct', train_tables=False)
    assert list(direct.optimizer_groups()) == ['adapter']
    assert direct.budget()['adapter_mac_per_example'] == 32 * 2
    assert direct.budget()['gate_mac_per_example'] == 0


def test_routed_gradients_frozen_backbone_and_unused_fields():
    native, A, B, x = fixture()
    model = Bridge(native, A, B, 'route', seed=11)
    same = Bridge(native, A, B, 'route', seed=11)
    exact(model.gate.state_dict(), same.gate.state_dict())
    initial = {name: p.detach().clone() for name, p in native.named_parameters()}
    y = torch.tensor([0, 2, 5])
    optimizer = torch.optim.SGD([p for params in model.optimizer_groups().values() for p in params], lr=.1)
    with patch.object(standard, 'position_attention', side_effect=AssertionError('trace-only diagnostic')):
        standard.objective(model, x, y, False)[2].backward()
    assert model.adapter.grad.abs().sum() > 0
    for p in (model.A, model.B, *model.gate.parameters()):
        assert not p.grad.count_nonzero()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    standard.objective(model, x, y, True)[2].backward()
    for p in (model.A, model.B, *model.gate.parameters()):
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0
    optimizer.step()
    for name, p in model.backbone.named_parameters():
        assert p.grad is None
        exact(p, initial[name])
        exact(dict(native.named_parameters())[name], initial[name])
    changed = x.clone()
    changed[:, sorted(set(range(45)) - VISIBLE)] = 999
    exact(model(changed, trace=True), model(x, trace=True))


ANONYMOUS = ('scalar', 'bilinear', 'groups2', 'groups4', 'random2', 'random4')


@pytest.mark.parametrize('mode', ANONYMOUS)
@pytest.mark.parametrize('site', ['query', 'input', 'first'])
@torch.no_grad()
def test_anonymous_replays_native_at_zero(mode, site):
    native, A, B, x = fixture()
    rng = torch.random.get_rng_state().clone()
    model = Bridge(native, A, B, mode, site=site, channels='anonymous', seed=9)
    exact(torch.random.get_rng_state(), rng)
    want = native(x, trace=True)
    got = model(x, trace=True)
    for key in want:
        exact(got[key], want[key])
    exact(got['attention'], standard.position_attention(native, want))
    coefficients = got['component_coefficients']
    assert coefficients.shape == (len(x), 4) and coefficients.device == x.device
    assert not coefficients.count_nonzero()
    assert set(model(x)) == {'logits', 'aux', 'loads'}
    if mode in ('scalar', 'bilinear'):
        assert got['route_probs'] is None
    else:
        probs = got['route_probs']
        assert probs.shape == (len(x), 4, int(mode[-1]) + 1) and probs.device == x.device
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(coefficients))


@pytest.mark.parametrize('mode', ANONYMOUS)
@torch.no_grad()
def test_anonymous_signed_rules_are_permutation_invariant(mode):
    native, A, B, _ = fixture()
    model = Bridge(native, A, B, mode, channels='anonymous')
    embeddings = torch.zeros(1, 4, native.dim)
    embeddings[0, :, 0] = torch.tensor([1., -1., 2., -2.]) * qk_rows.EMBED_STD
    effect = torch.zeros(1, model.adapter.out_features)
    effect[0, 0] = 1.
    if mode == 'scalar':
        expected = torch.ones(1, 4)
        _, negative, _ = model._anonymous_components(embeddings, -effect)
        exact(negative, -expected)
    elif mode == 'bilinear':
        expected = embeddings[..., 0] / (qk_rows.EMBED_STD * math.sqrt(native.dim))
    else:
        effect[0, 1] = -1.
        model.gate.weight.zero_()
        model.gate.weight[0, 0] = 1.
        model.gate.weight[1, 0] = -1.
        z = embeddings[..., 0] / qk_rows.EMBED_STD
        expected = (z.exp() - (-z).exp()) / (z.exp() + (-z).exp() + model.gate.out_features - 2)
    delta, coefficients, probabilities = model._anonymous_components(embeddings, effect)
    torch.testing.assert_close(coefficients, expected)
    if mode != 'scalar':
        assert (coefficients > 0).any() and (coefficients < 0).any()
    torch.testing.assert_close(delta, (expected[..., None] * embeddings).sum(1) / 2)
    order = [2, 0, 3, 1]
    shifted, permuted, permuted_probs = model._anonymous_components(embeddings[:, order], effect)
    torch.testing.assert_close(shifted, delta)
    torch.testing.assert_close(permuted, coefficients[:, order])
    if probabilities is not None:
        torch.testing.assert_close(permuted_probs, probabilities[:, order])


@pytest.mark.parametrize('routes', [2, 4])
def test_anonymous_group_gate_gradient_and_frozen_control_budget(routes):
    native, A, B, x = fixture()
    learned = Bridge(native, A, B, f'groups{routes}', channels='anonymous', seed=9)
    control = Bridge(native, A, B, f'random{routes}', channels='anonymous', seed=9)
    exact(learned.gate.state_dict(), control.gate.state_dict())
    assert list(learned.optimizer_groups()) == ['tables', 'adapter', 'gate']
    assert list(control.optimizer_groups()) == ['tables', 'adapter']
    ids = x[:, [40, 37, 42, 43]]
    for model in (learned, control):
        with torch.no_grad():
            model.adapter.weight[:, 0] = torch.linspace(.2, 1., routes)
            model.adapter.bias.copy_(torch.linspace(-1., 1., routes))
        embeddings = model.backbone.tok_emb.weight[ids]
        effect = model.adapter(model._condition(x))
        delta, _, _ = model._anonymous_components(embeddings, effect)
        delta.square().sum().backward()
        assert model.adapter.weight.grad.norm() > 0 and model.adapter.bias.grad.norm() > 0
        assert model.A.grad.norm() > 0 and model.B.grad.norm() > 0
    assert all(p.grad.norm() > 0 for p in learned.gate.parameters())
    assert all(not p.requires_grad and p.grad is None for p in control.gate.parameters())
    a, b = learned.budget(), control.budget()
    gate_params = (native.dim + 1) * (routes + 1)
    assert a['trainable_parameters'] - b['trainable_parameters'] == gate_params
    for key in ('stored_parameters', 'effective_parameters', 'nominal_active_parameters', 'forward_mac_per_example'):
        assert a[key] == b[key]
    assert a['adapter_mac_per_example'] == 32 * routes + 4 * (routes + native.dim)
    assert a['gate_mac_per_example'] == 4 * native.dim * (routes + 1)
    assert a['forward_mac_per_example'] == standard.budget(native)['forward_mac_per_example'] + (
        a['adapter_mac_per_example'] + a['gate_mac_per_example'])


@torch.no_grad()
def test_anonymous_query_changes_only_the_last_query_at_layer_zero():
    native, A, B, x = fixture()
    model = Bridge(native, A, B, 'bilinear', channels='anonymous')
    model.adapter.bias.copy_(torch.linspace(-1., 1., native.dim))
    with patch('per_layer.F.scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as read:
        native(x)
        model(x)
    q, k, v = read.call_args_list[0].args
    corrected_q, corrected_k, corrected_v = read.call_args_list[native.depth].args
    exact(corrected_q[:, :, :-1], q[:, :, :-1])
    exact(corrected_k, k)
    exact(corrected_v, v)
    assert not torch.equal(corrected_q[:, :, -1], q[:, :, -1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('mode', ['groups2', 'proof_sal_echo', 'gate_sal_echo'])
@torch.no_grad()
def test_anonymous_cuda_graph_replay_uses_current_visible_fields(mode):
    if not torch.cuda.is_bf16_supported():
        pytest.skip('CUDA BF16 unavailable')
    native, A, B, x = fixture()
    model = Bridge(native, A, B, mode, channels='anonymous')
    if mode == 'groups2':
        model.adapter.bias.copy_(model.adapter.bias.new_tensor([-1., 1.]))
    else:
        features = torch.stack((torch.ones(native.vocab), torch.linspace(-1., 1., native.vocab),
                                torch.arange(native.vocab).remainder(2).float()), dim=-1)
        model.role_features.copy_(features)
        model.adapter.bias.copy_(model.adapter.bias.new_tensor([-1., .25, 1.]))
    model = model.cuda()
    x = x.cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        model(x, last=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.autocast('cuda', dtype=torch.bfloat16):
        captured = model(x, last=True)
    x[:, 40] = x[:, 40].roll(1)
    x[:, 43] = x[:, 43].roll(-1)
    graph.replay()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        exact(captured, model(x, last=True))


@pytest.mark.parametrize('mode', ['proof_sal_echo', 'gate_sal_echo'])
def test_evidence_coefficients_and_frozen_buffer(mode):
    native, A, B, x = fixture()
    model = Bridge(native, A, B, mode, channels='anonymous', seed=19)
    restored = Bridge(native, A, B, mode, channels='anonymous', seed=19)
    ids = x[:, [40, 37, 42, 43]]
    features = torch.stack((torch.ones(native.vocab), torch.linspace(-1, 1, native.vocab),
                            torch.arange(native.vocab).remainder(2).float()), dim=-1)
    model.role_features.copy_(features)
    trace = model(x, last=True, trace=True)
    exact(trace['logits'], native(x, last=True)['logits'])
    assert not trace['component_coefficients'].count_nonzero()
    assert not model.role_features.requires_grad and 'role_features' not in dict(model.named_parameters())
    with torch.no_grad():
        model.adapter.bias.copy_(torch.tensor([-.4, .2, .9]))
    embeddings = model.backbone.tok_emb.weight[ids]
    effect = model.adapter(model._condition(x))
    delta, coefficients, probs = model._evidence_components(ids, embeddings, effect)
    weights = features[ids] if probs is None else probs
    torch.testing.assert_close(coefficients, torch.einsum('bic,bc->bi', weights, effect))
    order = [2, 0, 3, 1]
    shifted, shuffled, shuffled_probs = model._evidence_components(ids[:, order], embeddings[:, order], effect)
    torch.testing.assert_close(shifted, delta)
    torch.testing.assert_close(shuffled, coefficients[:, order])
    delta.square().sum().backward()
    count = model.budget()
    assert count['role_feature_buffer_elements'] == native.vocab * 3
    assert count['stored_parameters'] == count['effective_parameters'] + native.vocab * 3
    assert count['adapter_mac_per_example'] == 32 * 3 + 4 * (native.dim + 3)
    if probs is not None:
        assert probs.shape == (len(x), 4, 3) and model.gate.bias is None
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(coefficients))
        torch.testing.assert_close(shuffled_probs, probs[:, order])
        assert model.gate.weight.grad.norm() > 0
        assert count['gate_mac_per_example'] == 4 * 3 * 3
    else:
        assert count['gate_mac_per_example'] == 0
    assert count['trainable_parameters'] == sum(p.numel() for p in model.parameters() if p.requires_grad)
    restored.load_state_dict(model.state_dict(), strict=True)
    exact(restored.role_features, features)
    exact(restored(x, last=True, trace=True), model(x, last=True, trace=True))
