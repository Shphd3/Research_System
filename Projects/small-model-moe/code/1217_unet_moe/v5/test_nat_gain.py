from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from nat_gain import MODES, NaturalGain, PREFIX_NAMES, views
from per_layer import PerLayer


BACKBONES = [('gg', None, None), ('fg', None, None), ('fg', 'stack', 'g')]


def backbone(match, coupling=None, condition=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        return PerLayer(vocab=23, dim=8, heads=2, span=32, experts=4, hidden=12, depth=3,
                        balance='aux', topk=2, lexical=True, first_window=16, match=match,
                        coupling=coupling, condition=condition,
                        rotary=True, rotary_layers='rrr', last_phase='heads').eval()


def tokens():
    return torch.randint(23, (2, 20), generator=torch.Generator().manual_seed(4))


@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
@pytest.mark.parametrize('mode', MODES)
def test_native_identity_cached_direct_and_optimizer_isolation(match, coupling, condition, mode):
    base, x = backbone(match, coupling, condition), tokens()
    expected = base(x, trace=True)
    conditioned = mode in ('linear', 'route', 'shared_route')
    before = torch.random.get_rng_state().clone()
    arm = NaturalGain(base, mode, feature_dim=base.dim if conditioned else 0, seed=7).train()
    assert torch.equal(before, torch.random.get_rng_state())
    assert arm.training and all(not module.training for module in arm.model.modules())
    assert arm.model is not base and all(p.requires_grad for p in base.parameters())
    for original, copied in zip(base.parameters(), arm.model.parameters(), strict=True):
        assert original is not copied and torch.equal(original, copied)
    context = arm.encode(x)
    torch.testing.assert_close(context.scores, expected['scores'][:, :, 1], atol=0, rtol=0)
    torch.testing.assert_close(context.F, base.layers[-1].norm1(expected['fine']), atol=0, rtol=0)
    torch.testing.assert_close(context.G, base.layers[-1].norm1(expected['context']), atol=0, rtol=0)
    assert all(not value.requires_grad for value in vars(context).values())
    features = views(context, 'hidden')[0] if conditioned else None
    out = arm.decode(context, features)
    torch.testing.assert_close(out['logits'], expected['logits'], atol=0, rtol=0)
    torch.testing.assert_close(out['logits'], arm(x, features)['logits'], atol=0, rtol=0)
    torch.testing.assert_close(out['scores'], expected['scores'][:, :, 2], atol=0, rtol=0)
    if mode in ('route', 'shared_route'):
        assert out['gate'].shape == (*x.shape, 2)
        torch.testing.assert_close(out['gate'].sum(-1), torch.ones_like(x, dtype=torch.float32))
    else:
        assert out['gate'] is None
    expected_groups = {'frozen': [], 'shared': ['shared'], 'static': ['gain'], 'linear': ['gain'],
                       'route': ['gain', 'gate'], 'shared_route': ['shared', 'gain', 'gate']}
    groups = arm.optimizer_groups()
    assert [g['name'] for g in groups] == expected_groups[mode]
    params = [p for g in groups for p in g['params']]
    assert len(params) == len({id(p) for p in params})
    assert {id(p) for p in params} == {id(p) for p in arm.parameters() if p.requires_grad}
    assert all(p.dtype == torch.float32 for p in params)


@pytest.mark.parametrize('match,coupling,condition', BACKBONES)
@pytest.mark.parametrize('mode', ['shared', 'shared_route'])
def test_shared_qk_gradient_matches_native_eval(match, coupling, condition, mode):
    base, x = backbone(match, coupling, condition), tokens()
    routed = mode == 'shared_route'
    arm = NaturalGain(base, mode, feature_dim=base.dim if routed else 0)
    context = arm.encode(x)
    features = views(context, 'hidden')[0] if routed else None
    labels = x.roll(-1, dims=1)
    F.cross_entropy(base(x)['logits'].flatten(0, 1), labels.flatten()).backward()
    F.cross_entropy(arm.decode(context, features)['logits'].flatten(0, 1), labels.flatten()).backward()
    native = dict(base.layers[-1].attn.named_parameters())
    adapted = dict(arm.model.layers[-1].attn.named_parameters())
    q_names = ('q_proj.fine', 'q_proj.context') if coupling == 'stack' else ('q_proj.weight',)
    names = (*q_names, 'k_proj.weight')
    shared, = [group['params'] for group in arm.optimizer_groups() if group['name'] == 'shared']
    assert [id(p) for p in shared] == [id(adapted[name]) for name in names]
    for name in names:
        assert native[name].grad.abs().sum() > 0
        torch.testing.assert_close(adapted[name].grad, native[name].grad, atol=1e-7, rtol=1e-6, msg=name)
    assert all(p.grad is None for p in arm.parameters() if not p.requires_grad)


def test_routed_gains_use_one_read_and_unlock_gate_gradients():
    x = tokens()
    arm = NaturalGain(backbone('fg'), 'route', feature_dim=8, routes=3, seed=8)
    context = arm.encode(x)
    features, _ = views(context, 'hidden')
    criterion = lambda logits: F.cross_entropy(logits.flatten(0, 1), x.roll(-1, 1).flatten())
    attention = F.scaled_dot_product_attention
    with patch('nat_gain.F.scaled_dot_product_attention', wraps=attention) as read:
        criterion(arm.decode(context, features)['logits']).backward()
    assert read.call_count == 1 and read.call_args.kwargs['is_causal']
    assert arm.delta.grad.abs().sum() > 0
    assert torch.count_nonzero(arm.gate.weight.grad) == 0
    arm.zero_grad(set_to_none=True)
    with torch.no_grad():
        arm.delta[1, :8].fill_(.25)
        arm.delta[2, 8:].fill_(-.2)
    probabilities, gains = arm.route(features)
    assert probabilities.shape == (*x.shape, 3) and gains.shape == (*x.shape, 16)
    torch.testing.assert_close(gains, 1 + probabilities @ arm.delta, atol=0, rtol=0)
    criterion(arm.decode(context, features)['logits']).backward()
    assert arm.gate.weight.grad.abs().sum() > 0 and arm.gate.bias.grad.abs().sum() > 0
    assert all(p.grad is None for p in arm.model.parameters())


def test_prefix_recurrence_and_adjacent_pair_boundaries():
    x = torch.tensor([[4, 7, 4, 7, 4, 9, 4, 7]])
    features, names = views(NaturalGain(backbone('gg'), 'frozen').encode(x), 'prefix')
    assert names == PREFIX_NAMES
    seen, count, age, adjacent, position, agree = features[0].unbind(-1)
    torch.testing.assert_close(seen, torch.tensor([0., 0., 1., 1., 1., 0., 1., 1.]))
    torch.testing.assert_close(count, torch.tensor([0., 0., 1., 1., 2., 0., 3., 2.]).log1p())
    torch.testing.assert_close(age, torch.tensor([0., 0., .5, .5, .5, 0., .5, .25]))
    torch.testing.assert_close(adjacent, torch.tensor([0., 0., 0., 1., 1., 0., 0., 2.]))
    torch.testing.assert_close(position, torch.arange(8).float().log1p())
    torch.testing.assert_close(agree, torch.tensor([0., 0., 0., 0., 1., 0., 0., 1.]))
    single, _ = views(NaturalGain(backbone('gg'), 'frozen').encode(x[:, :1]), 'prefix')
    assert single.shape == (1, 1, 6) and not single.any()


def test_suffix_cannot_change_prefix_views_or_adapted_logits():
    arm = NaturalGain(backbone('fg'), 'route', feature_dim=len(PREFIX_NAMES), seed=3)
    with torch.no_grad():
        arm.delta[1, :8].fill_(.4)
    x = tokens()
    changed = x.clone()
    changed[:, 11:] = (changed[:, 11:] + 1) % arm.model.vocab
    left, right = arm.encode(x), arm.encode(changed)
    short = arm.encode(x[:, :11])
    indices = torch.arange(16)
    encoder = SimpleNamespace(k=16, b_dec=torch.zeros(8), decoder=torch.zeros(21, 8),
                              encode=lambda g: (indices.expand(*g.shape[:-1], 16), g.repeat(1, 1, 2).relu()))
    spec = (('prefix', {}), ('hidden', {}), ('scores', {}),
            ('pca', dict(basis=(torch.zeros(8), torch.eye(8)[:, :3]))),
            ('sae', dict(encoder=encoder)), ('random', dict(encoder=encoder)))
    for kind, kwargs in spec:
        a, names = views(left, kind, **kwargs)
        b, _ = views(right, kind, **kwargs)
        c, _ = views(short, kind, **kwargs)
        width = dict(prefix=6, hidden=8, scores=4, pca=3, sae=21, random=21)[kind]
        assert a.shape == (*x.shape, width) and len(names) == width and not a.requires_grad
        torch.testing.assert_close(a[:, :11], b[:, :11], atol=0, rtol=0)
        torch.testing.assert_close(a[:, :11], c, atol=1e-6, rtol=1e-5)
        if kind in ('sae', 'random'):
            torch.testing.assert_close(a[..., :16], encoder.encode(left.G)[1], atol=0, rtol=0)
            assert not a[..., 16:].any()
    out = arm.decode(left, views(left, 'prefix')[0])
    changed_out = arm.decode(right, views(right, 'prefix')[0])
    for key in ('logits', 'gate', 'scores'):
        torch.testing.assert_close(out[key][:, :11], changed_out[key][:, :11], atol=0, rtol=0)


@pytest.mark.parametrize('match,coupling,condition', [('gg', 'stack', 'g'), ('fg', 'stack', 'f'), ('fg', 'bind', 'g')])
def test_other_coupled_queries_are_rejected(match, coupling, condition):
    with pytest.raises(AssertionError, match='fg stack with condition g'):
        NaturalGain(backbone(match, coupling, condition), 'frozen')


def test_unsupported_backbone_and_wrong_feature_shape_are_rejected():
    with pytest.raises(AssertionError, match='gg and fg'):
        NaturalGain(backbone('gf'), 'frozen')
    arm = NaturalGain(backbone('gg'), 'linear', feature_dim=8)
    with pytest.raises(AssertionError):
        arm(tokens(), torch.zeros(2, 20, 7))
