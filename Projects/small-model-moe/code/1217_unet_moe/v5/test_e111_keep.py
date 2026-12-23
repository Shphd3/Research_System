import pytest
import torch

import e111_keep as keep
from e106_swap import same_bits


class WorkModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Parameter(torch.zeros(2, 8))
        self.norm = torch.nn.Parameter(torch.zeros(8))
        self.register_buffer('fixed', torch.ones(1))
        self.register_buffer('cache', torch.ones(2), persistent=False)


def fixture():
    model = WorkModel()
    ds = torch.arange(1., 17.).reshape(2, 8)
    rt = torch.full_like(ds, 32.)
    tt = rt + ds / 2
    states = [dict(q=value, norm=torch.arange(8.) + n, fixed=torch.ones(1))
              for n, value in enumerate((ds, torch.zeros_like(ds), tt, rt))]
    groups = dict(Q=('q',), norm=('norm',), all=('q', 'norm'), empty=())
    return model, states, groups


@pytest.mark.parametrize('mode', ('native', 'remove', 'sham', 'protect'))
def test_single_arm_uses_reference_background_and_preserves_group_boundary(mode):
    model, states, groups = fixture()
    learned_s, ref_s, learned_t, ref_t = states
    expected = {'native': learned_t['q'], 'sham': learned_t['q'], 'remove': ref_t['q'],
                'protect': ref_t['q'] + learned_s['q'] - ref_s['q']}[mode].clone()
    pair = keep.SingleKeep(model, *states, groups)
    for state in states:
        state['q'].zero_()
    with pair.intervene(group='Q', mode=mode) as work:
        assert work is model and same_bits(model.q, expected)
        assert same_bits(model.norm, learned_t['norm']) and same_bits(model.fixed, torch.ones(1))
        audit = pair.audit(group='Q', mode=mode)
        assert audit['exact'] and audit['rounding_squared_norm'] == 0.
    pair.verify_restored()


def test_random_signs_are_shared_by_column_and_move_by_the_protect_norm():
    model, states, groups = fixture()
    states[0]['norm'].sub_(2.)
    pair = keep.SingleKeep(model, *states, groups)
    before = torch.get_rng_state().clone()
    with pair.intervene(group='all', mode='protect'):
        protect = model.q.detach().clone() - states[2]['q']
        audit = pair.audit(group='all', mode='protect')
    with pair.intervene(group='all', mode='random', seed=111):
        signs = (model.q.detach() - states[2]['q']) / protect
        assert torch.equal(signs[0], signs[1]) and set(signs[0].tolist()) == {-1., 1.}
        norm_signs = (model.norm.detach() - states[2]['norm']) / -2.
        assert set(norm_signs.tolist()) == {-1., 1.}
        result = pair.audit(group='all', mode='random', seed=111)
        assert result['ideal_squared_norm'] == result['actual_squared_norm'] == audit['actual_squared_norm']
    with pair.intervene(group='all', mode='random', seed=111):
        assert torch.equal(model.q.detach() - states[2]['q'], protect * signs)
    assert torch.equal(before, torch.get_rng_state())
    pair.verify_restored()


def test_metrics_zero_negative_and_exception_restoration():
    model, states, groups = fixture()
    states[2]['q'] = states[3]['q'] - states[0]['q'] / 2
    pair = keep.SingleKeep(model, *states, groups)
    stats = pair.metrics()
    assert stats['Q']['parameters'] == 16 and stats['Q']['retention'] == -.5 and stats['Q']['cosine'] == -1.
    assert stats['Q']['ds_squared_norm'] == 1496.
    assert stats['Q']['dt_squared_norm'] == 374. and stats['Q']['displacement_squared_norm'] == 3366.
    assert stats['empty']['cosine'] is None and stats['empty']['retention'] is None
    with pair.intervene(group='empty', mode='protect'):
        pair.verify_restored()
    with pytest.raises(RuntimeError, match='probe failed'):
        with pair.intervene(group='Q', mode='protect'), torch.no_grad():
            model.norm.zero_()
            model.cache.zero_()
            raise RuntimeError('probe failed')
    pair.verify_restored()
    with pytest.raises(AssertionError):
        keep.SingleKeep(model, *states, dict(bad=('fixed',)))
    states[0]['fixed'].zero_()
    with pytest.raises(AssertionError, match='unequal fixed state'):
        keep.SingleKeep(model, *states, groups)


@pytest.mark.parametrize('k', (0, 1, 8, 32, 1024, 2048))
def test_load_weights_uses_exact_source_clock_and_rejects_digest_damage(tmp_path, k):
    at, arm, cfg = 2048, 'X', {'bf16': True}
    full = k in (0, 8, 2048)
    model = {'q': torch.tensor([1.])}
    path = tmp_path / ('final.pt' if full else f'weights_{k}.pt')
    if full:
        clock = keep.start.checkpoint_clock(origin_step=at, arm=arm, review_steps=k, active_count=256)
        torch.save(dict(clock, model=model, config=cfg), path)
    else:
        step, tokens = keep.start.coordinate(at, k)
        clock = dict(local=k, step=step, tokens=tokens)
        torch.save(model, path)
    receipt = dict(clock, sha256=keep.u.sha(path), path=str(path))
    context = dict(cfg=cfg, at=at, points={arm: {k: receipt}})
    saved, read = keep.load_weights(context, arm, k)
    assert read == receipt and same_bits(saved['q'], model['q']) and saved['q'].device.type == 'cpu'
    with pytest.raises(KeyError):
        keep.load_weights(context, arm, 256)
    if full:
        torch.save(dict(clock, model=model, config=cfg, tokens=clock['tokens'] + 1), path)
        receipt['sha256'] = keep.u.sha(path)
        with pytest.raises(AssertionError, match='clock mismatch'):
            keep.load_weights(context, arm, k)
    path.write_bytes(b'damaged')
    with pytest.raises(AssertionError):
        keep.load_weights(context, arm, k)
