import math

import pytest
import torch

import qk_match_probe as m


def test_centering_and_cyclic_response():
    q = torch.tensor([1., 2., -1.], dtype=torch.float64).reshape(3, 1, 1, 1)
    k = torch.tensor([[0., 1., 2., 3.], [4., 0., 1., 2.], [-1., 1., 3., 5.]],
                     dtype=torch.float64).reshape(3, 4, 1, 1, 1)
    offset = torch.tensor([5., -3., 8.], dtype=q.dtype).reshape(3, 1, 1, 1, 1)
    torch.testing.assert_close(m.center_keys(k), m.center_keys(k + offset))
    p = (q.flatten()[:, None] * k.reshape(3, 4)).softmax(dim=1)
    response = (p * m.center_keys(k).reshape(3, 4)).sum(1)
    for roll in (0, 1):
        expected = (q.flatten() * response.roll(roll)).mean()
        torch.testing.assert_close(m.response_matrix(q, k, roll=roll).squeeze(), expected)
        torch.testing.assert_close(m.response_matrix(q, k + offset, roll=roll), m.response_matrix(q, k, roll=roll))
    assert not torch.allclose(m.response_matrix(q, k), m.response_matrix(q, k, roll=1))


def test_weight_basis_preserves_native_dot_and_reconstructs_matcher():
    rng = torch.Generator().manual_seed(12)
    wq, wk = torch.randn((2, 1, 2, 3, 7), generator=rng, dtype=torch.float64)
    u, v, s = m.weight_basis(wq, wk)
    torch.testing.assert_close(u @ v.transpose(-1, -2), torch.eye(3, dtype=u.dtype).expand_as(u))
    torch.testing.assert_close((wq.transpose(-1, -2) @ u) @ (wk.transpose(-1, -2) @ v).transpose(-1, -2),
                               wq.transpose(-1, -2) @ wk)
    assert (s[..., :-1] >= s[..., 1:]).all()
    q = torch.randn((5, 1, 2, 3), generator=rng, dtype=torch.float64)
    k = m.center_keys(torch.randn((5, 4, 1, 2, 3), generator=rng, dtype=torch.float64))
    torch.testing.assert_close(m.components(q, k, (u, v)).sum(-1), m.head_scores(q, k))


def test_noisy_targets_and_stage_boundaries():
    step = torch.arange(m.data.STEPS)
    x = step[:, None, None].expand(-1, m.data.BATCH, m.standard.SPAN)
    y = step[:, None].expand(-1, m.data.BATCH)
    calibration, (mixed, observed, group) = m.stream_slices((x, y, y, y))
    assert calibration.shape == (1024, 45) and calibration[-1, 0] == 15
    assert mixed[0, 0, 0] == observed[0, 0] == group[0, 0] == m.data.WARM
    assert mixed[-1, 0, 0] == m.qr.JOINT - 1 and len(mixed) == m.data.MIX
    words = torch.zeros(2, 45, dtype=torch.long)
    words[:, 7:32:8] = torch.tensor([55, 58, 62, 63])
    target, matched = m.observed_targets(words, torch.tensor([7, 15]))
    torch.testing.assert_close(target, torch.tensor([[-.25, -.25, .75, -.25], [0., 0., 0., 0.]], dtype=torch.float64))
    assert matched.tolist() == [True, False]


def test_prefix_fit_keeps_zero_targets_and_zero_feature_groups():
    x = torch.arange(1, 33, dtype=torch.float64).reshape(8, 4, 1)
    x[3] = 0.
    group = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    matched = torch.tensor([True, True, True, True, False, True, True, True])
    y = torch.tensor([.75, -.25, -.25, -.25], dtype=torch.float64).expand(8, -1).clone()
    y[~matched] = 0.
    fits = list(m.fit_prefixes(lambda part: x[part], y, group, matched, prefixes=(1, 2), batch_size=4))
    assert fits[0][1][3, 0] == fits[0][2][3] == 0.
    assert fits[-1][3].tolist() == [2, 2, 2, 2]
    assert fits[-1][4].tolist() == [1, 2, 2, 2]
    gram = x[group == 0].square().sum()
    rhs = (x[group == 0, :, 0] * y[group == 0]).sum()
    torch.testing.assert_close(fits[-1][1][0, 0], rhs / (gram * (1 + m.RIDGE)))


def test_hook_capture_matches_native_and_removes_hooks():
    arm = dict(layout='rows', d=64, h=4, depth=3, experts=4, hidden=16, balance='aux')
    model = m.standard.make_model(arm, 12, torch.device('cpu')).eval()
    words = torch.randint(m.data.VOCAB, (2, m.standard.SPAN))
    q, k, role = m.capture(model, words, verify=True, role_control=True)
    assert q.shape == (2, 3, 4, 16) and k.shape == (2, 4, 3, 4, 16)
    assert role.shape == (2, 4, 8)
    trace = model(words, last=True, trace=True)
    layer = model.layers[-1]
    expected_q = layer.attn.q_proj(layer.norm1(trace['q_input']))[:, -1].reshape(2, 4, 16)
    expected_k = layer.attn.k_proj(layer.norm1(trace['k_input']))[:, :4].reshape(2, 4, 4, 16)
    torch.testing.assert_close(q[:, -1], expected_q, atol=0., rtol=0.)
    torch.testing.assert_close(k[:, :, -1], expected_k, atol=0., rtol=0.)
    for native in model.layers:
        assert not native.attn.q_proj._forward_hooks and not native.attn.k_proj._forward_hooks
    with torch.no_grad():
        layer.attn.k_proj.weight.fill_(math.nan)
    with pytest.raises(AssertionError):
        m.capture(model, words)
    assert not layer.attn.k_proj._forward_hooks


def test_dispatch_reuses_the_four_fits_on_unchanged_evaluation_rows():
    features = torch.eye(4, dtype=torch.float64)[None, None].expand(4, 2, 4, 4)
    positions = torch.arange(4)[:, None].expand(4, 2)
    rows = list(m.evaluate_features(1, 'toy', [(12, torch.eye(4, dtype=torch.float64))],
                                    {'old_seen': features}, {'old_seen': positions}))
    rare = {row['test']: row['accuracy'] for row in rows if row['e'] == 'rare_macro'}
    assert rare == dict(true=1., private_cycle=0., private_reverse_cycle=0., public_only=0.)
    assert all(row['n'] == 2 for row in rows if isinstance(row['e'], int))
