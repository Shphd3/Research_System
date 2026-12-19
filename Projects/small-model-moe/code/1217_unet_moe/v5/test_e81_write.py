from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

import e1_report as report
import e1_train as train
import e81_write as writer
from test_e76_focus import one_thread, pair
from test_e77_query import query_config


X = torch.tensor([[1, 2, 1, 2, 1, 3], [4, 5, 6, 7, 8, 9],
                  [4, 1, 4, 1, 4, 2], [9, 3, 6, 2, 5, 8]])
Y = X.roll(-1, 1)
KEEP = torch.ones_like(X, dtype=torch.bool)


def config(method):
    cfg = query_config()
    cfg['focus']['writer'] = method
    return cfg


def test_config_and_audit_scope():
    for method in writer.METHODS:
        cfg = config(method)
        train.validate_config(cfg)
        settings = train.focus_settings(cfg, dim=8, heads=4)
        assert settings['writer'] == method and settings['writer_steps'] == 1
        assert settings['writer_matrix_products'] == 3 and settings['auxiliary_coefficient'] == 0.
        assert settings['trainable_parameters'] == 74
        assert 'two batched matrix products' in train.selected_ffn_budget(cfg)
        zero = dict.fromkeys(writer.FIELDS, 0)
        assert report.audit_focus_writer(zero, cfg, 'review') == zero
    for batch in (True, 2, 4, 5, 6, 4., 18):
        with pytest.raises(AssertionError):
            train.validate_config(dict(config('align'), batch=batch))
    for patch_spec in (dict(teacher='echo'), dict(gate='fixed'), dict(part='q'), dict(writer='other')):
        cfg = config('align')
        cfg['focus'].update(patch_spec)
        with pytest.raises(AssertionError):
            train.validate_config(cfg)
    old = query_config()
    train.validate_config(old)
    assert report.audit_focus_writer({}, old, 'mix') == {}
    row = dict(zip(writer.FIELDS, (1, .2, 0., .1, .3), strict=True))
    assert report.audit_focus_writer(row, config('align'), 'mix') == row
    for method, field, bad in (('anti', 'ew_score_inner', .1), ('align', 'ew_score_inner', -.1),
                               ('align', 'ew_load_error', .01), ('align', 'ew_residual_norm', -1.),
                               ('same', 'ew_mean_abs_delta', .2)):
        with pytest.raises(AssertionError):
            report.audit_focus_writer(dict(row, **{field: bad}), config(method), 'mix')


def test_cross_half_scores_against_token_outer_products():
    rng = torch.Generator().manual_seed(81)
    z = torch.randn(2, 3, 4, 5, generator=rng)
    error = torch.randn(2, 3, 4, 2, generator=rng)
    g = torch.rand(2, 3, 4, generator=rng)
    expected = torch.empty_like(g)
    for h in range(2):
        other = 1 - h
        direction = torch.zeros(2, 5)
        for t in range(4):
            mean = g[other, :, t].mean()
            for i in range(3):
                direction += (g[other, i, t] - mean) * torch.outer(error[other, i, t], z[other, i, t])
        for i in range(3):
            for t in range(4):
                expected[h, i, t] = error[h, i, t] @ direction @ z[h, i, t]
    scores = writer.cross_scores(z, error, g)
    torch.testing.assert_close(scores, expected, atol=2e-6, rtol=2e-6)
    changed = g.clone()
    changed[0] = .5
    modified = writer.cross_scores(z, error, changed)
    train.verify_tree(modified[0], scores[0])
    assert not modified[1].count_nonzero() and scores[1].count_nonzero()


def test_rank_ties_and_same_position_multisets():
    g = torch.tensor([[[.8, .1], [.2, .9], [.5, .4]], [[.3, .6], [.7, .5], [.1, .4]]])
    s = torch.tensor([[[1., 0.], [1., 0.], [3., 0.]], [[3., 0.], [1., 0.], [2., 0.]]])
    align, anti, shift, same = (writer.assign(g, s, method) for method in writer.METHODS)
    torch.testing.assert_close(align[0, :, 0], torch.tensor([.5, .2, .8]))
    torch.testing.assert_close(anti[0, :, 0], torch.tensor([.8, .5, .2]))
    assert ((align - g) * s).sum() > 0 and ((anti - g) * s).sum() < 0
    train.verify_tree((align[..., 1], anti[..., 1], shift, same), (g[..., 1], g[..., 1], g.roll(1, 1), g))
    for result in (align, anti, shift, same):
        train.verify_tree(result.sort(dim=1).values, g.sort(dim=1).values)


def test_one_factual_backward_changes_only_raw_q_blocks():
    cfg = config('shift')
    _, model = pair(cfg)
    focus = model.adapters[4].focus
    weight = focus.projection.weight
    with torch.no_grad():
        focus.w.fill_(.1)
        weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .01)
        expected = model(X)
    with focus.capture_writer() as captured:
        out = model(X)
        sample = captured.pop()
    assert focus._writer_capture is None and not captured
    train.verify_tree(out, expected)
    (train.masked_ce(out['logits'], Y, KEEP) + train.BALANCE * out['aux']).backward()
    original = {name: p.grad.clone() for name, p in model.named_parameters()}
    native = weight.grad.clone()
    z, g, projection = sample
    dq0, _, dq1, _ = projection.grad.chunk(4, dim=-1)
    error = dq0 + dq1
    delta = g.unflatten(0, (2, -1)).roll(1, 1).flatten(0, 1) - g
    expected_residual = sum(delta[b, t] * torch.outer(error[b, t], z[b, t])
                            for b in range(len(X)) for t in range(X.shape[1]))
    assert expected_residual.count_nonzero()
    writer.apply(weight, sample, 'same')
    train.verify_tree(weight.grad, native)
    writer.apply(weight, sample, 'shift')
    q0, k0, q1, k1 = native.chunk(4)
    a, b, c, d = weight.grad.chunk(4)
    train.verify_tree((b, d), (k0, k1))
    torch.testing.assert_close(a, q0 - expected_residual, atol=1e-8, rtol=1e-5)
    torch.testing.assert_close(c, q1 + expected_residual, atol=1e-8, rtol=1e-5)
    torch.testing.assert_close(a + c, q0 + q1, atol=1e-8, rtol=1e-5)
    for name, param in model.named_parameters():
        if param is not weight:
            train.verify_tree(param.grad, original[name])
    with pytest.raises(RuntimeError), focus.capture_writer() as failed:
        model(X)
        raise RuntimeError('fixture')
    assert focus._writer_capture is None and not failed


def test_mix_update_and_review_clock():
    cfg = config('shift')
    _, model = pair(cfg)
    focus = model.adapters[4].focus
    weight = focus.projection.weight
    initial = weight.detach().clone()
    base_opt = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    steps = [0] * model.base.depth
    mix = train.update(model, base_opt, adapters, X, Y, KEEP, 1, cfg, steps)
    assert mix['ew_enabled'] == 1 and mix['ew_residual_norm'] > 0.
    assert not any(mix[key] for key in train.QUERY_FIELDS)
    assert steps == [1] * model.base.depth and focus._writer_capture is None
    assert not torch.equal(weight.detach(), initial)
    control, control_base, control_adapters = deepcopy((model, base_opt, adapters))
    old = query_config()
    review_keep = KEEP.clone()
    review_keep[:, ::2] = False
    with patch.object(focus, 'capture_writer', side_effect=AssertionError('review must not capture')):
        review = train.update(model, base_opt, adapters, X, Y, review_keep, 2, cfg, steps)
    control_steps = [1] * model.base.depth
    reference = train.update(control, control_base, control_adapters, X, Y, review_keep, 2, old, control_steps)
    assert {key: review.pop(key) for key in writer.FIELDS} == dict.fromkeys(writer.FIELDS, 0)
    assert review == reference
    assert steps == control_steps == [2] * model.base.depth
    train.verify_tree(model.state_dict(), control.state_dict())
    train.verify_tree(adapters.state_dict(), control_adapters.state_dict())
    train.clock(adapters, model.adapter_parameters(4), 2)
    train.clock(base_opt, model.base.parameters(), 2)
    assert focus._writer_capture is None
