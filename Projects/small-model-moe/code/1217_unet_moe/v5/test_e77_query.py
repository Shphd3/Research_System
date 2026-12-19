from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from test_e76_focus import TOKENS, config, one_thread, pair


def query_config(teacher='ce', gain=3):
    cfg = config('query')
    cfg['focus'].update(teacher=teacher, gain=gain)
    return cfg


def test_query_config_scope():
    for teacher in ('ce', 'echo', 'shuffle'):
        for gain in (1, 3):
            train.validate_config(query_config(teacher, gain))
    for gain in (True, False, 0, 2, '3'):
        with pytest.raises(AssertionError):
            train.validate_config(query_config(gain=gain))
    with pytest.raises(AssertionError):
        train.validate_config(query_config(teacher='other'))
    for field in ('teacher', 'gain'):
        cfg = query_config()
        del cfg['focus'][field]
        with pytest.raises(AssertionError):
            train.validate_config(cfg)
    cfg = query_config()
    cfg['focus']['gate'] = 'fixed'
    with pytest.raises(AssertionError):
        train.validate_config(cfg)


def adapters():
    _, fixed = pair(config('fixed'))
    _, query = pair(query_config())
    return fixed.adapters[4].focus, query.adapters[4].focus


@pytest.mark.parametrize('bf16', (False, True))
def test_initial_gate_parity_and_independent_sides(bf16):
    fixed, query = adapters()
    z = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8) / 8.
    mass = torch.tensor([[0., .2, .8]])
    cue = torch.tensor([[.1, .3, .4]])
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        q = z.to(torch.bfloat16) if bf16 else z
        k = -q
        # Exercise gate parity with nonzero branch outputs.
        weight = query.projection.weight
        weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .02)
        fixed.projection.weight.copy_(weight)
        expected = fixed(z, q, k, mass, cue)
        train.verify_tree(query(z, q, k, mass, cue), expected)
        query.b.fill_(2.)
        q_new, k_new = query(z, q, k, mass, cue)
        train.verify_tree(k_new, expected[1])
        train.verify_tree(q_new[:, :1], expected[0][:, :1])
        train.verify_tree(q_new[..., :6], expected[0][..., :6])
        assert (q_new[:, 1:, 6:] != expected[0][:, 1:, 6:]).any()


def test_auxiliary_stops_at_query_coefficients():
    _, model = pair(query_config('echo'))
    gate = model.adapters[4].focus
    with gate.capture_query() as captured:
        model(TOKENS)
        score, mass = captured.pop()
    loss, _ = train.query_auxiliary(score, mass, TOKENS, TOKENS.roll(-1, 1), 'echo')
    loss.backward()
    assert {name for name, p in model.named_parameters() if p.grad is not None} == {
        'adapters.4.focus.' + name for name in ('w', 'v', 'b')}
    assert gate._query_capture is None and not captured


@torch.no_grad()
def test_trained_query_is_prefix_causal_and_cache_equivalent():
    _, model = pair(query_config('shuffle'))
    gate = model.adapters[4].focus
    gate.projection.weight.copy_(torch.arange(gate.projection.weight.numel()).reshape_as(gate.projection.weight) * .04)
    gate.w.fill_(.1)
    gate.v.fill_(.2)
    gate.b.fill_(-.3)
    full = sparse.forward(model, TOKENS, cache=())
    model.eval()
    train.verify_tree(sparse.forward(model, TOKENS, cache=()), full)
    changed = TOKENS.clone()
    changed[:, 3:] = (changed[:, 3:] + 2) % model.base.vocab
    torch.testing.assert_close(sparse.forward(model, changed)['logits'][:, :3], full['logits'][:, :3])
    part = sparse.forward(model, TOKENS[:, :2], cache=())
    pieces = [part['logits']]
    for i in range(2, TOKENS.shape[1]):
        part = sparse.forward(model, TOKENS[:, i:i + 1], cache=part['cache'])
        pieces.append(part['logits'])
    torch.testing.assert_close(torch.cat(pieces, dim=1), full['logits'], atol=2e-6, rtol=2e-5)
    assert type(part['cache']) is sparse.HistoryCache
    for actual, expected in zip(part['cache'].layers, full['cache'].layers, strict=True):
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference, atol=2e-6, rtol=2e-5)
    assert gate._query_capture is None


def test_update_objectives_audit_and_actual_clocks():
    x = torch.tensor([[1, 2, 1, 2, 1, 3], [4, 5, 6, 7, 8, 9]])
    y = x.roll(-1, 1)
    full = torch.ones_like(x, dtype=torch.bool)
    review = full.clone()
    review[:, 2::2] = False
    labels = train.echo_mask(x, y).float()
    assert labels.sum() > 0
    assert not torch.equal(labels.roll(1, 0), labels)
    mix_rows = {}
    for teacher in ('ce', 'echo', 'shuffle'):
        cfg = query_config(teacher)
        baseline, model = pair(cfg)
        gate = model.adapters[4].focus
        assert set(dict(gate.named_parameters())) == {'projection.weight', 'w', 'v', 'b'}
        assert set(dict(gate.named_buffers())) == {'u'} and gate.u.item() == 2.
        assert all(not torch.count_nonzero(p) for p in gate.parameters())
        arch = dict(dim=8, hidden=12, experts=4, depth=6, vocab=13, heads=4)
        budget = train.parameter_budget(model)
        assert budget == report.parameter_counts(arch, 'continuous', reuse_gate='soft_detach', focus=cfg['focus'])
        assert budget['adapter_total'] - train.parameter_budget(baseline)['adapter_total'] == 64 + 10
        settings = train.focus_settings(cfg, dim=8, heads=4)
        assert settings['optimizer_steps'] == 2 and settings['fixed_coefficients'] == {'u': 2.}
        with torch.no_grad(), gate.capture_query() as captured:
            initial = model(x)
            score, mass = captured.pop()
        _, fixed = pair(config('fixed'))
        with torch.no_grad():
            train.verify_tree(initial, fixed(x))
        base_opt = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'], foreach=False)
        adapter_opt = train.adapter_optimizer(model, cfg['adapter_lr'])
        clocks = [0] * model.base.depth
        mix = train.update(model, base_opt, adapter_opt, x, y, full, 1, cfg, clocks)
        mix_rows[teacher] = mix
        assert clocks == [1] * model.base.depth and gate._query_capture is None
        assert mix['ce'] == train.masked_ce(initial['logits'], y, full).item()
        if teacher == 'ce':
            assert not any(mix[key] for key in train.QUERY_FIELDS)
            assert not gate.b.grad.count_nonzero()
        else:
            target = labels.roll(1, dims=0) if teacher == 'shuffle' else labels
            expected = (mass * F.binary_cross_entropy_with_logits(score, target, reduction='none')).mean()
            assert mix['query_raw'] == expected.item() and mix['query_coefficient'] == .01
            assert mix['query_target_count'] == int(target.sum())
            assert mix['query_mass'] == mass.sum().item()
            assert mix['query_weighted_target'] == (mass * target).sum().item()
        csv = {key: str(mix[key]) for key in train.QUERY_FIELDS}
        args = (cfg, 'mix', x.numpy(), y.numpy(), full.numpy())
        assert report.audit_query(csv, *args) == {key: mix[key] for key in train.QUERY_FIELDS}
        if teacher != 'ce':
            with pytest.raises(AssertionError):
                report.audit_query(dict(csv, query_target_count=str(x.numel())), *args)
        assert mix['objective'] == pytest.approx(mix['ce'] + train.BALANCE * mix['aux'] + mix['query_weighted'])
        with torch.no_grad():
            # Give the factual Q gate a branch difference before checking native CE credit.
            gate.projection.weight[:2].fill_(.1)
            expected_ce = train.masked_ce(model(x)['logits'], y, review).item()
        with patch.object(train, 'echo_mask', side_effect=AssertionError('review has no teacher')):
            result = train.update(model, base_opt, adapter_opt, x, y, review, 2, cfg, clocks)
        assert result['ce'] == expected_ce and not any(result[key] for key in train.QUERY_FIELDS)
        assert result['objective'] == pytest.approx(result['ce'] + train.BALANCE * result['aux'])
        assert gate._query_capture is None and clocks == [2] * model.base.depth
        assert all(p.grad is not None for p in gate.parameters())
        assert gate.b.grad.count_nonzero()
        for group in adapter_opt.param_groups:
            train.clock(adapter_opt, group['params'], 2)
        train.clock(base_opt, model.base.parameters(), 2)
    assert mix_rows['echo']['query_target_count'] == mix_rows['shuffle']['query_target_count'] > 0
    assert mix_rows['echo']['query_weighted_target'] != mix_rows['shuffle']['query_weighted_target']
