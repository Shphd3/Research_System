from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import e1_report as report
import e1_train as train
import e32_sparse as sparse
import e4_profile as profile
import e93_fallback as fallback
from test_e76_focus import TOKENS, one_thread, pair
from test_e82_policy import config as policy_config


def config(method):
    return dict(policy_config('policy_frequency'), q_fallback=method)


def test_config_and_budget():
    cfg = config('ce')
    for method in fallback.METHODS:
        train.validate_config(config(method))
    for changes in (dict(q_fallback='other'), dict(lm='e70b'), dict(ffn_split='prefix'),
                    dict(credit_path='body'), dict(v_scale=1.), dict(row_scale=1.),
                    dict(mix_extra=.1), dict(focus=dict(cfg['focus'], teacher='echo'))):
        with pytest.raises(AssertionError):
            train.validate_config(cfg | changes)
    _, model = pair(cfg)
    _, reference = pair(policy_config('policy_frequency'))
    arch = dict(dim=8, hidden=12, experts=4, depth=6, vocab=13, heads=4)
    budget = train.parameter_budget(model)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate='soft_detach', focus=cfg['focus'],
                                             q_fallback=cfg['q_fallback'])
    before = train.parameter_budget(reference)
    assert budget['base_total'] == before['base_total']
    assert all(budget[key] - before[key] == 9 for key in budget.keys() - {'base_total'})
    assert fallback.parameter_count(256) == 257


@pytest.mark.parametrize('method', fallback.METHODS)
def test_forward_identity_and_gradient_paths(method):
    z = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4).div(8).requires_grad_()
    m = torch.tensor([[0., 1.], [.1, .9]], requires_grad=True)
    dq = torch.ones_like(z, requires_grad=True)
    tail = torch.tensor([[True, False], [False, True]])
    keep = torch.ones_like(tail)
    module = fallback.QueryFallback(z, 4, method, 1)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(module(z, m), torch.ones_like(m[..., None]))
        with torch.no_grad():
            module.b.fill_(1.5)
            module.w.fill_(.25)
        with module.capture(True) as records:
            a = module(z, m)
            (sample,) = records
    logits, _, p, _ = sample
    signal = torch.zeros_like(z) if method == 'constant' else z.detach()
    expected = (F.linear(signal, module.w, module.b).squeeze(-1) + fallback.INITIAL_LOGIT).sigmoid()
    torch.testing.assert_close(p, expected)
    torch.testing.assert_close(a.squeeze(-1), 1. + 1.25 * (1. - m.detach()) * (.2 - expected))
    assert a[0, 1].item() == 1. and a[0, 0].item() < 1.
    loss = (a * dq).sum()
    g_dq, g_z, g_m, g_w, g_b = torch.autograd.grad(loss, (dq, z, m, module.w, module.b), allow_unused=True)
    train.verify_tree(g_dq, a.detach().expand_as(dq))
    assert g_z is g_m is None
    if method in fallback.TEACHERS:
        assert g_w is g_b is None
        label = tail.roll(1, 0) if method == 'shuffle' else tail
        raw = fallback.auxiliary(logits, tail, keep, method)
        error = (p - label.float()) / p.numel()
        w, b, z_grad, m_grad = torch.autograd.grad(raw, (module.w, module.b, z, m), allow_unused=True)
        torch.testing.assert_close(w, error.flatten()[None] @ z.detach().flatten(0, 1))
        torch.testing.assert_close(b, error.sum().reshape(1))
        assert z_grad is m_grad is None
    else:
        assert g_b.count_nonzero()
        assert bool(g_w.count_nonzero()) == (method == 'ce')


@pytest.mark.parametrize('method', fallback.METHODS)
def test_mix_review_restore_and_cache(method, tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'PARENT_STEPS', 0)
    cfg = config(method)
    _, model = pair(cfg)
    _, reference = pair(policy_config('policy_frequency'))
    focus = model.adapters[4].focus
    module = focus.fallback
    y = TOKENS.roll(-1, 1)
    keep = torch.ones_like(y, dtype=torch.bool)
    groups = train.credit_groups(np.array([0, 1] + [2] * (model.base.vocab - 2)), y.device, cfg)
    with torch.no_grad():
        gate = reference.adapters[4].focus
        focus.projection.weight.fill_(.04)
        gate.projection.weight.copy_(focus.projection.weight)
        train.verify_tree(model(TOKENS), reference(TOKENS))

    def optimizers(active):
        base = torch.optim.AdamW(active.base.parameters(), lr=torch.tensor(cfg['lr']), foreach=False)
        return base, train.adapter_optimizer(active, cfg['adapter_lr'])

    base, adapters = optimizers(model)
    clocks = [0] * model.base.depth
    mix = train.update(model, base, adapters, TOKENS, y, keep, 1, cfg, clocks, groups=groups)
    fields = report.audit_q_fallback(mix, cfg, 'mix', y.numel(), int((y >= 2).sum()))
    assert fields['qf_bce_enabled'] == int(method in fallback.TEACHERS)
    assert fields['qf_train'] == 1
    assert mix['objective'] == pytest.approx(mix['ce'] + train.BALANCE * mix['aux'] + mix['credit_weighted'] + fields['qf_bce_weighted'])
    assert clocks == [1] * model.base.depth
    train.check_clocks(model, base, adapters, 1, clocks)
    if method == 'constant':
        assert module.w.grad is not None and not module.w.grad.count_nonzero()
    state = deepcopy(module.state_dict())
    path = tmp_path / 'mix.pt'
    from hashlib import sha256
    from types import SimpleNamespace

    digest = lambda file: sha256(file.read_bytes()).hexdigest()
    progress = dict(step=1, answers=y.numel(), adapter_steps=clocks.copy())
    refs = {'base_fingerprint': 'fixture'}
    torch.save(dict(config=cfg, references=refs, step=1, data_cursor=1, tokens=y.numel(), progress=progress,
                    model=model.state_dict(), optimizer=base.state_dict(), adapter_optimizer=adapters.state_dict(),
                    rng=torch.get_rng_state()), path)
    arm = dict(cfg=cfg, root=tmp_path, refs=refs, finish=dict(checkpoints={'mix.pt': digest(path)}))
    _, restored = pair(cfg)
    rest_base, rest_adapters = optimizers(restored)
    with torch.random.fork_rng(devices=[]):
        rest_clocks = profile.restore_mix_update(SimpleNamespace(sha=digest),
                                                  SimpleNamespace(snapshot=lambda tree: tree, load_rng=torch.set_rng_state),
                                                  arm, restored, rest_base, rest_adapters, progress)
    review_keep = y < 2
    q_before = focus.projection.weight.detach().clone()
    review = train.update(model, base, adapters, TOKENS, y, review_keep, 2, cfg, clocks, groups=groups)
    replay = train.update(restored, rest_base, rest_adapters, TOKENS, y, review_keep, 2, cfg, rest_clocks, groups=groups)
    assert review == replay and clocks == rest_clocks == [2] * model.base.depth
    answers = int(review_keep.sum())
    fields = report.audit_q_fallback(review, cfg, 'review', answers, 0)
    assert fields['qf_train'] == fields['qf_bce_enabled'] == 0
    assert all(fields[key] == 0. for key in fallback.LOSS_FIELDS)
    assert fields['qf_low_n'] > 0 and fields['qf_low_n'] + fields['qf_high_n'] == answers
    assert fields['qf_low_common_n'] == fields['qf_low_n']
    assert fields['qf_low_common_a_mean'] == fields['qf_low_a_mean']
    assert fields['qf_low_tail_n'] == 0 and fields['qf_low_tail_a_mean'] is None
    logged = {}
    events = SimpleNamespace(log=lambda *args, extra, **kwargs: logged.update(extra))
    train.log_update(events, dict(review, step=2, phase='review', answers=answers,
                                  answers_total=y.numel() + answers), cfg['lr'])
    assert {key: value for key, value in logged.items() if key.startswith('qf_')} == {
        key: value for key, value in fields.items() if value is not None}
    train.verify_tree(module.state_dict(), state)
    train.verify_tree(model.state_dict(), restored.state_dict())
    train.verify_tree(adapters.state_dict(), rest_adapters.state_dict())
    train.check_clocks(model, base, adapters, 2, clocks)
    assert all(param.grad is None for param in module.parameters())
    assert (focus.projection.weight.detach() - q_before).chunk(4)[0].count_nonzero()
    assert module._record is None

    with torch.no_grad():
        model.eval()
        module.b.fill_(1.5)
        full = sparse.forward(model, TOKENS, cache=())
        changed = TOKENS.clone()
        changed[:, 3:] = (changed[:, 3:] + 2) % model.base.vocab
        torch.testing.assert_close(sparse.forward(model, changed)['logits'][:, :3], full['logits'][:, :3])
        part = sparse.forward(model, TOKENS[:, :2], cache=())
        logits = [part['logits']]
        for i in range(2, TOKENS.shape[1]):
            part = sparse.forward(model, TOKENS[:, i:i + 1], cache=part['cache'])
            logits.append(part['logits'])
        torch.testing.assert_close(torch.cat(logits, 1), full['logits'], atol=2e-6, rtol=2e-5)
        for actual, expected in zip(part['cache'].layers, full['cache'].layers, strict=True):
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference, atol=2e-6, rtol=2e-5)


def test_fields_preserve_masked_fp64_moments_and_empty_groups():
    mass = torch.tensor([[0., .25, .5, .9, .1]])
    a = torch.tensor([[.83, 1.17, .9, 1.1, .22]])
    p = torch.tensor([[.4, .02, .36, .07, .9]])
    tail = torch.tensor([[False, True, False, True, True]])
    keep = torch.tensor([[True, True, True, True, False]])
    sample = (None, mass, p, a)
    fields = fallback.fields(sample, tail, keep, True, torch.tensor(.7))
    assert fields['qf_bce_raw'] == torch.tensor(.7).item()
    for group, start in (('low', 0), ('high', 2)):
        selected = a[0, start:start + 2].double()
        assert fields[f'qf_{group}_n'] == 2
        assert fields[f'qf_{group}_a_mean'] == selected.mean().item()
        assert fields[f'qf_{group}_a_second'] == selected.square().mean().item()
        assert fields[f'qf_{group}_p_mean'] == p[0, start:start + 2].double().mean().item()
    assert fields['qf_low_common_a_mean'] == a[0, 0].item()
    assert fields['qf_low_tail_a_mean'] == a[0, 1].item()
    review = fallback.fields(sample, tail, keep & ~tail & (mass < .5), False, None)
    assert set(review) == set(fallback.FIELDS)
    assert review['qf_high_n'] == review['qf_low_tail_n'] == 0
    assert all(review[key] is None for key in (*fallback.MOMENT_FIELDS[3:6], 'qf_low_tail_a_mean'))


@pytest.mark.parametrize('method', fallback.METHODS)
def test_projection_matrix_flops_and_sample_selection(method):
    z = torch.ones(2, 3, 256, requires_grad=True)
    m = torch.zeros(2, 3)
    module = fallback.QueryFallback(z, 256, method, 1)
    for mix in (True, False):
        expected = fallback.matrix_flops(m.numel(), 256, mix)
        with FlopCounterMode(display=False) as work, module.capture(mix) as records:
            a = module(z, m)
            forward = work.get_total_flops()
            if mix:
                (sample,) = records
                loss = sample[0].sum() if method in fallback.TEACHERS else a.sum()
                loss.backward()
        assert forward == expected['qf_forward_matrix_flops']
        assert work.get_total_flops() - forward == expected['qf_weight_backward_matrix_flops']
        assert z.grad is None
    cfg = dict(config(method), mix=3, review=2)
    trace = [dict(step=i, phase='mix' if i <= 3 else 'review', probe_layer='', qf_train=int(i <= 3))
             for i in range(1, 6)]
    assert profile.sample_steps(trace, cfg, 6) == ({(-1, True): 1, (-1, False): 4}, {1, 4})
