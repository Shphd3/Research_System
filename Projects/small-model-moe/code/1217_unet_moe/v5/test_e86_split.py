from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
import e86_split as split
from test_e76_focus import TOKENS, one_thread, pair
from test_e82_policy import config as policy_config


def config(method):
    return dict(policy_config('policy_frequency'), ffn_split=method)


def test_config_and_budget():
    for method in split.METHODS:
        train.validate_config(config(method))
    cfg = config('teacher')
    for options in (dict(ffn_split='invalid'), dict(focus=None), dict(mode='standard'),
                    dict(reuse_gate='rec_match_half'), dict(row_scale=1.), dict(v_scale=1.),
                    dict(ffn_execution=None), dict(mix_credit='policy_flat'), dict(mix_extra=.1),
                    dict(review_credit='within_common'), dict(ffn_write='native')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    assert split.parameter_count(256, 4) == 1281
    _, model = pair(cfg)
    _, control = pair(policy_config('policy_frequency'))
    arch = dict(dim=8, hidden=12, experts=4, depth=6, vocab=13, heads=4)
    actual = train.parameter_budget(model)
    assert actual == report.parameter_counts(arch, 'continuous', reuse_gate='soft_detach',
                                             focus=cfg['focus'], ffn_split=cfg['ffn_split'])
    before = train.parameter_budget(control)
    assert actual['base_total'] == before['base_total']
    assert all(actual[key] - before[key] == 41 for key in actual.keys() - {'base_total'})
    assert [i for i, adapter in enumerate(model.adapters) if hasattr(adapter, 'split')] == [4]


@pytest.mark.parametrize('zero_scale', (False, True))
def test_exact_local_gradient_and_label_independent_forward(zero_scale):
    x = torch.tensor([[[.5, -1.], [1., .25]], [[-.5, .5], [2., 1.]]], requires_grad=True)
    router = torch.tensor([[.1, .2], [.3, -.2], [.4, .1], [-.3, .2]], requires_grad=True)
    y = torch.tensor([[0., 1.], [1., 0.]])
    w = torch.tensor([[1., .5], [-1., .25], [.4, .2], [.1, -.2]])
    upstream = torch.arange(1., 17.).reshape(2, 2, 4) / 16.
    outputs = {}
    for method in split.METHODS:
        branch = split.ConditionalSplit(x, 2, 4, method, 1)
        with torch.no_grad():
            branch.correction.weight.copy_(w)
            if not zero_scale:
                branch.predictor.weight.fill_(.5)
                branch.predictor.bias.fill_(.3)
        native = F.linear(x, router)
        for target in (y, 1. - y):
            with branch.capture(target):
                scores = branch(x, native)
            logits = F.linear(x.detach(), branch.predictor.weight, branch.predictor.bias).squeeze(-1)
            a = torch.ones_like(y) if method == 'plain' else (logits.detach().sigmoid() - .2) / .4
            z = F.linear(x.detach(), w).tanh()
            train.verify_tree(scores, native + (.5 * z) * a[..., None])
            if target is y:
                outputs[method] = scores.detach()
            else:
                train.verify_tree(scores, outputs[method])
            credit = {'teacher': (target - .2) / .4, 'shuffle': (target.roll(1, 0) - .2) / .4}.get(method, a)
            grad_x, grad_router, grad_d, grad_pred = torch.autograd.grad(
                scores, (x, router, branch.correction.weight, branch.predictor.weight), upstream,
                allow_unused=True, retain_graph=True)
            expected_d = ((upstream * credit[..., None] * .5) * (1. - z.square())).flatten(0, 1).T @ x.detach().flatten(0, 1)
            torch.testing.assert_close(grad_d, expected_d, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(grad_x, upstream @ router)
            torch.testing.assert_close(grad_router, upstream.flatten(0, 1).T @ x.detach().flatten(0, 1))
            assert grad_pred is None
            if zero_scale and method != 'plain':
                torch.testing.assert_close(a, torch.zeros_like(a), atol=1e-7, rtol=0.)
    train.verify_tree(outputs['teacher'], outputs['shuffle'])
    train.verify_tree(outputs['teacher'], outputs['prefix'])
    term = torch.ones((2, 4), requires_grad=True)
    c = torch.tensor([[2.], [-.5]])
    out = split.WriteCredit.apply(term, torch.zeros_like(c), c)
    assert not out.count_nonzero()
    train.verify_tree(torch.autograd.grad(out.sum(), term)[0], c.expand_as(term))


def test_selected_dispatch_and_balance_follow_corrected_scores():
    _, model = pair(config('plain'))
    layer = model.base.layers[4]
    branch = model.adapters[4].split
    x = torch.ones(1, 2, model.base.dim)
    with torch.no_grad():
        layer.router.weight.copy_(torch.tensor([.10, .09, .08, .07])[:, None].expand_as(layer.router.weight) / x.shape[-1])
        branch.correction.weight[3].fill_(.5)
    with branch.capture(torch.zeros_like(x[..., 0])) as records:
        with patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch:
            output, aux, loads, routes, weights, _ = sparse.sparse_ffn(layer, x, None, None, split=branch)
            assert dispatch.call_count == 1
        prediction, switches = records
    scores = layer.router(x) + .5 * branch.correction(x).tanh()
    torch.testing.assert_close(weights, scores.gather(-1, routes).softmax(-1))
    torch.testing.assert_close(aux, 4 * (loads * scores.softmax(-1).mean((0, 1))).sum())
    assert output.shape == x.shape and routes.tolist() == [[[3, 0], [3, 0]]]
    assert all(rate.item() == 1. for rate in switches)
    bce, _ = split.auxiliary(prediction, switches, torch.zeros_like(x[..., 0]))
    assert torch.autograd.grad(bce, branch.predictor.bias)[0].count_nonzero()


@pytest.mark.parametrize('method', split.METHODS)
def test_mix_review_resume_and_cache(method):
    cfg = config(method)
    _, model = pair(cfg)
    _, reference = pair(policy_config('policy_frequency'))
    branch = model.adapters[4].split
    y = TOKENS.roll(-1, 1)
    keep = torch.ones_like(y, dtype=torch.bool)
    vocab_groups = np.array([0, 1] + [2] * (model.base.vocab - 2))
    groups = train.credit_groups(vocab_groups, TOKENS.device, cfg)
    with torch.no_grad():
        train.verify_tree(model(TOKENS), reference(TOKENS))
        assert not branch.correction.weight.count_nonzero() and not branch.predictor.weight.count_nonzero()
        assert branch.predictor.bias.sigmoid().item() == pytest.approx(.2)
    base_opt = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    clocks = [0] * model.base.depth
    mix = train.update(model, base_opt, adapters, TOKENS, y, keep, 1, cfg, clocks, groups=groups)
    tails = int((y >= 2).sum())
    fields = report.audit_ffn_split(mix, cfg, 'mix', y.numel(), tails)
    assert fields['es_bce_raw'] == pytest.approx(fields['es_bce_base'])
    assert fields['es_top1_change'] == fields['es_top2_change'] == 0.
    assert mix['objective'] == pytest.approx(mix['ce'] + train.BALANCE * mix['aux'] +
                                             mix['credit_weighted'] + fields['es_bce_weighted'])
    assert branch.predictor.weight.grad.count_nonzero()
    for group in adapters.param_groups:
        train.clock(adapters, group['params'], 1)
    _, restored = pair(cfg)
    restored.load_state_dict(deepcopy(model.state_dict()), strict=True)
    restored_base = torch.optim.AdamW(restored.base.parameters(), lr=cfg['lr'], foreach=False)
    restored_base.load_state_dict(deepcopy(base_opt.state_dict()))
    restored_adapter = train.adapter_optimizer(restored, cfg['adapter_lr'])
    restored_adapter.load_state_dict(deepcopy(adapters.state_dict()))
    restored_clocks = clocks.copy()
    predictor_before = deepcopy(branch.predictor.state_dict())
    review_keep = y <= 1
    with patch.object(branch, 'capture', side_effect=AssertionError('review must not capture labels')):
        review = train.update(model, base_opt, adapters, TOKENS, y, review_keep, 2, cfg, clocks, groups=groups)
    replay = train.update(restored, restored_base, restored_adapter, TOKENS, y, review_keep, 2, cfg,
                          restored_clocks, groups=groups)
    assert review == replay and clocks == restored_clocks == [2] * model.base.depth
    assert report.audit_ffn_split(review, cfg, 'review', y.numel(), 0) == dict.fromkeys(split.FIELDS, 0)
    train.verify_tree(branch.predictor.state_dict(), predictor_before)
    train.verify_tree(model.state_dict(), restored.state_dict())
    train.verify_tree(adapters.state_dict(), restored_adapter.state_dict())
    train.clock(adapters, branch.predictor.parameters(), 1)
    train.clock(adapters, branch.correction.parameters(), 2)
    assert all(param.grad is None for param in branch.predictor.parameters())
    with torch.no_grad():
        model.eval()
        branch.correction.weight.copy_(torch.arange(32).reshape(4, 8) * .02)
        branch.predictor.bias.fill_(.2)
        full = sparse.forward(model, TOKENS, cache=(), trace=True)
        changed = TOKENS.clone()
        changed[:, 3:] = (changed[:, 3:] + 2) % model.base.vocab
        torch.testing.assert_close(sparse.forward(model, changed)['logits'][:, :3], full['logits'][:, :3])
        part = sparse.forward(model, TOKENS[:, :2], cache=(), trace=True)
        pieces = [part['logits']]
        routes = [part['routes']]
        for i in range(2, TOKENS.shape[1]):
            part = sparse.forward(model, TOKENS[:, i:i + 1], cache=part['cache'], trace=True)
            pieces.append(part['logits'])
            routes.append(part['routes'])
        torch.testing.assert_close(torch.cat(pieces, 1), full['logits'], atol=2e-6, rtol=2e-5)
        train.verify_tree(torch.cat(routes, 2), full['routes'])


def test_profile_replays_three_updates_with_sealed_mix_restore(tmp_path, monkeypatch):
    from hashlib import sha256
    from types import SimpleNamespace

    import e4_profile as profile

    monkeypatch.setattr(train, 'PARENT_STEPS', 0)
    monkeypatch.setattr(train.data, 'SPAN', TOKENS.shape[1])
    cfg = dict(config('teacher'), batch=len(TOKENS), mix=3, review=2, eval_steps=[0, 3, 5])
    _, original = pair(cfg)
    _, replay_model = pair(cfg)
    vocab = np.array([0, 1] + [2] * (original.base.vocab - 2))
    training_groups = train.credit_groups(vocab, TOKENS.device, cfg)
    documents = torch.cat((TOKENS, TOKENS[:, :1]), dim=1).numpy()
    words = np.concatenate([np.roll(documents, i, axis=1) for i in range(5)])

    def optimizers(model):
        base = torch.optim.AdamW(model.base.parameters(), lr=torch.tensor(cfg['lr']), foreach=False)
        train.set_projection_rates(model.base, base, cfg)
        return base, train.adapter_optimizer(model, cfg['adapter_lr'])

    base, adapters = optimizers(original)
    replay_base, replay_adapters = optimizers(replay_model)
    clocks = [0] * original.base.depth
    trace, measures = [], {}
    answers = 0
    path = tmp_path / 'mix.pt'
    refs = {'base_fingerprint': 'fixture'}

    def digest(file):
        return sha256(file.read_bytes()).hexdigest()

    for step, x, y, keep, exposure in train.data.updates(words, vocab, cfg):
        result = train.update(original, base, adapters, torch.as_tensor(x), torch.as_tensor(y),
                              torch.as_tensor(keep), step, cfg, clocks, groups=training_groups)
        measures[step] = result
        phase = 'mix' if step <= cfg['mix'] else 'review'
        trace.append(dict(step=str(step), phase=phase, probe_layer='', probe_admitted='0',
                          es_enabled=str(result['es_enabled']), **exposure,
                          step_cuda_seconds='1.0', step_wall_seconds='2.0'))
        answers += exposure['answers']
        if step == cfg['mix']:
            progress = dict(step=step, answers=answers, adapter_steps=clocks.copy())
            rng = torch.Generator().manual_seed(186).get_state()
            torch.save(dict(config=cfg, references=refs, step=step, data_cursor=step, tokens=answers,
                            progress=progress, model=original.state_dict(), optimizer=base.state_dict(),
                            adapter_optimizer=adapters.state_dict(), rng=rng), path)
        if step == cfg['mix'] + 1:
            expected_review_state = deepcopy((original.state_dict(), base.state_dict(), adapters.state_dict()))

    representative, sampled = profile.sample_steps(trace, cfg, original.base.depth)
    assert sampled == {1, 2, 4} and representative == {(-1, True): 1, (-1, False): 4}
    arm = dict(cfg=cfg, root=tmp_path, refs=refs, finish=dict(checkpoints={'mix.pt': digest(path)}))
    engine = SimpleNamespace(snapshot=lambda tree: tree, load_rng=torch.set_rng_state)
    replay_clocks = [0] * replay_model.base.depth
    with torch.random.fork_rng(devices=[]), patch.object(train, 'update', wraps=train.update) as update:
        for step, x, y, keep, _ in profile.replay_batches(words, vocab, cfg, max(sampled), sampled):
            if step == cfg['mix'] + 1:
                replay_clocks[:] = profile.restore_mix_update(SimpleNamespace(sha=digest), engine, arm,
                                                               replay_model, replay_base, replay_adapters, progress)
                assert torch.equal(torch.get_rng_state(), rng)
            result = update(replay_model, replay_base, replay_adapters, torch.as_tensor(x), torch.as_tensor(y),
                            torch.as_tensor(keep), step, cfg, replay_clocks, groups=training_groups)
            train.verify_tree(result, measures[step])
        assert [call.args[6] for call in update.call_args_list] == [1, 2, 4]
    train.check_clocks(replay_model, replay_base, replay_adapters, 4, replay_clocks)
    train.verify_tree((replay_model.state_dict(), replay_base.state_dict(), replay_adapters.state_dict()),
                      expected_review_state)
    profiles = {step: {'matrix_attention_flops': 50 if step == 4 else 70} for step in sampled}
    rows = list(profile.budget_rows('fixture', trace, representative, profiles))
    assert [row['representative_step'] for row in rows] == [1, 1, 1, 4, 4]
    assert [row['step'] for row in rows if row['directly_profiled']] == [1, 2, 4]
    assert [row['update_flops'] for row in profile.phase_rows('fixture', rows)] == [210, 100, 310]
