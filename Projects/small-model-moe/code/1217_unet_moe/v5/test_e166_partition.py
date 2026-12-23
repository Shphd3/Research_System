from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import e166_partition as partition
from test_e145_stage import CFG, RATE, X, Y, exact, make_model, prime_parent


base, e99, engine, read, stage, u = (partition.base, partition.e99, partition.engine,
                                    partition.read, partition.stage, partition.u)


def decomposed_loss(logits, selected, y, rho, scalar):
    terms = []
    for z, s, gold in zip(logits.flatten(0, 1), selected.flatten(), y.flatten(), strict=True):
        if rho == 1. or z.detach().softmax(0)[s] >= .95 or (scalar and s != gold):
            terms.append(F.cross_entropy(z[None], gold[None]))
            continue
        remaining = z[torch.arange(len(z)) != s]
        log_odds = z[s] - remaining.logsumexp(0)
        bce = F.binary_cross_entropy_with_logits(log_odds, (s == gold).to(z.dtype))
        conditional = 0. if s == gold else remaining.logsumexp(0) - z[gold]
        terms.append(rho * bce + conditional)
    return torch.stack(terms).mean()


@pytest.mark.parametrize('site', partition.SITES)
@pytest.mark.parametrize('scalar', [False, True])
@pytest.mark.parametrize('weight', [.25, .5, 1.])
def test_one_linear_matches_separate_bce_and_conditional_autograd(site, scalar, weight):
    head = nn.Linear(4, 4, bias=False, dtype=torch.float64)
    h = torch.eye(4, dtype=torch.float64).reshape(2, 2, 4).requires_grad_()
    x = torch.tensor([[0, 1], [2, 3]])
    y = torch.tensor([[0, 1], [2, 3]])
    lookup = torch.tensor([0, 0, 0, 3])
    logits = h.new_tensor([[.7, 0., -.1, .3], [.4, .2, 0., .1], [80., 0., -1., 0.], [0., 0., 0., 80.]])
    with torch.no_grad():
        head.weight.copy_(logits.T)
    raw = head(h)
    loss = F.cross_entropy(raw.flatten(0, 1), y.flatten())
    raw_grads = torch.autograd.grad(loss, (h, head.weight))
    selected = lookup[x]
    rho = 1. if site == 'zero' else weight
    z = head(h)
    active = decomposed_loss(z, selected, y, rho, scalar)
    dh, dw = torch.autograd.grad(active, (h, head.weight))
    expected_h = dh if site in ('trunk', 'both') else raw_grads[0]
    expected_w = dw if site in ('head', 'both') else raw_grads[1]
    with head.register_forward_hook(partition.projection_hook(lookup, x, y, site, rho, scalar)):
        actual = head(h)
    exact(raw, actual)
    ce = F.cross_entropy(actual.flatten(0, 1), y.flatten())
    exact(ce, loss)
    got_h, got_w = torch.autograd.grad(ce, (h, head.weight))
    if rho == 1. or site == 'trunk':
        exact(got_w, raw_grads[1])
    torch.testing.assert_close(got_h, expected_h, atol=2.e-15, rtol=2.e-14)
    torch.testing.assert_close(got_w, expected_w, atol=2.e-15, rtol=2.e-14)
    exact(got_h[1], raw_grads[0][1])
    exact(got_w[:, 2:], raw_grads[1][:, 2:])
    assert not head._forward_hooks


@pytest.mark.parametrize('prior', partition.PRIORS)
def test_prior_uses_parent_rows_only_no_boundary_pairs_and_lowest_tie(monkeypatch, prior):
    monkeypatch.setattr(base.e70, 'ROWS', 3)
    words = np.array([[1, 2, 4], [1, 3, 4], [3, 2, 2], [1, 5, 5]], dtype=np.uint16)
    table, info = partition.build_table(words, 6, prior)
    pair = np.array([2, 2, 2, 2, 2, 2])
    # Token 2 has successors 4 and 2 once each. Token 3 has the same tie.
    expected = np.roll(pair, 4093) if prior == 'shift' else pair
    np.testing.assert_array_equal(table, expected)
    assert info == dict(parent_rows=3, parent_words_sha256=u.digest(words[:3]), transitions=6,
                        seen_inputs=3, global_successor=2, global_successor_count=3, hits=3, hit_rate=.5)
    words[0, -1] = 5
    words[1, 1] = 0
    table, _ = partition.build_table(words, 6, prior)
    # With the changed rows, 1 chooses 0, 0 chooses 4 and 3 chooses 2.
    pair = np.array([4, 0, 2, 2, 2, 2])
    expected = {'global': np.full(6, 2), 'pair': pair, 'shift': np.roll(pair, 4093)}[prior]
    np.testing.assert_array_equal(table, expected)


def cpu_objective(cfg, model, x, y):
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=cfg['bf16']):
        result = model(x)
        ce = F.cross_entropy(result['logits'].flatten(0, 1), y.flatten(), ignore_index=-100)
        aux = result['aux']
        return ce + cfg['lb'] * aux, ce, aux, result['loads'], []


@pytest.mark.parametrize('site,weight', [('zero', .5), ('head', 1.), ('trunk', 1.), ('both', 1.)])
def test_bf16_identity_calls_native_head_once_and_leaves_eval_clean(site, weight):
    model, opt = make_model(CFG)
    read.attach(model, opt, read.options(mode='output'))
    cfg = dict(CFG, bf16=True)
    policy = partition.options(site, 'pair', weight)
    objective = partition.training_objective(cpu_objective, np.arange(model.vocab), policy)
    calls = []

    def record(_module, _args, output):
        calls.append(output.dtype)

    with model.lm_head.register_forward_hook(record):
        for x, y in ((X, Y), (X.flip(1), Y.flip(1))):
            expected = cpu_objective(cfg, model, x, y)
            expected[0].backward()
            gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
            model.zero_grad(set_to_none=True)
            actual = objective(cfg, model, x, y)
            e99.exact_tree(actual, expected)
            actual[0].backward()
            for name, p in model.named_parameters():
                exact(p.grad, gradients[name])
            model.zero_grad(set_to_none=True)
            assert len(model.lm_head._forward_hooks) == 1
        model.eval()
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            assert model(X)['logits'].dtype == torch.bfloat16
    assert calls == [torch.bfloat16] * 5
    assert not model.lm_head._forward_hooks


def test_parent_config_snapshot_and_strict_reload(tmp_path, monkeypatch):
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    parent_path, final = tmp_path / 'parent.pt', tmp_path / 'final.pt'
    monkeypatch.setattr(base.e70, 'ROWS', 2)
    words = np.array([[1, 2, 3, 4, 5], [2, 3, 7, 8, 9], [2, 0, 0, 0, 0]], dtype=np.uint16)
    monkeypatch.setattr(base, 'open_inputs', lambda *_: (CFG, parent_path, 'fixture', words, None, None, None, {}))
    monkeypatch.setattr(base, 'snapshot_code', lambda out: (out / 'src').mkdir() or {})
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    monkeypatch.setattr(engine, 'objective', cpu_objective)
    store_rng = engine.store_rng
    monkeypatch.setattr(engine, 'store_rng', lambda _device: store_rng('cpu'))

    def load_parent(cfg, path, m, optimizer):
        assert cfg is CFG and path == parent_path and m is model and optimizer is opt
        return base.START, base.START * e99.TOKENS_PER_STEP

    monkeypatch.setattr(engine, 'load_state', load_parent)

    def fake_run(tag, *, parent, stream_start, lr, mode, gain, delay, gate, pilot):
        cfg, path, *_ = base.open_inputs(parent, stream_start)
        assert cfg['e166']['table'][2] == 3 and 'e166' not in CFG
        assert engine.load_state(cfg, path, model, opt)[0] == base.START
        fork = base.options(parent, stream_start, lr, mode, gain, delay, gate, 0., 'all', pilot)
        assert fork['e145'] == read.options(mode='output')
        assert e99.fork_copy(model, opt, fork, X, None, None)['exact_logits']
        stop, _, _ = base.schedule(base.START, pilot)
        with base.training_scope(fork['e129']):
            stats = engine.iteration(cfg, model, opt, X, Y, torch.tensor(lr))
            exact(stats[3], stats[0] + cfg['lb'] * stats[1])
            gates = set(opt.param_groups[-1]['params'])
            for p, state in opt.state.items():
                assert state['step'].item() == (1 if p in gates else base.START + 1)
                state['step'].fill_(stop - base.START if p in gates else stop)
            e99.save_checkpoint(final, model, opt, cfg, fork, stop, None)
            assert e99.audit_reload(final, u.sha(final), model, opt, X, None, fork, None, stop)['exact']
        code = base.snapshot_code(tmp_path)
        u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=fork), code=code))
        return tmp_path

    monkeypatch.setattr(base, 'run', fake_run)
    assert partition.run('trial', site='head', prior='pair', pilot=True) == tmp_path
    manifest = u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == partition.KIND + '_pilot'
    assert manifest['settings']['e166']['parent_counts']['transitions'] == 8
    for name, digest in manifest['code'].items():
        assert u.sha(tmp_path / 'src' / Path(name).name) == digest
    u.check_files(tmp_path, manifest['files'])
    rng = torch.get_rng_state()
    torch.rand(3)
    restored, restored_opt, saved = partition.load_checkpoint(final, sha256=manifest['files']['final.pt'])
    exact(torch.get_rng_state(), rng)
    e99.exact_tree(restored(X), model(X))
    e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    assert not restored.lm_head._forward_hooks
    assert saved['config']['e166']['table_sha256'] == manifest['settings']['e166']['table_sha256']
    damaged = tmp_path / 'damaged.pt'
    for change in ('table', 'policy'):
        bad = deepcopy(saved)
        record = bad['config']['e166']
        if change == 'table':
            record['table'][2] = 0
        else:
            record['policy']['rho'] = .9
        torch.save(bad, damaged)
        with pytest.raises(AssertionError):
            partition.load_checkpoint(damaged, sha256=u.sha(damaged))


def test_cli_and_weight_contract():
    args = partition.parse_args(['trial', '--site', 'zero', '--prior', 'global', '--scalar'])
    assert vars(args) == dict(tag='trial', site='zero', prior='global', weight=.5, scalar=True,
                              parent='e70a2', stream_start=430000, lr=RATE, pilot=False)
    assert partition.options('zero', 'global', .25)['rho'] == 1.
    for weight in (.249, 1.001, float('inf'), float('nan')):
        with pytest.raises(ValueError):
            partition.options('head', 'pair', weight)
