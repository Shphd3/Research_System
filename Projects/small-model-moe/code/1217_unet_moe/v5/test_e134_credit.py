import pytest
import torch
from torch.nn import functional as F

import e134_credit as credit
import e134_train as train
from test_e70_train import template


X = torch.tensor([[1, 2, 3], [4, 5, 6]])
Y = torch.tensor([[2, 3, 4], [5, 6, 7]])
ARCH = dict(engine='per_layer', dim=8, heads=2, experts=4, hidden=8, vocab=8, span=3,
            depth=6, rotary=True, balance='aux')


def configuration(**changes):
    spec = dict(mode='residual', strength=1., start=0, layer=5, write=1., teach=0.)
    spec.update(changes)
    return dict(arch=dict(ARCH, e134=spec), bf16=False, lb=.01)


def inputs():
    p = torch.tensor([[.1, .3, .6], [.5, .2, .3], [.25, .25, .5], [.4, .4, .2]])
    y = torch.tensor([0, 1, 2, 1])
    w = torch.tensor([[.6, .4, 0., 0.], [0., .5, .5, 0.], [0., .4, 0., .6], [.6, 0., .4, 0.]])
    obs = torch.tensor([[60., 0., 0.], [0., 80., 0.], [0., 0., 40.], [7., 3., 0.]])
    pred = torch.tensor([[4., 10., 40.], [10., 30., 15.], [4., 17., 12.], [4., 10., 4.]])
    return p, y, w, obs, pred


@pytest.mark.parametrize('mode', credit.MODES[1:])
def test_score_matches_explicit_vocab_enumeration(mode):
    p, y, w, obs, pred = inputs()
    r = (obs.double() + 4).log()
    if mode != 'raw':
        r -= (pred.double() + 4).log()
    b = (r - r.mean(0)).clamp(-1.5, 1.5)
    expected = torch.empty_like(w)
    for i in range(len(y)):
        source = (i - len(y) // 2) % len(y) if mode == 'shuffle' else i
        for e in range(w.shape[1]):
            expert = (e - 1) % w.shape[1] if mode == 'rotate' else e
            terms = p[source].double() * b[expert].exp()
            value = (terms[y[source]] / terms.sum()).log() - p[source, y[source]].double().log()
            expected[i, e] = -value if mode == 'reverse' else value
    score, ratio = credit.score(p, y, w, obs, pred, mode=mode, strength=.8, active=torch.tensor(True))
    torch.testing.assert_close(score, expected, atol=3e-7, rtol=2e-6)
    q = (expected * .8).clamp(-3, 3).exp()
    torch.testing.assert_close(ratio, q / (w * q).sum(1, keepdim=True))
    torch.testing.assert_close((w * ratio).sum(1), torch.ones(len(y)))


def test_credit_reads_previous_batch_and_keeps_exact_disabled_coefficients():
    cfg = configuration(start=2)
    model = credit.build(cfg['arch'])
    p, y, w, _, _ = inputs()
    p = F.pad(p, (0, 5))
    for step in range(3):
        obs, pred = model.e134_observed.clone(), model.e134_predicted.clone()
        _, prior = credit.score(p, y, w, obs, pred, mode='residual', strength=1., active=torch.tensor(step >= 2))
        coeff, teacher = credit.credit_batch(model, p.log(), y, w)
        torch.testing.assert_close(teacher, w * prior)
        if step < 2:
            assert torch.equal(coeff, torch.ones_like(coeff))
        else:
            assert not torch.equal(teacher, w)
        assert torch.equal(coeff.squeeze(-1).T[w == 0], torch.ones_like(w[w == 0]))
        reference = obs * credit.DECAY
        for i, token in enumerate(y):
            reference[:, token] += w[i]
        torch.testing.assert_close(model.e134_observed, reference)
        torch.testing.assert_close(model.e134_predicted, pred * credit.DECAY + w.T @ p)
    assert model.e134_steps.item() == 3 and model.e134_active_steps.item() == 1
    assert model.e134_active_tokens.item() == len(y)


def test_w2_matches_manual_vjp_and_batch_slots_are_independent():
    h = torch.arange(1., 13.).reshape(2, 3, 2).requires_grad_()
    w = torch.tensor([[[2.], [1.]], [[3.], [-1.]]], requires_grad=True)
    dy = torch.tensor([[[2.], [.4], [1.]], [[0.], [3.], [.1]]])
    first, second = {}, {}
    a = credit._CreditW2.apply(h, w, first)
    b = credit._CreditW2.apply(h, w, second)
    first['coeff'] = torch.tensor([[[.5], [1.], [1.2]], [[1.], [1.5], [.7]]])
    second['coeff'] = torch.ones_like(first['coeff'])
    torch.testing.assert_close(a, torch.bmm(h, w), atol=0, rtol=0)
    dx, dw = torch.autograd.grad(a, (h, w), dy)
    _, native = torch.autograd.grad(b, (h, w), dy)
    torch.testing.assert_close(dx, torch.bmm(dy, w.transpose(1, 2)))
    torch.testing.assert_close(dw, torch.bmm(h.transpose(1, 2), dy * first['coeff']))
    assert not torch.equal(dw, native)


def test_router_teacher_is_zero_value_and_detaches_input_and_distribution():
    router = torch.nn.Linear(2, 4, bias=False)
    x = torch.tensor([[1., 2.], [4., 3.]], requires_grad=True)
    w = torch.tensor([[.7, .3, 0., 0.], [0., .5, .5, 0.]], requires_grad=True)
    teacher = torch.tensor([[.4, .6, 0., 0.], [0., .6, .4, 0.]], requires_grad=True)
    term = credit.router_term(router, x, w, teacher, .8)
    assert term.item() == 0.
    term.backward()
    torch.testing.assert_close(router.weight.grad, .4 * (w - teacher).T @ x)
    assert x.grad is w.grad is teacher.grad is None


@pytest.mark.parametrize('bf16', [False, True])
def test_training_forward_native_non_w2_gradients_and_eval_roundtrip(tmp_path, bf16):
    cfg = configuration()
    cfg['bf16'] = bf16
    native = credit.build(ARCH)
    model = credit.build(cfg['arch'])
    model.load_state_dict(native.state_dict(), strict=False)
    assert list(dict(model.named_parameters())) == list(dict(native.named_parameters()))
    model.e134_steps.fill_(1)
    model.e134_observed.copy_(torch.arange(32.).reshape(4, 8).flip(1))
    model.e134_observed[0, ::2] += 100.
    model.e134_observed[1, 1::2] += 100.
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = credit._native_objective(cfg, native, X, Y)
        actual = credit.objective(cfg, model, X, Y)
    for a, b in zip(actual[:4], expected[:4], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert model.layers[-1]._e134_batch is None
    actual[0].backward()
    expected[0].backward()
    for name, param in model.named_parameters():
        if name != 'layers.5.expert_w2':
            torch.testing.assert_close(param.grad, native.get_parameter(name).grad, atol=0, rtol=0)
    path = tmp_path / 'state.pt'
    torch.save(dict(config=cfg, model=model.state_dict()), path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    restored = credit.build(saved['config']['arch']).eval()
    restored.load_state_dict(saved['model'], strict=True)
    with torch.no_grad():
        first = model.eval()(X, trace=True)
        second = restored(X, trace=True)
        for key in first:
            torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
        for key, value in saved['model'].items():
            torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
        native.eval().load_state_dict({key: value for key, value in saved['model'].items() if not key.startswith('e134_')})
        torch.testing.assert_close(first['logits'], native(X)['logits'], atol=0, rtol=0)


@pytest.mark.parametrize('mode', ['identity', 'residual'])
def test_native_e70_scope_and_code_snapshot(tmp_path, mode):
    spec = configuration(mode=mode)['arch']['e134']
    original = train.e70.config_for, train.e70.snapshot, train.engine.build, train.engine.objective, train.u.seal
    with pytest.raises(RuntimeError, match='probe'):
        with train.patched_e70(2841, .002, spec):
            cfg = train.e70.config_for(template(), 2841)
            expected = original[0](template(), 2841)
            assert cfg == dict(expected, arch=dict(expected['arch'], e134=spec))
            assert (train.engine.objective is original[3]) == (mode == 'identity')
            model = train.engine.build(dict(ARCH, e134=spec))
            assert any(name.startswith('e134_') for name, _ in model.named_buffers()) == (mode != 'identity')
            code = train.e70.snapshot(tmp_path, train.u, (train.engine,))
            assert {'e134_train.py', 'e134_credit.py', 'test_e134_credit.py', 'e125_route.py'} <= {
                path.name for path in (tmp_path / 'src').iterdir()}
            for name, digest in code.items():
                assert train.u.sha(tmp_path / 'src' / name.rsplit('/', 1)[-1]) == digest
            raise RuntimeError('probe')
    assert (train.e70.config_for, train.e70.snapshot, train.engine.build, train.engine.objective, train.u.seal) == original
