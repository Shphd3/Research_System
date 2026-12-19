from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import e66_velocity as velocity


def adam_fixture(weight):
    optimizer = torch.optim.AdamW([weight], lr=torch.tensor(.03), betas=(.9, .95), eps=1e-8,
                                  weight_decay=.02, foreach=False)
    optimizer.state[weight].update(step=torch.tensor(4096.), exp_avg=torch.ones_like(weight),
                                   exp_avg_sq=torch.ones_like(weight))
    return optimizer


def test_fresh_write_reverses_the_sign_of_the_total_write():
    weight = nn.Parameter(torch.tensor([1., 2.]))
    optimizer = adam_fixture(weight)
    state = optimizer.state[weight]
    old = weight.detach().clone()
    snapshot = deepcopy(state)
    shadow = velocity.adamw_zero(weight, state, optimizer.param_groups[0])
    control = nn.Parameter(old.clone())
    independent = adam_fixture(control)
    control.grad = torch.zeros_like(control)
    independent.step()
    torch.testing.assert_close(shadow, control, atol=0., rtol=0.)
    for key in snapshot:
        torch.testing.assert_close(state[key], snapshot[key], atol=0., rtol=0.)
    torch.testing.assert_close(weight, old, atol=0., rtol=0.)
    weight.grad = -torch.ones_like(weight)
    optimizer.step()
    now = weight.detach()
    matrices = {name: velocity.write_matrix(now, old, shadow, name) for name in velocity.METHODS}
    assert (matrices['last'] < 0).all() and (matrices['fresh'] > 0).all()
    torch.testing.assert_close(matrices['last'], matrices['fresh'] + matrices['momentum'], atol=0., rtol=0.)
    assert torch.equal(matrices['current'], now)
    assert torch.equal(matrices['shuffle'], matrices['fresh'])
    assert torch.equal(matrices['reverse'], -matrices['fresh'])
    assert independent.state[control]['step'].item() == optimizer.state[weight]['step'].item() == 4097


def test_teacher_pairing_shuffle_and_rms():
    primary = torch.tensor([[0, 0], [0, 1], [2, 3], [2, 3]])
    common = torch.tensor([[True, True], [True, True], [True, False], [False, False]])
    matched = velocity.paired_mask(primary, common)
    assert matched.tolist() == [[True, False], [True, False], [False, True], [False, True]]
    x = torch.arange(1., 9.).reshape(4, 2, 1)
    g = x.flip(0)
    w1 = torch.arange(1., 5.).reshape(4, 1, 1)
    matrix = torch.tensor([1., -2., .5, 3.]).reshape(4, 1, 1)
    scores = velocity.teacher_scores(x.requires_grad_(), g, w1, matrix)
    expected = torch.cat([-g * F.gelu(x * w1[i, 0, 0]) * matrix[i, 0, 0] for i in range(4)], dim=-1)
    torch.testing.assert_close(scores, expected)
    assert not scores.requires_grad
    swapped = velocity.pair_rows(scores)
    assert torch.equal(swapped, scores[[1, 0, 3, 2]])
    teacher, rms = velocity.normalized_teacher(swapped, primary)
    assert not teacher.gather(-1, primary.unsqueeze(-1)).any() and (rms > 0).all()
    torch.testing.assert_close(teacher.sum(-1), torch.zeros_like(rms), atol=5e-7, rtol=0.)
    torch.testing.assert_close(teacher.square().sum(-1), torch.full_like(rms, 3.))
    flat = torch.full_like(scores, 5.)
    assert all(not value.any() for value in velocity.normalized_teacher(flat, primary))


@pytest.mark.parametrize('teacher,paired,reason', [([2., 0.], True, 'collinear'),
                                                  ([-2., 0.], True, 'collinear'),
                                                  ([0., 0.], True, 'zero_teacher'),
                                                  ([0., 2.], False, 'no_pairs')])
def test_inactive_rotation_keeps_gradient_exact(teacher, paired, reason):
    gradient = torch.tensor([1., 0.])
    actual, flags = velocity.rotate_gradient(gradient, torch.tensor(teacher), torch.tensor(paired))
    assert torch.equal(actual, gradient) and not flags[0]
    reasons = dict(zip(('no_pairs', 'zero_grad', 'zero_teacher', 'collinear'), flags[4:], strict=True))
    assert reasons[reason] and sum(map(int, reasons.values())) == 1


class Layer(nn.Module):
    def __init__(self, rng):
        super().__init__()
        self.router = nn.Linear(3, 4, bias=False)
        self.expert_w1 = nn.Parameter(torch.randn(4, 3, 4, generator=rng) * .2)
        self.expert_w2 = nn.Parameter(torch.randn(4, 4, 3, generator=rng) * .2)

    def forward(self, x):
        scores = self.router(x)
        logits, routes = scores.topk(2, dim=-1)
        first = torch.einsum('btd,btkdh->btkh', x, self.expert_w1[routes]).gelu() if False else None
        hidden = F.gelu(torch.einsum('btd,btkdh->btkh', x, self.expert_w1[routes]))
        values = torch.einsum('btkh,btkhd->btkd', hidden, self.expert_w2[routes])
        output = (values * logits.softmax(-1).unsqueeze(-1)).sum(-2)
        velocity.record(self, x, output, routes)
        return x + output


def train_fixture():
    rng = torch.Generator().manual_seed(66)
    model = nn.Module()
    model.base = nn.Module()
    model.base.layers = nn.ModuleList([Layer(rng), Layer(rng)])
    for layer in model.base.layers:
        with torch.no_grad():
            layer.router.weight.copy_(torch.randn(4, 3, generator=rng) * .1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.03), weight_decay=.02, foreach=False)
    for param in model.parameters():
        optimizer.state[param].update(step=torch.tensor(4096.), exp_avg=torch.zeros_like(param),
                                      exp_avg_sq=torch.ones_like(param))
    x = torch.randn(8, 256, 3, generator=rng).repeat_interleave(2, dim=0).requires_grad_()
    tokens = torch.zeros((16, 256), dtype=torch.long)
    common = torch.tensor([True, False])
    return model, optimizer, x, tokens, common


def factual(model, x):
    for layer in model.base.layers:
        x = layer(x)
    return x


def test_two_steps_only_change_router_gradients_and_keep_global_norm():
    model, opt, x, tokens, common = train_fixture()
    keys = tuple(model.state_dict())
    for step in (1, 2):
        opt.zero_grad(set_to_none=True)
        x.grad = None
        with velocity.capture(model, opt, tokens, common, step, 'fresh') as cap:
            output = factual(model, x)
        assert len(cap.records) == 2
        (output.square().mean() + .1 * output.mean()).backward()
        before = {p: p.grad.clone() for p in model.parameters()}
        old_input_grad = x.grad.clone()
        old_weight = [layer.expert_w2.detach().clone() for layer in model.base.layers]
        stats = velocity.apply(cap)
        assert not cap.records and tuple(model.state_dict()) == keys
        assert all(type(value) in (int, float) for value in stats.values())
        routers = {layer.router.weight for layer in model.base.layers}
        for param, gradient in before.items():
            if step == 1 or param not in routers:
                assert torch.equal(param.grad, gradient)
            else:
                assert not torch.equal(param.grad, gradient)
                torch.testing.assert_close(param.grad.norm(), gradient.norm(), atol=1e-8, rtol=1e-6)
        assert torch.equal(x.grad, old_input_grad)
        previous_norm = torch.stack([g.norm() for g in before.values()]).norm()
        actual_norm = torch.stack([p.grad.norm() for p in before]).norm()
        torch.testing.assert_close(actual_norm, previous_norm, atol=1e-8, rtol=1e-6)
        for layer, old in zip(model.base.layers, old_weight, strict=True):
            assert torch.equal(layer.expert_w2, old)
        if step == 1:
            assert stats['e66_active'] == stats['e66_sampled'] == 0 and stats['e66_warmup'] == 2
        else:
            assert stats['e66_active'] == 2 and stats['e66_matched'] == stats['e66_sampled'] == 1024
            assert stats['e66_agree_n'] > 0 and stats['e66_norm_error'] < 1e-8
        opt.step()


def test_missing_step_eval_and_no_pair_isolation():
    model, opt, x, tokens, common = train_fixture()
    with pytest.raises(AssertionError, match='immediately preceding'):
        with velocity.capture(model, opt, tokens, common, 2, 'shuffle'):
            pass
    model.eval()
    with velocity.capture(model, opt, tokens, common, 1, 'shuffle') as inactive:
        factual(model, x)
    assert not inactive.records and velocity.apply(inactive)['e66_active'] == 0
    assert not hasattr(model, '_e66_previous_write')
    model.train()
    tokens[1::2] = 1
    for step in (1, 2):
        opt.zero_grad(set_to_none=True)
        with velocity.capture(model, opt, tokens, common, step, 'shuffle') as cap:
            loss = factual(model, x).square().mean()
        loss.backward()
        before = [layer.router.weight.grad.clone() for layer in model.base.layers]
        stats = velocity.apply(cap)
        assert stats['e66_active'] == stats['e66_matched'] == 0
        if step == 2:
            assert stats['e66_no_pairs'] == 2 and stats['e66_sampled'] == 1024
        for layer, grad in zip(model.base.layers, before, strict=True):
            assert torch.equal(layer.router.weight.grad, grad)
        opt.step()
