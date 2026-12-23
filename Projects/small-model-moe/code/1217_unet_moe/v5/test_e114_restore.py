import pytest
import torch

import e114_restore as restore


def test_projection_is_per_tensor_and_residual_keeps_unselected_guard_weights():
    native = dict(vo=torch.tensor([1., 2.]), ffn=torch.tensor([2., 1.]), other=torch.tensor([3.]))
    protected = dict(vo=torch.tensor([4., 6.]), ffn=torch.tensor([6., 4.]), other=torch.tensor([9.]))
    s = dict(vo=torch.tensor([1., 0.], dtype=torch.float64), ffn=torch.zeros(2, dtype=torch.float64))
    h = restore.difference(native, protected, native)
    projected, alpha = restore.projection(h, s)
    assert alpha == {'vo': 3., 'ffn': 0.}
    for name, value in s.items():
        assert float(((h[name] - projected[name]) * value).sum()) == 0.
    got = restore.local_state('projection', native, protected, s, s, {}, projected)
    remaining = restore.local_state('residual', native, protected, s, s, {}, projected)
    restore.guard._exact(got, dict(vo=torch.tensor([4., 2.]), ffn=native['ffn'], other=native['other']))
    restore.guard._exact(remaining, dict(vo=torch.tensor([1., 6.]), ffn=protected['ffn'], other=protected['other']))


def test_post_and_direct_use_only_own_selected_tensors():
    native = {name: torch.tensor([1.]) for name in ('v', 'o', 'f', 'other')}
    protected = {name: torch.tensor([5.]) for name in native}
    definitions = dict(VO_FFN=('v', 'o', 'f'), VO=('v', 'o'), FFN=('f',), V=('v',), O=('o',))
    s = {name: torch.tensor([i], dtype=torch.float64) for i, name in enumerate(('v', 'o', 'f'), 1)}
    s0 = {name: value * .5 for name, value in s.items()}
    for condition, group in restore.POST_GROUPS.items():
        got = restore.local_state(condition, native, protected, s, s0, definitions, {})
        expected = {name: value + s[name].float() if name in definitions[group] else value
                    for name, value in native.items()}
        restore.guard._exact(got, expected)
    direct = restore.local_state('direct', native, protected, s, s0, definitions, {})
    restore.guard._exact(direct, {name: value + 10 * s0[name].float() if name in s0 else value
                                  for name, value in native.items()})
    assert native['v'].item() == 1. and protected['v'].item() == 5.
    with pytest.raises(AssertionError):
        restore.local_state('oracle_signed', native, protected, s, s0, definitions, {})


def test_shared_and_signed_oracles_reconstruct_the_two_arm_displacements():
    w = dict(p=torch.tensor([1., 2.]))
    hx = dict(p=torch.tensor([4., 6.], dtype=torch.float64))
    hy = dict(p=torch.tensor([2., -2.], dtype=torch.float64))
    mean = restore.oracle_state('oracle_mean', w, hx, hy)['p'] - w['p']
    mean_y = restore.oracle_state('oracle_mean', w, hy, hx)['p'] - w['p']
    signed_x = restore.oracle_state('oracle_signed', w, hx, hy)['p'] - w['p']
    signed_y = restore.oracle_state('oracle_signed', w, hy, hx)['p'] - w['p']
    restore.guard._exact(mean, mean_y)
    restore.guard._exact(signed_x, -signed_y)
    restore.guard._exact(mean + signed_x, hx['p'].float())
    restore.guard._exact(mean + signed_y, hy['p'].float())
    with pytest.raises(AssertionError):
        restore.oracle_state('post', w, hx, hy)


def test_native_adamw_decay_uses_group_lr_and_ignores_unselected_parameters():
    lr = torch.tensor(restore.start.LR)
    groups = [dict(lr=lr, scale=1., weight_decay=.1, betas=(.9, .95), eps=1e-8),
              dict(lr=lr * .5, scale=.5, weight_decay=0., betas=(.9, .95), eps=1e-8)]
    parameters = dict(v=torch.ones(2, 2), o=torch.ones(2, 2), norm=torch.ones(2))
    layout = (('v', 'o'), ('norm',))
    result = restore.decays(groups, layout, ('v', 'norm'), parameters, {'decay': .1}, 2016)
    assert result == {'v': (1 - float(lr) * .1) ** 2016, 'norm': 1.}
    with pytest.raises(AssertionError):
        restore.decays([dict(groups[0], lr=lr * 2), groups[1]], layout, ('v',), parameters, {'decay': .1}, 2016)


def test_restore_is_bitwise_including_signed_zero_and_preserves_inputs():
    model = torch.nn.Linear(2, 1, bias=False)
    native = {'weight': torch.tensor([[-0., 2.]])}
    protected = {'weight': torch.tensor([[5., 3.]])}
    model.load_state_dict(protected)
    restore.restore_native(model, native)
    restore.guard._exact(model.state_dict(), native)
    assert torch.signbit(model.weight[0, 0])
    assert protected['weight'].tolist() == [[5., 3.]]
