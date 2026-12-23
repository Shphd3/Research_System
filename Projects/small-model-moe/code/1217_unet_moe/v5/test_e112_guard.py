from copy import deepcopy

import pytest
import torch

import e112_guard as guard
from per_layer import PerLayer


def fixture():
    torch.manual_seed(112)
    model = PerLayer(vocab=8, dim=4, heads=1, span=3, experts=3, hidden=4, depth=6,
                     balance='aux', rotary=True)
    params = dict(model.named_parameters())
    opt = torch.optim.AdamW([
        dict(params=[p for p in params.values() if p.ndim >= 2], weight_decay=.25, scale=1.),
        dict(params=[p for p in params.values() if p.ndim < 2], weight_decay=0., scale=.5),
    ], lr=torch.tensor(.02), betas=(.9, .95), foreach=False)
    for group in opt.param_groups:
        group['lr'] = torch.tensor(.02) * group['scale']
    clock = guard.start.checkpoint_clock(origin_step=512, arm='X', review_steps=1, active_count=256)
    update(model, opt)
    opt.zero_grad(set_to_none=True)
    for slot in opt.state.values():
        slot['step'].fill_(clock['step'])
    checkpoint = dict(clock, sha256='checkpoint')
    values = {name: torch.linspace(-.023, .017, p.numel()).reshape(p.shape) for name, p in params.items()}
    increment = dict(arm='X', kind='D', checkpoint_sha256=checkpoint['sha256'], sha256='residue', values=values)
    return model, opt, checkpoint, increment


def update(model, opt):
    for p in model.parameters():
        p.grad = torch.linspace(-.2, .3, p.numel()).reshape_as(p)
    opt.step()


def make_guard(model, opt, checkpoint, increment, *, group='all', policy='protect'):
    return guard.Guard(model, opt, arm='X', checkpoint=checkpoint, group=group, policy=policy,
                       increment=increment, lr=.02)


def test_shared_gradients_match_adamw_including_decay_and_restore():
    model, opt, checkpoint, increment = fixture()
    control, control_opt = deepcopy((model, opt))
    x = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = model(x)
    native = deepcopy(model.state_dict())
    moments = deepcopy(opt.state_dict())
    rng = torch.get_rng_state().clone()
    split = make_guard(model, opt, checkpoint, increment)
    guard._exact(opt.state_dict(), moments)
    guard._exact(torch.get_rng_state(), rng)
    assert split.audit_initial(x, expected, bf16=False)['exact']
    with split.effective(0):
        guard._exact(model.state_dict(), native)
    for h in range(1, 6):
        update(model, opt)
        update(control, control_opt)
        shared = deepcopy(model.state_dict())
        with split.effective(h) as work:
            assert work is model and not torch.is_grad_enabled()
            for name, value in work.state_dict().items():
                torch.testing.assert_close(value, control.state_dict()[name], atol=5e-7, rtol=0)
        guard._exact(shared, model.state_dict())
        guard._exact(control_opt.state_dict(), opt.state_dict())
    assert split.metrics()['extra_bytes'] > 0
    assert split.metrics()['removed_norm'] > 0


def test_random_shares_column_signs_and_leaves_other_groups_untouched():
    model, opt, checkpoint, increment = fixture()
    groups = guard.group_definitions(model)
    assert groups['VO_FFN'] == groups['VO'] + groups['FFN']
    assert len(groups['VO_FFN']) == 24
    native = deepcopy(model.state_dict())
    split = make_guard(model, opt, checkpoint, increment, group='VO_FFN', policy='random')
    saved = split.state_dict(0)
    assert set(saved['entries']) == set(groups['VO_FFN'])
    for name, entry in saved['entries'].items():
        delta = increment['values'][name]
        signs = guard.keep._signs(name, delta, split.seed).float()
        guard._exact(entry['delta'], delta * signs)
        torch.testing.assert_close(entry['delta'].norm(), delta.norm())
    for name in set(native) - set(saved['entries']):
        guard._exact(model.state_dict()[name], native[name])
    assert split.metrics()['random_norm'] == split.metrics()['applied_norm']


def test_native_and_empty_leave_base_unchanged():
    model, opt, checkpoint, increment = fixture()
    native = deepcopy(model.state_dict())
    split = make_guard(model, opt, checkpoint, None, policy='native')
    with split.effective(0):
        guard._exact(model.state_dict(), native)
    assert split.metrics()['extra_bytes'] == 0
    empty = make_guard(model, opt, checkpoint, increment, group='empty')
    assert empty.metrics()['elements'] == 0
    guard._exact(model.state_dict(), native)


def test_resume_checks_base_clock_and_arm_and_restores_after_exception():
    model, opt, checkpoint, increment = fixture()
    split = make_guard(model, opt, checkpoint, increment, group='FFN')
    update(model, opt)
    base = deepcopy(model.state_dict())
    with pytest.raises(RuntimeError, match='probe'):
        with split.effective(1):
            with pytest.raises(AssertionError, match='nested'):
                with split.effective(1):
                    pass
            raise RuntimeError('probe')
    guard._exact(model.state_dict(), base)
    saved = split.state_dict(1)
    resumed, resumed_opt = deepcopy((model, opt))
    reloaded = guard.Guard.from_state_dict(resumed, resumed_opt, saved, arm='X', checkpoint=checkpoint)
    with split.effective(1), reloaded.effective(1):
        guard._exact(model.state_dict(), resumed.state_dict())
    guard._exact(resumed.state_dict(), base)
    with pytest.raises(AssertionError, match='clock'):
        with reloaded.effective(0):
            pass
    with pytest.raises(AssertionError):
        guard.Guard.from_state_dict(resumed, resumed_opt, dict(saved, arm='Y'), arm='X', checkpoint=checkpoint)
    with torch.no_grad():
        resumed.lm_head.weight.add_(1.)
    with pytest.raises(AssertionError):
        guard.Guard.from_state_dict(resumed, resumed_opt, saved, arm='X', checkpoint=checkpoint)
    opt.param_groups[0]['lr'].fill_(.01)
    with pytest.raises(AssertionError, match='learning rate'):
        split.state_dict(1)


def test_direct_requires_d0_and_rejects_nonfinite_without_partial_split():
    model, opt, checkpoint, increment = fixture()
    native = deepcopy(model.state_dict())
    with pytest.raises(AssertionError):
        make_guard(model, opt, checkpoint, increment, policy='direct')
    with pytest.raises(AssertionError):
        make_guard(model, opt, checkpoint, dict(increment, arm='Y'))
    with pytest.raises(AssertionError):
        make_guard(model, opt, checkpoint, increment, policy='other')
    with pytest.raises(KeyError):
        make_guard(model, opt, checkpoint, dict(increment, values={}))
    bad = deepcopy(increment)
    bad['values']['final_norm.weight'].fill_(float('inf'))
    with pytest.raises(AssertionError, match='Nonfinite'):
        make_guard(model, opt, checkpoint, bad)
    guard._exact(model.state_dict(), native)
    split = make_guard(model, opt, checkpoint, dict(increment, kind='D0'), policy='direct')
    with split.effective(0):
        guard._exact(model.state_dict(), native)


def test_zero_step_repairs_cancellation_and_signed_zero():
    model, opt, checkpoint, increment = fixture()
    with torch.no_grad():
        model.lm_head.weight[0, :2] = torch.tensor([.1, -0.])
    increment['values']['lm_head.weight'][0, :2] = torch.tensor([1e20, 0.])
    native = deepcopy(model.state_dict())
    split = make_guard(model, opt, checkpoint, increment, group='lm_head')
    assert split.metrics()['initial_correction_elements'] >= 2
    with split.effective(0):
        guard._exact(model.state_dict(), native)


def test_optimizer_compatibility_is_restricted_to_one_literal_true_key():
    model, opt, _, _ = fixture()
    old = deepcopy(opt.state_dict())
    for group in old['param_groups']:
        group.pop(guard.ADAMW_KEY, None)
    unchanged = deepcopy(old)
    assert guard.check_optimizer_reload(opt, deepcopy(old), old) == []
    new = deepcopy(old)
    new['param_groups'][0][guard.ADAMW_KEY] = True
    assert guard.check_optimizer_reload(opt, new, old) == [dict(group=0, key=guard.ADAMW_KEY, value=True)]
    guard._exact(old, unchanged)
    sgd = torch.optim.SGD(model.parameters(), lr=.02)
    with pytest.raises(AssertionError):
        guard.check_optimizer_reload(sgd, new, old)
    for key, value in ((guard.ADAMW_KEY, 1), (guard.ADAMW_KEY, False), ('other_flag', True), ('weight_decay', .5)):
        altered = deepcopy(old)
        altered['param_groups'][0][key] = value
        with pytest.raises(AssertionError):
            guard.check_optimizer_reload(opt, altered, old)
    removed = deepcopy(old)
    del removed['param_groups'][0]['eps']
    with pytest.raises(AssertionError):
        guard.check_optimizer_reload(opt, removed, old)
    modified_state = deepcopy(new)
    first_slot = next(iter(modified_state['state'].values()))
    first_slot['exp_avg'].add_(.01)
    with pytest.raises(AssertionError):
        guard.check_optimizer_reload(opt, modified_state, old)


def test_lock_command_matches_provenance():
    settings = dict(parent='e110p', pilot=True,
                    command=['python', 'v5/e112_lock.py', 'lockp', '--parent', 'e110p', '--pilot'])
    guard._check_command(settings, 'lockp')
    with pytest.raises(AssertionError):
        guard._check_command(settings, 'different')
    with pytest.raises(AssertionError):
        guard._check_command(dict(settings, pilot=False), 'lockp')
