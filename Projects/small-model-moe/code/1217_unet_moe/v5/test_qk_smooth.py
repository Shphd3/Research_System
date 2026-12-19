from copy import deepcopy
from hashlib import sha256

import torch

import qk_smooth as smooth


def fork():
    warm = smooth.qr.core.Head(32, 32, dtype=torch.float32, device='cpu')
    return smooth.ar.agg.fork(warm, 19, parts='k')


def digest(*arrays):
    return sha256(b''.join(value.tobytes() for value in arrays)).hexdigest()


@torch.no_grad()
def test_windows_lag_and_head_only():
    model, adam = fork()
    params = smooth.router_parameters(model)
    state = deepcopy(adam.state_dict())
    clock = smooth.Smoothing()
    for step in range(1, 386):
        for i, value in enumerate(params.values()):
            value.fill_(step + i / 8)
        fingerprint = smooth.qr.weights_hash(model)
        clock.observe(model, step)
        assert smooth.qr.weights_hash(model) == fingerprint
    plans, audit = clock.finalize(model)
    assert smooth.qr.weights_hash(model) == fingerprint
    smooth.replay.same(adam.state_dict(), state)
    assert plans['unedited'] == {}
    assert tuple(plans['mean_head']) == smooth.HEAD
    for policy, expected in dict(mean_all=240.5, mean_head=240.5, last96=336.5, lag48=337.).items():
        first, last, names = smooth.WINDOWS[policy]
        assert tuple(plans[policy]) == names
        assert [step for step, _ in clock.seconds[policy]] == list(range(first, last + 1))
        assert clock.seconds_through(policy, first - 1) == 0.
        assert clock.seconds_through(policy, first) == clock.seconds[policy][0][1]
        width = sum(params[name].numel() for name in names)
        assert audit[policy]['buffer_bytes'] == width * (4 if policy == 'lag48' else 8)
        assert audit[policy]['scalar_additions'] == (0 if policy == 'lag48' else width * (last - first + 1))
        for name, value in plans[policy].items():
            assert value.dtype == params[name].dtype == torch.float32
            assert value.eq(expected + smooth.ROUTER.index(name) / 8).all()
    before = deepcopy(model.state_dict())
    smooth.install(model, plans['mean_head'])
    for name, value in model.state_dict().items():
        smooth.replay.same(value, plans['mean_head'][name] if name in smooth.HEAD else before[name])


@torch.no_grad()
def test_fp64_accumulation_and_native_hash_when_snapshots_agree():
    model, _ = fork()
    before = smooth.qr.weights_hash(model)
    router = smooth.router_snapshot(model)
    clock = smooth.Smoothing()
    for step in range(97, 385):
        clock.observe(model, step)
    plans, _ = clock.finalize(model)
    for plan in plans.values():
        arm = deepcopy(model)
        smooth.install(arm, plan)
        assert smooth.qr.weights_hash(arm) == before
        assert smooth.tensor_hash(digest, smooth.router_snapshot(arm)) == smooth.tensor_hash(digest, router)
    clock = smooth.Smoothing()
    for step in range(97, 385):
        model.A.fill_(1e8 if step == 97 else -1e8 if step == 384 else 1.)
        clock.observe(model, step)
    plans, _ = clock.finalize(model)
    expected = torch.full_like(model.A, 286 / 288)
    smooth.replay.same(plans['mean_all']['A'], expected)


def test_route_changes_keep_seen_and_unsupported_separate():
    before = torch.tensor([0, 0, 1, 2])
    after = torch.tensor([1, 0, 1, 3])
    seen = torch.tensor([True, True, False, False])
    assert smooth.route_audit(before, after, seen) == dict(before_counts=[2, 1, 1, 0],
        after_counts=[1, 2, 0, 1], changed_seen=1, changed_unsupported=1, changed_ids=[0, 3])
