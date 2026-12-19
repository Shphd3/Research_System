from copy import deepcopy

import numpy as np
import pytest
import torch

import qk_online as online
from test_qk_drift import examples
from test_qk_smooth import fork


@torch.no_grad()
def test_shadow_is_causal_through_mix_and_review_even_when_live_is_fixed():
    model, adam = fork()
    before = deepcopy(adam.state_dict())
    shadow = online.Shadow(model)
    assert shadow.step == online.data.WARM and shadow.seconds == []
    assert online.tensor_names('gate_key') == (*online.smooth.ROUTER, 'K')
    assert online.tensor_names('value') == ('V',)
    expected = {name: value.detach().clone() for name, value in shadow.live.items() if name in shadow.tensors}
    for name, value in shadow.tensors.items():
        online.replay.same(value, expected[name])
        assert value.dtype == torch.float32 and not value.requires_grad
        assert value.data_ptr() != shadow.live[name].data_ptr()
    for step in (*online.replay.MIX_STEPS, *online.replay.REVIEW_STEPS):
        if step in (online.data.WARM + 1, online.qr.JOINT, online.qr.JOINT + 1, online.data.STEPS):
            for name in expected:
                shadow.live[name].add_(4.)
                online.replay.same(shadow.tensors[name], expected[name])
        live = online.qr.weights_hash(model)
        shadow.advance(step)
        for name, value in expected.items():
            value.lerp_(shadow.live[name], .1)
            online.replay.same(shadow.tensors[name], value)
        assert online.qr.weights_hash(model) == live
    assert len(shadow.seconds) == online.data.MIX + online.data.REVIEW
    online.replay.same(adam.state_dict(), before)
    for policy in online.POLICIES:
        names = online.tensor_names(policy)
        entries = sum(expected[name].numel() for name in names)
        budget = shadow.budget(policy)
        assert (budget['ema_tensors'], budget['ema_entries'], budget['shadow_bytes']) == (len(names), entries, 4 * entries)
        assert budget['ema_updates'] == (len(shadow.seconds) if names else 0)
    with pytest.raises(AssertionError):
        shadow.advance(online.data.STEPS)


def test_scratch_overlay_preserves_live_trajectory_and_unedited_predictions():
    model, adam = fork()
    control, control_adam = deepcopy(model), deepcopy(adam)
    scratch = deepcopy(model)
    shadow = online.Shadow(model)
    probe_mac = online.ar.forward_mac(model, 'probability', diagnostic=False)
    history = online.fb.RecentFeedback('recent', 'cpu', probe_mac)
    control_history = deepcopy(history)
    rates = dict(lr_q=(0., .08, .08, .08), lr_c=.036, lr_v=.004)
    x, y = examples(), torch.tensor([0, 1, 2, 3])
    for step in range(online.data.WARM + 1, online.data.WARM + 3):
        train = x.unsqueeze(0).expand(step, -1, -1), y.unsqueeze(0).expand(step, -1)
        row, _, _ = online.replay.update(model, adam, history, train, step, rates)
        shadow.advance(step)
        for policy in reversed(online.POLICIES):
            shadow.deploy(scratch, model, policy)
            names = online.tensor_names(policy)
            for name, tensor in scratch.state_dict().items():
                want = shadow.tensors[name] if name in names else model.state_dict()[name]
                online.replay.same(tensor, want)
        with torch.no_grad():
            for read in online.READS:
                online.replay.same(online.ar.agg.predict(scratch, x, read, 'k'), online.ar.agg.predict(model, x, read, 'k'))
        unchanged, _, _ = online.replay.update(control, control_adam, control_history, train, step, rates)
        assert row == unchanged
        online.replay.same(model.state_dict(), control.state_dict())
        online.replay.same(adam.state_dict(), control_adam.state_dict())
        online.replay.same(history.recent_bits, control_history.recent_bits)
        online.replay.same(history.exposures, control_history.exposures)


def test_accounting_charges_inclusive_groups_and_original_supervision():
    model, _ = fork()
    shadow = online.Shadow(model)
    shadow.init_seconds = dict(router=1., key=2., value=4.)
    shadow.seconds = [dict(router=2., key=3., value=11.), dict(router=5., key=7., value=13.),
                      dict(router=9., key=10., value=17.)]
    trace = [dict(replay_seconds=seconds, probed=i, recoverable=int(i > 0), extra_forward_mac=i * 100)
             for i, seconds in enumerate((10., 20., 30.))]
    ledger = online.costs('gate_key', 2, 3, 500, 100., (7, 80, 120, 5.), np.array([11., 22., 33.]), trace, shadow)
    assert ledger['router_ema_seconds_at_k'] == 8. and ledger['key_ema_seconds_at_k'] == 12.
    assert ledger['value_ema_seconds_at_k'] == 0. and ledger['ema_seconds_full'] == 39.
    assert ledger['seconds_at_k'] == 155. and ledger['archive_seconds_at_k'] == 138.
    assert ledger['seconds_full'] == 204.
    assert ledger['probes_at_k'] == 1 and ledger['credits_full'] == 2
    assert ledger['total_supervision_events_at_k'] == (online.data.WARM + 2) * online.data.BATCH + 8
    assert ledger['forward_mac_at_k'] == 500 + 80 + 2 * online.data.BATCH * 3 + 100
    assert ledger['forward_mac_full'] == 500 + 80 + 3 * online.data.BATCH * 3 + 300
    native = online.costs('unedited', 2, 3, 500, 100., (7, 80, 120, 5.), np.array([11., 22., 33.]), trace, shadow)
    assert native['seconds_at_k'] == 135. and native['shadow_bytes'] == 0
    assert native['forward_mac_full'] == ledger['forward_mac_full']
