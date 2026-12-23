import math
from pathlib import Path

import pytest
import torch

import e160_credit as credit
from test_e113_pulse import panel
from test_e145_stage import CFG, X, Y, exact
from test_e158_retain import fixture


retain, read, u, e99 = credit.retain, credit.read, credit.u, credit.e99


def test_straight_read_values_and_gate_gradient_match_e149():
    x = torch.tensor([[.2, -.3, .4, .1]], dtype=torch.float64, requires_grad=True)
    z = torch.tensor([[1., -2., 3., 4.]], dtype=x.dtype, requires_grad=True)
    gate = torch.linspace(-.3, .4, 10, dtype=x.dtype).reshape(2, 5).requires_grad_()
    native = read.read_correction(x, z, z, gate, mode='output', strength=1.)
    actual = credit.straight_output(x, z, gate, 1.)
    exact(actual, native)
    dx, dz, dg = torch.autograd.grad(actual.sum(), (x, z, gate), allow_unused=True)
    native_z, native_gate = torch.autograd.grad(native.sum(), (z, gate))
    assert dx is None
    exact(dz, torch.ones_like(z))
    assert not torch.equal(native_z, dz)
    exact(dg, native_gate)
    assert dg.count_nonzero() > 0


def test_fixed_clip_can_exceed_unit_norm_and_audits_other():
    model = torch.nn.Module()
    model.depth = 0
    model.lm_head = torch.nn.Linear(2, 1, bias=False)
    model.extra = torch.nn.Parameter(torch.empty(1))
    original = torch.nn.utils.clip_grad_norm_

    def native(model, opt, batch, arm):
        model.lm_head.weight.grad = torch.tensor([[3., 4.]])
        model.extra.grad = torch.tensor([12.])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True, error_if_nonfinite=True)
        return dict(grad_norm=norm.item(), clip_factor=1. / (norm.item() + 1.e-6))

    record = credit.pulse_update(native, 'scale', {'X': .25})(model, None, None, 'X')
    assert torch.nn.utils.clip_grad_norm_ is original
    assert record['grad_norm'] == 13. and record['clip_factor'] == .25
    assert record['fixed_clip_factor_applied'] and record['post_clip_grad_norm'] == 3.25
    assert record['unclipped_grad_sq_total'] == 169.
    assert record['unclipped_grad_sq_by_group']['head'] == 25.
    assert record['unclipped_grad_sq_by_group']['other'] == 144.
    assert record['other_parameter_names'] == ['extra']
    exact(model.lm_head.weight.grad, torch.tensor([[.75, 1.]]))
    exact(model.extra.grad, torch.tensor([3.]))


@pytest.mark.parametrize('mode', credit.MODES)
def test_pulse_policy_and_original_review(mode, monkeypatch):
    data = panel()
    monkeypatch.setattr(retain.start, 'SLOTS', len(data['y']))
    batch = retain.pulse.pulse_batch(data)
    reference = {'X': .25, 'Y': .3}
    native_read, native_clip = read.read_correction, torch.nn.utils.clip_grad_norm_
    apply = credit.pulse_update(retain.apply_pulse, mode, reference)
    rate = torch.tensor(retain.LR)
    for arm in ('Y', 'skip'):
        model, opt, gates = fixture('e149o')
        baseline, base_opt, _ = fixture('e149o')
        with torch.no_grad():
            for left, right in zip(gates, base_opt.param_groups[-1]['params'], strict=True):
                left.fill_(.1)
                right.copy_(left)
        native = retain.apply_pulse(baseline, base_opt, batch, arm)
        record = apply(model, opt, batch, arm)
        assert read.read_correction is native_read and torch.nn.utils.clip_grad_norm_ is native_clip
        assert all(record[key] == native[key] for key in ('ce', 'ce_xy', 'aux', 'count', 'active_count'))
        exact(record['loads'], native['loads'])
        fixed = arm == 'Y' and mode in ('scale', 'joint')
        straight = arm == 'Y' and mode in ('straight', 'joint')
        assert record['fixed_clip_factor_applied'] is fixed
        assert record['straight_read_gradient_applied'] is straight
        if fixed:
            assert record['clip_factor'] == reference[arm]
        else:
            assert record['clip_factor'] == min(1., 1. / (record['grad_norm'] + 1.e-6))
        assert record['post_clip_grad_norm'] == pytest.approx(record['grad_norm'] * record['clip_factor'])
        assert math.fsum(record['unclipped_grad_sq_by_group'].values()) == record['unclipped_grad_sq_total']
        assert not record['other_parameter_names']
        assert all(record['unclipped_grad_sq_by_group'][name] > 0 for name in ('gate', 'QK', 'V', 'O', 'FFN'))
        if straight:
            assert record['grad_norm'] != native['grad_norm']
        if not fixed and not straight:
            e99.exact_tree(model.state_dict(), baseline.state_dict())
            e99.exact_tree(opt.state_dict(), base_opt.state_dict())
        for net, optimizer in ((model, opt), (baseline, base_opt)):
            retain.review_iteration('e149o')(CFG, net, optimizer, X, Y, rate)
            retain._check_optimizer(net, optimizer, retain.ORIGIN + 2, len(gates))
        if not fixed and not straight:
            e99.exact_tree(model.state_dict(), baseline.state_dict())
            e99.exact_tree(opt.state_dict(), base_opt.state_dict())


def test_patch_restored_on_failed_pulse():
    read_fn, clip_fn = read.read_correction, torch.nn.utils.clip_grad_norm_

    def fail(*_):
        assert read.read_correction is not read_fn
        assert torch.nn.utils.clip_grad_norm_ is not clip_fn
        raise RuntimeError('pulse failed')

    with pytest.raises(RuntimeError, match='pulse failed'):
        credit.pulse_update(fail, 'joint', {'X': .25})(None, None, None, 'X')
    assert (read.read_correction, torch.nn.utils.clip_grad_norm_) == (read_fn, clip_fn)


@pytest.fixture
def references(tmp_path, monkeypatch):
    monkeypatch.setattr(u, 'ROOT', tmp_path)
    home = tmp_path / 'analysis'
    panel_ref = dict(path=str(home / 'e120'), manifest_sha256='panel', files={})
    origin = dict(path=str(home / 'e149o'), manifest_sha256='origin', files={'final.pt': 'parent-sha'})
    certs = []
    for key in ('a', 'b'):
        path = tmp_path / f'{key}.json'
        u.save(path, dict(name=key))
        certs.append(dict(path=str(path), sha256=u.sha(path)))
    for tag, parent in credit.REFERENCES.items():
        root = home / tag
        settings = dict(parent=parent, origin_step=retain.ORIGIN, pairs='e120', pilot=False,
                        arms=retain.ARMS, lr=retain.LR, lb=retain.LB, head_beta=retain.HEAD_BETA,
                        pulse_micro=retain.start.MICRO, fixed_last_group_indices=[0],
                        origin_checkpoint=dict(path=str(home / parent / 'final.pt'), sha256='parent-sha'))
        finish = dict(arms={arm: dict(pulse='pulse.json') for arm in retain.ARMS})
        for i, arm in enumerate(retain.ARMS):
            folder = root / arm
            folder.mkdir(parents=True)
            factor = (.25 if tag == 'e158n' else .125) * (i + 1)
            u.save(folder / 'pulse.json', dict(arm=arm, count=retain.start.SLOTS, lr=retain.LR,
                   active_count=retain.clock(arm, 0)['pulse_active'], clip_factor=factor))
        u.seal(root, dict(kind=retain.KIND, settings=settings, finish=finish,
                          sources=dict(panel=panel_ref), certificates=certs))
    return home, panel_ref, origin, tuple(certs)


def test_run_keeps_certificate_checks_and_seals_reference_provenance(references, monkeypatch):
    home, panel_ref, origin, certs = references
    sources = dict(panel=panel_ref, continuation_parent=origin)
    monkeypatch.setattr(retain, 'open_inputs', lambda *_: (None, None, None, None, [0], sources, certs))

    def snapshot(out):
        (out / 'src').mkdir()
        return {}

    monkeypatch.setattr(retain, 'snapshot_code', snapshot)

    def run(tag, *, parent, pilot):
        assert parent == 'e149o' and pilot
        *_, bindings, certificates = retain.open_inputs(parent, 4)
        assert certificates is certs
        for name in credit.REFERENCES:
            e99.check_binding(bindings[name])
        for cert in certificates:
            assert u.sha(Path(cert['path'])) == cert['sha256']
        out = home / tag
        out.mkdir()
        code = retain.snapshot_code(out)
        u.seal(out, dict(kind=retain.KIND + '_pilot', settings=dict(parent=parent),
                         sources=bindings, certificates=certificates, code=code))
        return out

    monkeypatch.setattr(retain, 'run', run)
    original = retain.open_inputs, retain.snapshot_code, retain.apply_pulse, u.seal
    out = credit.run('trial', mode='joint', pilot=True)
    manifest = u.read(out / 'manifest.json')
    assert manifest['kind'] == credit.KIND + '_pilot' and manifest['credit']['mode'] == 'joint'
    assert manifest['credit']['reference_clip_factors']['e158n']['Y'] == .5
    assert manifest['credit']['reference_clip_factors']['e158o']['Y'] == .25
    assert manifest['credit']['reference_bindings']['e158n'] == manifest['sources']['e158n']
    assert manifest['certificates'] == list(certs)
    assert set(manifest['files']) == {'src/e160_credit.py', 'src/test_e160_credit.py'}
    u.check_files(out, manifest['files'])
    assert (retain.open_inputs, retain.snapshot_code, retain.apply_pulse, u.seal) == original

    u.save(Path(certs[1]['path']), dict(name='changed'))
    with pytest.raises(AssertionError):
        credit.run('bad_cert', mode='base', pilot=True)
    assert (retain.open_inputs, retain.snapshot_code, retain.apply_pulse, u.seal) == original


def test_reference_pulse_hash_mismatch_fails(references):
    home, *_ = references
    path = home / 'e158n' / 'Y' / 'pulse.json'
    u.save(path, dict(u.read(path), clip_factor=.75))
    with pytest.raises(AssertionError):
        credit.open_references(home)
