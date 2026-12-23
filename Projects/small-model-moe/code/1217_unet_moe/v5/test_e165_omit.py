from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e165_omit as omit
from test_e113_pulse import panel
from test_e145_stage import CFG, X, exact, make_model
from test_e158_retain import fixture


retain, engine, e99, u = omit.retain, omit.engine, omit.e99, omit.u


def test_disjoint_sites_cover_all_non_norm_parameters():
    model, _, _ = fixture(omit.PARENT)
    suffixes = dict(qk=('attn.q_proj.weight', 'attn.k_proj.weight'), v=('attn.v_proj.weight',),
                    o=('attn.o_proj.weight',), ffn=('expert_w1', 'expert_w2'),
                    router=('router.weight',), gate=('e149_gate',))
    named = dict(model.named_parameters())
    seen = set()
    for site, expected in suffixes.items():
        names = set(omit.parameter_names(model, site))
        assert names == {f'layers.{i}.{suffix}' for i in range(6) for suffix in expected}
        assert seen.isdisjoint(names)
        seen.update(names)
    assert omit.parameter_names(model, 'embedding') == ('tok_emb.weight',)
    assert omit.parameter_names(model, 'head') == ('lm_head.weight',)
    seen.update(('tok_emb.weight', 'lm_head.weight'))
    assert set(named) - seen == {'final_norm.weight', *(f'layers.{i}.norm{j}.weight'
                                                        for i in range(6) for j in (1, 2))}
    assert omit.parameter_names(model, 'all') == tuple(named)
    assert omit.parameter_names(model, 'none') == ()


@pytest.mark.parametrize('site', ['none', 'all', 'qk', 'head', 'gate'])
def test_replacement_preserves_factual_complement_and_parameter_identity(monkeypatch, site):
    data = panel()
    monkeypatch.setattr(retain.start, 'SLOTS', len(data['y']))
    batch = retain.pulse.pulse_batch(data)
    model, opt, _ = fixture(omit.PARENT)
    other, other_opt, _ = fixture(omit.PARENT)
    start = model.lm_head.weight.detach().clone()
    retain.apply_pulse(model, opt, batch, 'X')
    skip = retain.apply_pulse(other, other_opt, batch, 'skip')
    assert skip['ce'] == 0. and not torch.equal(other.lm_head.weight, start)
    factual = dict(model.named_parameters())
    reference = dict(other.named_parameters())
    before = {name: (p.detach().clone(), {key: t.clone() for key, t in opt.state[p].items()})
              for name, p in factual.items()}
    names = omit.parameter_names(model, site)
    cached = {name: (reference[name].detach(), other_opt.state[reference[name]]) for name in names}
    receipt = omit.replace_endpoint(model, opt, names, cached)
    assert set(receipt['parameter_names']) == set(names)
    assert receipt['parameter_elements'] == sum(factual[name].numel() for name in names)
    assert receipt['distance_to_skip_after_l2'] == 0.
    expected_sq = sum((before[name][0].double() - reference[name].double()).square().sum().item()
                      for name in names)
    assert receipt['replacement_l2'] == pytest.approx(expected_sq ** .5)
    if site in ('all', 'head'):
        assert expected_sq > 0.
    for name, p in factual.items():
        assert model.get_parameter(name) is p
        weight, state = cached[name] if name in names else before[name]
        exact(p, weight)
        e99.exact_tree(opt.state[p], state)
        assert opt.state[p]['step'].item() == retain.ORIGIN + 1 - (retain.base.START if name.endswith('e149_gate') else 0)
    if site == 'all':
        e99.exact_tree(model.state_dict(), other.state_dict())
        e99.exact_tree(opt.state_dict(), other_opt.state_dict())


def test_copies_the_reference_clock_in_place():
    model, opt, _ = fixture(omit.PARENT)
    p = model.lm_head.weight
    slot = opt.state[p]
    old_step = slot['step']
    source = dict(step=torch.tensor(43.), exp_avg=torch.full_like(p, .25), exp_avg_sq=torch.full_like(p, .75))
    receipt = omit.replace_endpoint(model, opt, ('lm_head.weight',), {'lm_head.weight': (p.detach().clone(), source)})
    assert slot['step'] is old_step
    assert receipt['adamw']['clocks']['lm_head.weight'] == dict(before=retain.ORIGIN, skip=43, after=43)
    e99.exact_tree(slot, source)


def test_donor_measures_all_512_rows_without_changing_weights_gradients_or_rng():
    class Donor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(3, 3, bias=False)

        def forward(self, x, *, last):
            assert last and not self.training and not torch.is_grad_enabled()
            torch.rand(())
            return dict(logits=self.lm_head(F.one_hot(x[:, -1], num_classes=3).float()))

    model = Donor()
    weight = model.lm_head.weight
    weight.grad = torch.ones_like(weight)
    original, grad = weight.detach().clone(), weight.grad
    x = np.arange(1024, dtype=np.int64).reshape(512, 2) % 3
    y = np.repeat(np.arange(256, dtype=np.int64) % 3, 2)
    mask = np.eye(2, dtype=bool)[np.arange(512) % 2]
    batch = dict(x=x, y=y, arm_mask=mask)
    expected = F.cross_entropy(original.T[torch.from_numpy(x[:, -1])], torch.from_numpy(y), reduction='none')
    rng = torch.get_rng_state()
    actual = omit.donor_nll(model, batch)
    assert model.training and weight.grad is grad and actual.shape == (512,) and actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected.numpy(), rtol=1.e-6)
    exact(weight, original)
    exact(grad, torch.ones_like(weight))
    exact(torch.get_rng_state(), rng)


@pytest.mark.parametrize('site', ['none', 'all', 'qk'])
def test_wrapped_run_replays_once_and_checks_actual_reload(tmp_path, monkeypatch, site):
    data = panel()
    monkeypatch.setattr(retain.start, 'SLOTS', len(data['y']))
    monkeypatch.setattr(engine, 'make_model', make_model)
    batch = retain.pulse.pulse_batch(data)
    spec = retain.parent_spec(omit.PARENT)
    cfg = dict(CFG, arch=dict(CFG['arch'], e145=spec['e145']))
    calls = []
    native_apply = retain.apply_pulse

    def apply(model, opt, batch, arm):
        calls.append(arm)
        return native_apply(model, opt, batch, arm)

    def parent_loader(path, *, sha256):
        assert path == tmp_path / 'parent.pt' and sha256 == 'sealed-parent'
        model, opt, _ = fixture(omit.PARENT)
        torch.rand(7)
        return model, opt, dict(step=retain.ORIGIN, fork_config=spec)

    def arm(folder, name, model, opt, cfg, settings, panel, groups, batch, bundle):
        folder.mkdir()
        rng = torch.get_rng_state()
        written = retain.apply_pulse(model, opt, batch, name)
        exact(torch.get_rng_state(), rng)
        written['loads'] = written['loads'].tolist()
        written['update_wall_seconds'] = 123.
        u.save(folder / 'pulse.json', written)
        assert settings['site'] == site
        progress = retain.clock(name, 4)
        for param, slot in opt.state.items():
            slot['step'].add_(4)
        weights, optimizer, state = retain.stage._snapshot(model, opt)
        path = folder / 'final.pt'
        torch.save(dict(model=weights, optimizer=optimizer, rng=state, config=cfg, settings=settings,
                        fork_config=spec, arm=name, fingerprint=engine.fingerprint(model),
                        coordinate=retain.COORDINATE, data_cursor=4, **progress), path)
        restored, restored_opt, saved = omit.load_checkpoint(path, sha256=u.sha(path))
        assert saved['settings']['omit_protocol']['recipient_arms'] == ['X', 'Y']
        e99.exact_tree(model(X), restored(X))
        e99.exact_tree(opt.state_dict(), restored_opt.state_dict())

    def snapshot(out):
        (out / 'src').mkdir()
        return {}

    def run(tag, *, parent, pilot):
        assert parent == omit.PARENT and pilot
        out = tmp_path / tag
        out.mkdir()
        code = retain.snapshot_code(out)
        settings = dict(parent=parent, pilot=pilot,
                        origin_checkpoint=dict(path=str(tmp_path / 'parent.pt'), sha256='sealed-parent'))
        for name in retain.ARMS:
            model, opt, _ = fixture(parent)
            retain.train_arm(out / name, name, model, opt, cfg, settings, data, None, batch, None)
        u.seal(out, dict(kind=retain.KIND + '_pilot', settings=settings, code=code))
        return out

    monkeypatch.setattr(retain.read, 'load_checkpoint', parent_loader)
    monkeypatch.setattr(retain, 'train_arm', arm)
    monkeypatch.setattr(retain, 'apply_pulse', apply)
    monkeypatch.setattr(retain, 'snapshot_code', snapshot)
    monkeypatch.setattr(retain, 'run', run)
    original = retain.train_arm, retain.apply_pulse, retain.snapshot_code, retain.KIND, u.save
    out = omit.run('test', site=site, pilot=True)
    assert (retain.train_arm, retain.apply_pulse, retain.snapshot_code, retain.KIND, u.save) == original
    assert calls == ['skip', 'X', 'Y', 'skip']
    manifest = u.read(out / 'manifest.json')
    assert manifest['kind'] == omit.KIND + '_pilot' and manifest['settings'] == u.read(out / 'settings.json')
    assert {Path(name).name for name in manifest['code']} == {'e165_omit.py', 'test_e165_omit.py'}
    u.check_files(out, manifest['files'])
    records = {name: u.read(out / name / 'pulse.json') for name in retain.ARMS}
    skip = records['skip']['omit']
    assert records['skip']['ce'] == 0. and skip['parameter_names'] == []
    assert skip['factual_fingerprint'] == skip['endpoint_fingerprint'] == skip['skip_fingerprint']
    for name, record in records.items():
        detail = record['omit']
        assert record['arm'] == name and record['count'] == len(data['y'])
        assert detail['skip_fingerprint'] == skip['skip_fingerprint']
        assert detail['pulse_wrapper_wall_seconds'] == 123. and record['update_wall_seconds'] > 0.
        assert (detail['extra_wall_seconds']['skip_replay'] > 0.) == (name == 'X')
        if site == 'all':
            assert detail['endpoint_fingerprint'] == skip['endpoint_fingerprint']
        if site == 'none':
            assert detail['endpoint_fingerprint'] == detail['factual_fingerprint']
        assert detail['donor']['sha256'] == manifest['files'][f'{name}/donor.npz']
        with np.load(out / name / 'donor.npz', allow_pickle=False) as donor, \
                np.load(out / 'skip' / 'donor.npz', allow_pickle=False) as baseline:
            assert set(donor.files) == {'y', 'arm_mask', 'before', 'after'}
            np.testing.assert_array_equal(donor['before'], baseline['before'])
            np.testing.assert_array_equal(donor['y'], batch['y'])
            np.testing.assert_array_equal(donor['arm_mask'], batch['arm_mask'])
            if site == 'all':
                np.testing.assert_array_equal(donor['after'], baseline['after'])
