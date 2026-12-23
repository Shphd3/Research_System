from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e157_polarity as polarity
from test_e147_prior import small_arch, vocabulary


forks = polarity.forks
prior = forks.prior
u = polarity.u


def donor_fixture():
    seed = 14701
    data = prior.relations.build(seed, 1)
    pack, lexicon = prior.encode(data, vocabulary(), seed)
    flat = {f'{name}_{axis}': values for name, pair in pack.items()
            for axis, values in zip(('x', 'y'), pair, strict=True)}
    return data, pack, flat, lexicon['colors']


@pytest.mark.parametrize('world', polarity.POLARITIES)
@pytest.mark.parametrize('pilot', [False, True])
def test_scope_labels_config_source_events_and_seal(tmp_path, monkeypatch, world, pilot):
    monkeypatch.setattr(u, 'ROOT', tmp_path)
    parent = tmp_path / 'analysis' / 'e147c0'
    parent.mkdir(parents=True)
    u.save(parent / 'manifest.json', dict(kind='v5_e147_curriculum_ordered'))
    parent_sha = u.sha(parent / 'manifest.json')
    data, _, packed, colors = donor_fixture()
    plan = forks.data_plan(data, packed, colors)
    pairs = plan[0]
    expected = packed['donor_y'][pairs]
    received, reports = [], []

    def step(_arm, x, y, bf16):
        received.append((x, y.clone(), bf16))

    def report(_events, label, _tokens, _result, targets, offsets):
        reports.append((label, targets, offsets))

    monkeypatch.setattr(forks.DonorUpdate, 'step', step)
    monkeypatch.setattr(forks, 'report_probe', report)
    monkeypatch.setattr(prior, 'snapshot_code', lambda folder: (folder / 'src').mkdir() or {})
    original = (forks.arms, forks.RATES, forks.data_plan, forks.DonorUpdate.step,
                forks.report_probe, prior.snapshot_code, u.save, u.seal)

    def run(tag, *, parent, family, pilot):
        assert (tag, parent, family) == ('trial', 'e147c0', 'matched')
        assert forks.RATES[family][1] == .0064
        assert forks.arms(family, pilot) == polarity.ARMS[family]
        for actual, reference in zip(forks.data_plan(data, packed, colors), plan, strict=True):
            np.testing.assert_array_equal(actual, reference)
        arm = object.__new__(forks.DonorUpdate)
        for pair in pairs[:1] if pilot else pairs:
            x, y = (torch.from_numpy(packed[key][pair]) for key in ('donor_x', 'donor_y'))
            arm.step(x, y, False)
            assert received[-1][0] is x and received[-1][2] is False
            torch.testing.assert_close(received[-1][1], y.flip(0) if world == 'reverse' else y)
            np.testing.assert_array_equal(y, packed['donor_y'][pair])
            for bad_x, bad_y in ((x.flip(0), y.flip(0)), (x, y.flip(0)), (x[:1], y[:1]),
                                 (x, y.repeat(2)), (x, y[:1].expand(2))):
                with pytest.raises(AssertionError):
                    arm.step(bad_x, bad_y, False)
        targets = np.concatenate([packed[f'{key}_y'] for key in forks.PROBES])
        forks.report_probe(None, 'no_write', 0, None, targets, plan[2])
        assert reports[-1][0] == 'source_direction/no_write'
        assert reports[-1][1] is targets and reports[-1][2] is plan[2]

        out = tmp_path / 'analysis' / tag
        out.mkdir(exist_ok=False)
        code = prior.snapshot_code(out)
        cfg = dict(arms=forks.arms(family, pilot), pilot=pilot)
        u.save(out / 'config.json', cfg)
        assert cfg['polarity'] == world and cfg['representative_donor']['rows'] == pairs[0].tolist()
        unit = out / 'unit_0'
        unit.mkdir()
        u.seal(unit, dict(kind='v5_e150_unit'))
        suffix = '_pilot' if pilot else ''
        u.seal(out, dict(kind='v5_e150_forks' + suffix, code=code, config=cfg))
        return out

    monkeypatch.setattr(forks, 'run', run)
    out = polarity.run('trial', family='matched', polarity=world, pilot=pilot)
    manifest = u.read(out / 'manifest.json')
    assert manifest['kind'] == polarity.KIND + ('_pilot' if pilot else '')
    assert manifest['score_target'] == 'source_direction' and manifest['polarity'] == world
    assert manifest['config'] == u.read(out / 'config.json')
    assert manifest['command'] == manifest['config']['command']
    assert manifest['command'][-2 if pilot else -1] == world
    assert u.read(out / 'unit_0' / 'manifest.json')['kind'] == 'v5_e150_unit'
    labels = u.read(out / polarity.LABELS)
    assert labels == dict(rows=pairs.tolist(), direct=expected.tolist(), reverse=expected[:, ::-1].tolist(),
                          polarity=world, used=labels[world])
    assert manifest['config']['representative_donor']['used'] == labels[world][0]
    assert len(received) == (1 if pilot else 6)
    assert u.sha(parent / 'manifest.json') == parent_sha
    assert {Path(path).name for path in manifest['code']} == {'e157_polarity.py', 'test_e157_polarity.py'}
    assert {polarity.LABELS, 'config.json', 'src/e157_polarity.py', 'src/test_e157_polarity.py'} <= manifest['files'].keys()
    u.check_files(out, manifest['files'])
    assert (forks.arms, forks.RATES, forks.data_plan, forks.DonorUpdate.step,
            forks.report_probe, prior.snapshot_code, u.save, u.seal) == original


def test_hidden_relation_swap_and_source_nll_reconstruction():
    data, pack, _, colors = donor_fixture()
    unit = 0
    hidden_edge = data['donor'][0, 7]
    members = data['donor'][:2, hidden_edge]
    counterfactual = data['truth'].copy()
    counterfactual[hidden_edge, members] ^= 1
    for name in ('base', 'singles', 'donor', 'retell', 'bridge', 'atomic', 'novel', 'old'):
        rows = data[name]
        recomputed = np.bitwise_xor.reduce(counterfactual[np.arange(3), rows[:, :3]], axis=1)
        changed = np.isin(rows[:, hidden_edge], members)
        np.testing.assert_array_equal(recomputed, rows[:, 3] ^ changed)
        assert np.bincount(recomputed, minlength=2).tolist() == np.bincount(rows[:, 3], minlength=2).tolist()
        if name in ('base', 'singles', 'old'):
            assert not changed.any()
        if name in ('bridge', 'atomic'):
            np.testing.assert_array_equal(changed, (rows[:, 5] == unit) & (rows[:, 6] == rows[:, 7]))
        if name == 'donor':
            np.testing.assert_array_equal(recomputed[:2], rows[:2, 3][::-1])

    torch.manual_seed(157)
    model = prior.engine.build(small_arch(vocabulary()))
    x, y = (torch.from_numpy(part) for part in pack['bridge'])
    dev = torch.tensor([[1, 2, 3]])
    scores = forks.measure(model, x, y, dev, colors, bf16=False)
    rows = data['bridge']
    changed = np.isin(rows[:, hidden_edge], members)
    red, blue = (colors[piece] for piece in prior.COLOR_PIECES)
    other = torch.where(y == red, blue, red)
    y_counterfactual = torch.where(torch.from_numpy(changed), other, y)
    delta = np.where(y.numpy() == red, scores['red_minus_blue'], -scores['red_minus_blue'])
    reconstructed = scores['nll'] + np.where(changed, delta, 0.)
    with torch.no_grad():
        logits = model(x, last=True)['logits'].float()
        np.testing.assert_array_equal(scores['argmax'], logits.argmax(-1))
        np.testing.assert_allclose(scores['nll'], F.cross_entropy(logits, y, reduction='none'), atol=1.e-6)
        np.testing.assert_allclose(reconstructed, F.cross_entropy(logits, y_counterfactual, reduction='none'),
                                   atol=1.e-6)


def test_representative_strict_reload_retains_reverse_step(tmp_path, monkeypatch):
    monkeypatch.setattr(forks.engine, 'snapshot', lambda state: state)
    _, pack, _, _ = donor_fixture()
    x, y = (torch.from_numpy(value[:2]) for value in pack['donor'])
    torch.manual_seed(157)
    arch = small_arch(vocabulary())
    model = prior.engine.build(arch)
    parent = dict(config=dict(arch=arch), model={name: p.clone() for name, p in model.state_dict().items()})
    fingerprint = forks.engine.fingerprint(model)
    parent_path = tmp_path / 'final.pt'
    parent_path.write_bytes(b'parent fixture')
    parent_sha = u.sha(parent_path)

    def load_parent(path, *, sha256):
        assert path == parent_path and sha256 == parent_sha
        fresh = prior.engine.build(arch)
        fresh.load_state_dict(parent['model'], strict=True)
        return fresh, None, parent

    monkeypatch.setattr(prior, 'load_prior', load_parent)
    cfg = dict(family='full', polarity='reverse', parent_sha256=parent_sha,
               parent_config=parent['config'], parent_fingerprint=fingerprint,
               representative_donor=dict(rows=[0, 1], prompts=x.tolist(), direct=y.tolist(),
                                         used=y.flip(0).tolist(), reverse=y.flip(0).tolist()))
    site, lr = polarity.ARMS['full'][0]
    arm = forks.DonorUpdate(model, 'full', site, lr, {})
    for _ in range(8):
        arm.step(x, y.flip(0), False)
    path = tmp_path / 'dose8.pt'
    forks.save_dose(path, arm, cfg, site, lr, 0, np.arange(2), np.arange(1024).reshape(8, 128))
    digest = u.sha(path)
    with pytest.raises(AssertionError):
        polarity.load_dose(path, sha256='bad', parent_path=parent_path)
    restored, state = polarity.load_dose(path, sha256=digest, parent_path=parent_path)
    assert state['config'] == cfg and state['step'] == 8
    forks.e99.exact_tree(model.state_dict(), restored.model.state_dict())
    with pytest.raises(AssertionError):
        restored.step(x, y.flip(0), False)
    expected = arm.step(x, y.flip(0), False)
    actual = restored.step(x, y, False)
    forks.e99.exact_tree(actual, expected)
    forks.e99.exact_tree(model.state_dict(), restored.model.state_dict())
    forks.e99.exact_tree(arm.opt.state_dict(), restored.opt.state_dict())


def test_fixed_arms_and_cli():
    expected = {
        'full': (('q', .0001), ('k', .0004), ('o', .0004), ('emb', .0001),
                 ('head', .0001), ('all', .0001)),
        'matched': (('q', .0064), ('k', .0064), ('qk', .0004), ('v', .0004),
                    ('o', .0064), ('ffn', .0064), ('emb', .0064), ('head', .0016)),
    }
    for family, arms in expected.items():
        assert polarity.arms(family, False) == polarity.arms(family, True) == arms
    argv = ['trial', '--family', 'full', '--polarity', 'reverse', '--pilot']
    assert vars(polarity.parse_args(argv)) == dict(tag='trial', parent='e147c0', family='full',
                                                   polarity='reverse', pilot=True)
    with pytest.raises(SystemExit):
        polarity.parse_args(['trial', '--family', 'full', '--polarity', 'other'])


def test_path_rejection_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(u, 'ROOT', tmp_path)
    parent = tmp_path / 'analysis' / 'e147c0'
    parent.mkdir(parents=True)
    manifest = parent / 'manifest.json'
    u.save(manifest, dict(kind='v5_e147_prior'))
    args = dict(family='full', polarity='direct')
    with pytest.raises(AssertionError):
        polarity.run('../escape', parent='../escape', **args)
    with pytest.raises(AssertionError):
        polarity.run('trial', **args)
    assert set(tmp_path.rglob('*')) == {parent.parent, parent, manifest}
    u.save(manifest, dict(kind='v5_e147_curriculum_shuffled'))
    digest = u.sha(manifest)
    for tag in ('../escape', 'e147c0'):
        with pytest.raises(AssertionError):
            polarity.run(tag, **args)
    assert u.sha(manifest) == digest
    assert set(tmp_path.rglob('*')) == {parent.parent, parent, manifest}
    original = (forks.arms, forks.RATES, forks.data_plan, forks.DonorUpdate.step,
                forks.report_probe, prior.snapshot_code, u.save, u.seal)

    def fail(tag, **kwargs):
        assert forks.arms is polarity.arms and forks.RATES['full'][1] == .0001
        raise RuntimeError('probe')

    monkeypatch.setattr(forks, 'run', fail)
    with pytest.raises(RuntimeError, match='probe'):
        polarity.run('trial', **args)
    assert (forks.arms, forks.RATES, forks.data_plan, forks.DonorUpdate.step,
            forks.report_probe, prior.snapshot_code, u.save, u.seal) == original
