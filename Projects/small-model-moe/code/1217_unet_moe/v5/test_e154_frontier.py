from pathlib import Path

import numpy as np
import pytest

import e154_frontier as frontier


base, u = frontier.base, frontier.u


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(u, 'ROOT', tmp_path)
    corpus = tmp_path / 'inputs' / 'dclm'
    corpus.mkdir(parents=True)
    rows = np.arange(3584 * 257, dtype=np.int64).reshape(3584, 257).astype(np.uint16)
    early, late = rows[:512], rows[3072:3584]
    np.save(corpus / 'dev.npy', rows, allow_pickle=False)
    np.save(corpus / 'dev_index.npy', np.arange(len(rows)), allow_pickle=False)
    u.seal(corpus, dict(kind='test_corpus'))
    files = u.read(corpus / 'manifest.json')['files']
    certificate = dict(version=1, streams={str(start): f'digest-{start}' for start in frontier.STREAMS},
                       panels=dict(early=u.digest(early), late=u.digest(late)), disjoint=True)
    cert_path = tmp_path / 'checks' / 'e154_panels.json'
    cert_path.parent.mkdir()
    u.save(cert_path, certificate)
    stream_path = tmp_path / 'checks' / 'e129_stream_303970.json'
    stream = dict(start=303970, stop=369506, parent_rows=65536, continuation_sha256='digest-303970',
                  dev_sha256=u.digest(early))
    u.save(stream_path, stream)
    sources = dict(corpus=dict(path=str(corpus), manifest_sha256=u.sha(corpus / 'manifest.json'), files=files),
                   parent=dict(manifest_sha256='parent-manifest', files={'train/final.pt': 'parent-digest'}),
                   stream_certificate=dict(path=str(stream_path), sha256=u.sha(stream_path)))
    words, groups = object(), object()
    original = (dict(arch=dict(span=256)), tmp_path / 'final.pt', 'parent-fingerprint',
                words, early, groups, stream, sources)
    calls = []

    def open_inputs(parent, start):
        assert (parent, start) == ('e70a2', 303970)
        calls.append((parent, start))
        return original

    monkeypatch.setattr(base, 'open_inputs', open_inputs)
    return original, late, cert_path, certificate, calls


@pytest.mark.parametrize('panel,pilot', [('early', False), ('late', False), ('late', True)])
def test_panel_schedule_and_scope(inputs, panel, pilot):
    original, late, _, _, calls = inputs
    hooks = base.schedule, base.open_inputs, base.snapshot_code, u.seal
    native = base.schedule(2048, pilot)
    with frontier.frontier_scope(panel, pilot):
        stop, coords, saves = base.schedule(2048, pilot)
        assert (stop, saves) == (native[0], native[2])
        if pilot:
            assert coords == native[1]
        else:
            assert coords == tuple(sorted(set(native[1]) | set(range(2944, 4097, 64))))
        got = base.open_inputs('e70a2', 303970)
        assert calls == [('e70a2', 303970)]
        assert all(got[i] is original[i] for i in (0, 1, 2, 3, 5, 6, 7))
        if panel == 'early':
            assert got[4] is original[4]
        else:
            np.testing.assert_array_equal(got[4], late)
        assert got[6]['dev_sha256'] == u.digest(original[4])
    assert (base.schedule, base.open_inputs, base.snapshot_code, u.seal) == hooks


@pytest.mark.parametrize('bad', ['version', 'disjoint', 'stream', 'panel', 'dev_index'])
def test_bad_certificate_or_corpus_rolls_back(inputs, bad):
    original, _, path, cert, calls = inputs
    if bad == 'version':
        cert['version'] = 2
    elif bad == 'disjoint':
        cert['disjoint'] = False
    elif bad == 'stream':
        cert['streams']['303970'] = 'forged'
    elif bad == 'panel':
        cert['panels']['late'] = cert['panels']['early']
    else:
        index = Path(original[7]['corpus']['path']) / 'dev_index.npy'
        np.save(index, np.arange(3584)[::-1], allow_pickle=False)
    u.save(path, cert)
    before = base.schedule, base.open_inputs, base.snapshot_code, u.seal
    with pytest.raises(AssertionError):
        with frontier.frontier_scope('late', False):
            base.open_inputs('e70a2', 303970)
    assert len(calls) == 1
    assert (base.schedule, base.open_inputs, base.snapshot_code, u.seal) == before


@pytest.mark.parametrize('mode,pilot', [('native', True), ('output', False), ('sharp', True), ('static', False)])
def test_real_scope_composition_snapshot_and_seal(inputs, tmp_path, monkeypatch, mode, pilot):
    original, late, cert_path, _, _ = inputs
    out = tmp_path / 'run'
    out.mkdir()

    def snapshot(folder):
        (folder / 'src').mkdir()
        return {}

    monkeypatch.setattr(base, 'snapshot_code', snapshot)
    suffix = '_pilot' if pilot else ''
    upstream_kind = 'v5_e149_read' if mode in ('native', 'output') else 'v5_e153_role'

    def upstream(tag, *, parent, stream_start, lr, mode, gain, delay, gate, pilot):
        assert (tag, parent, stream_start, lr) == ('demo', 'e70a2', 303970, .0004)
        _, _, fingerprint, _, dev, _, stream, sources = base.open_inputs(parent, stream_start)
        np.testing.assert_array_equal(dev, late)
        fork = base.options(parent, stream_start, lr, mode, gain, delay, gate, 0., 'all', pilot)
        _, coords, _ = base.schedule(fork['start'], pilot)
        code = base.snapshot_code(out)
        expected = {'e149_read.py', 'test_e149_read.py', 'e154_frontier.py', 'test_e154_frontier.py'}
        if upstream_kind == 'v5_e153_role':
            expected.update(('e153_role.py', 'test_e153_role.py'))
        assert expected <= {Path(name).name for name in code}
        for name, digest in code.items():
            assert u.sha(out / 'src' / Path(name).name) == digest
        assert fork['e145']['head'] == 'beta'
        assert fork['e145']['gate']['balance'] == 'aux'
        assert fork['e145']['gate']['lb'] == .01
        settings = dict(fork=fork, evaluation_coordinates=coords, stream=stream, origin_fingerprint=fingerprint)
        u.save(out / 'settings.json', settings)
        u.seal(out, dict(kind='v5_e129_continue' + suffix, settings=settings, sources=sources, code=code))
        return out

    monkeypatch.setattr(base, 'run', upstream)
    assert frontier.run('demo', mode=mode, pilot=pilot) == out
    manifest = u.read(out / 'manifest.json')
    assert manifest['kind'] == frontier.KIND + suffix and manifest['upstream_kind'] == upstream_kind + suffix
    assert manifest['settings'] == u.read(out / 'settings.json')
    assert manifest['settings']['fork']['e145']['gate']['mode'] == mode
    assert manifest['settings']['stream'] == original[6] and manifest['sources'] == original[7]
    panel = u.read(out / 'panel.json')
    assert panel['panel'] == 'late' and panel['dev_span'] == [3072, 3584] and panel['rows'] == 512
    assert panel['early_hash'] == u.digest(original[4]) and panel['dev_hash'] == u.digest(late)
    assert panel['certificate']['sha256'] == u.sha(cert_path)
    assert panel['parent']['sha256'] == 'parent-digest'
    assert panel['train_spans'] == dict(parent=[0, 65536], continuation=[303970, 369506])
    assert panel['evaluation_coordinates'] == manifest['settings']['evaluation_coordinates']
    assert manifest['files']['panel.json'] == u.sha(out / 'panel.json')
    u.check_files(out, manifest['files'])


def test_certificate_change_before_seal(inputs, tmp_path):
    _, _, path, cert, _ = inputs
    with frontier.frontier_scope('early', True):
        _, _, fingerprint, *_ = base.open_inputs('e70a2', 303970)
        u.save(path, dict(cert, disjoint=False))
        settings = dict(fork=dict(pilot=True), evaluation_coordinates=(2048, 2056), origin_fingerprint=fingerprint)
        with pytest.raises(AssertionError):
            u.seal(tmp_path, dict(kind='fixture', settings=settings))
    assert not (tmp_path / 'panel.json').exists() and not (tmp_path / 'manifest.json').exists()


@pytest.mark.parametrize('mode', frontier.MODES)
def test_loader_dispatch_and_mode_match(monkeypatch, mode):
    module = frontier.read if mode in ('native', 'output') else frontier.role
    model, opt = object(), object()
    saved = dict(fork_config=dict(e145=dict(gate=dict(mode=mode))))

    def load(path, *, sha256):
        assert (path, sha256) == ('checkpoint', 'digest')
        return model, opt, saved

    monkeypatch.setattr(module, 'load_checkpoint', load)
    assert frontier.load_checkpoint('checkpoint', sha256='digest', mode=mode) == (model, opt, saved)
    saved['fork_config']['e145']['gate']['mode'] = 'wrong'
    with pytest.raises(AssertionError):
        frontier.load_checkpoint('checkpoint', sha256='digest', mode=mode)


def test_cli_defaults_and_boundaries(inputs):
    argv = ['demo', '--mode', 'native']
    assert vars(frontier.parse_args(argv)) == dict(tag='demo', mode='native', parent='e70a2',
        stream_start=303970, lr=.0004, panel='late', pilot=False)
    for start in frontier.STREAMS:
        assert frontier.parse_args([*argv, '--stream-start', str(start), '--pilot']).pilot
    for extra in (['--mode', 'delta'], ['--panel', 'other'], ['--stream-start', '1'], ['--parent', 'other']):
        with pytest.raises(SystemExit):
            frontier.parse_args([*argv, *extra])
    with frontier.frontier_scope('early', False), pytest.raises(ValueError, match='stream start'):
        base.open_inputs('e70a2', 1)
    assert not inputs[-1]
