from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import v12_capture as capture


def recovery_fixture(tmp_path, fault=None):
    root = tmp_path / 'v10h1c'
    full = dict(seed=7, arms=[dict(label=name) for name in ('jfs7', 'jls6', 'jlb4', 'lx0s7', 'lx7s7')])
    suffix = dict(full, arms=full['arms'][2:])
    if fault == 'non_suffix':
        suffix['arms'] = [full['arms'][2], full['arms'][4], full['arms'][3]]
    if fault == 'recipe':
        suffix['seed'] = 9
    refs, files = {'model': 'fixture'}, {}

    def sha(path):
        return sha256(path.read_bytes()).hexdigest()

    def remember(name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        files[name] = sha(path)
        return files[name]

    full_sha = remember('config.json', full)
    suffix_sha = remember('recovery/suffix/config.json', suffix)
    arm_records, suffix_files = [], {'config.json': suffix_sha}
    for i, arm in enumerate(full['arms']):
        label = arm['label']
        resumed = i >= 2
        origin = 'v10h1r' if resumed else 'v10h1'
        chosen = suffix if resumed else full
        record = dict(label=label, source=origin, checkpoint_config_source=origin,
                      config_sha256=suffix_sha if resumed else full_sha, files={})
        checkpoints = {}
        for stage, step in capture.STAGES.items():
            relative = f'{label}/{stage}.pt'
            path = root / relative
            path.parent.mkdir(exist_ok=True)
            saved_cfg = dict(chosen, seed=23) if fault == 'saved_config' and label == 'lx0s7' else chosen
            torch.save(dict(config=saved_cfg, arm=arm, references=refs, progress={'step': step}), path)
            files[relative] = record['files'][relative] = checkpoints[path.name] = sha(path)
            if resumed:
                suffix_files[relative] = files[relative]
        remember(f'{label}/finish.json', {'checkpoints': checkpoints})
        arm_records.append(record)
    resumed_record = arm_records[3]
    if fault == 'origin':
        resumed_record['source'] = resumed_record['checkpoint_config_source'] = 'v10h1'
    if fault == 'config_digest':
        resumed_record['config_sha256'] = full_sha
    if fault == 'checkpoint_digest':
        resumed_record['files']['lx0s7/mix.pt'] = '0' * 64
    if fault == 'duplicate':
        arm_records.append(resumed_record)
    suffix_manifest_sha = remember('recovery/suffix/manifest.json', dict(config=suffix, files=suffix_files))
    ledger = dict(original={'path': str(tmp_path / 'v10h1')},
                  suffix={'path': str(tmp_path / 'v10h1r'), 'manifest_sha256': suffix_manifest_sha}, arms=arm_records)
    ledger_sha = remember('recovery.json', ledger)
    recovered = dict(file='recovery.json', sha256=ledger_sha, suffix_manifest_sha256=suffix_manifest_sha)
    u = SimpleNamespace(sha=sha, read=lambda path: json.loads(path.read_text(encoding='utf-8')))
    return u, dict(tag='v10h1c', root=root, cfg=full, refs=refs, manifest=dict(files=files, recovery=recovered))


@pytest.fixture
def restore_stubs(monkeypatch):
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(capture.trainer, 'build_arm', lambda *args: (model, None))
    monkeypatch.setattr(capture.trainer, 'restore_checkpoint', lambda *args: None)
    return model


@pytest.mark.parametrize('stage', ['mix', 'final'])
def test_restore_binds_each_arm_to_its_recovery_recipe(tmp_path, restore_stubs, stage):
    u, source = recovery_fixture(tmp_path)
    for arm in source['cfg']['arms']:
        restored, digest = capture.restore_arm(u, source, arm, stage, None, {})
        assert restored is restore_stubs and not restored.training
        assert digest == source['manifest']['files'][f"{arm['label']}/{stage}.pt"]
    regular = dict(source, tag='v10h2', manifest={'files': source['manifest']['files']})
    capture.restore_arm(u, regular, source['cfg']['arms'][0], stage, None, {})
    with pytest.raises(AssertionError, match='authorized config'):
        capture.restore_arm(u, regular, source['cfg']['arms'][3], stage, None, {})


@pytest.mark.parametrize('fault', ['non_suffix', 'recipe', 'saved_config', 'origin', 'config_digest',
                                   'checkpoint_digest', 'duplicate'])
def test_restore_rejects_invalid_recovery(tmp_path, restore_stubs, fault):
    u, source = recovery_fixture(tmp_path, fault)
    with pytest.raises(ValueError if fault == 'duplicate' else AssertionError):
        capture.restore_arm(u, source, source['cfg']['arms'][3], 'mix', None, {})


@pytest.mark.parametrize('name', ['recovery.json', 'recovery/suffix/manifest.json', 'recovery/suffix/config.json'])
def test_restore_checks_archived_recovery_bytes(tmp_path, restore_stubs, name):
    u, source = recovery_fixture(tmp_path)
    path = source['root'] / name
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(AssertionError):
        capture.restore_arm(u, source, source['cfg']['arms'][3], 'mix', None, {})


def test_support_counts_repeated_successors_but_deduplicates_mass():
    tokens = torch.tensor([[0, 1, 2, 1, 2, 1, 3, 0, 1]])
    groups = torch.tensor([0, 1, 2, 4])
    logits = torch.tensor([.1, .2, .4, .3]).log().expand(1, tokens.shape[1], -1)
    value = capture.support_features(tokens, groups, logits)
    assert value.shape == (1, tokens.shape[1], len(capture.SUPPORT))
    torch.testing.assert_close(value[0, 0], torch.tensor([0., 0., 0., 0., 0., .7, 0., 1., 0., 0., 0.]))
    torch.testing.assert_close(value[0, 5], torch.tensor([2., 2., 1., 1., .4, .7, 1., 1., 1., 1., .4]))
    # At the last 1, the repeated (0, 1) pair has only the older successor 2.
    torch.testing.assert_close(value[0, 8], torch.tensor([3., 3., 1., 1., .7, .7, 1., 1., 1., 1., .4]))


def test_support_uses_visible_successors_only_under_suffix_perturbation():
    tokens = torch.tensor([[0, 1, 0, 2, 0, 3]])
    groups = torch.tensor([0, 0, 2, 3])
    logits = torch.zeros((1, 6, 4))
    other, stop = capture.perturbed_suffix(tokens, len(groups))
    assert (tokens[:, stop:] != other[:, stop:]).all()
    before = capture.support_features(tokens, groups, logits)
    after = capture.support_features(other, groups, logits)
    torch.testing.assert_close(before[:, :stop], after[:, :stop], rtol=0, atol=0)
    assert before[0, 2, capture.SUPPORT.index('tail_successor_count')] == 0
    assert before[0, 4, capture.SUPPORT.index('tail_successor_count')] == 1


def test_storage_keeps_dense_channels_and_all_sparse_slots(tmp_path):
    store = capture.Storage(tmp_path, 2, 3)
    dense = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    indices = torch.arange(16, 32, dtype=torch.long).expand(2, 3, 16)
    magnitudes = torch.arange(96, dtype=torch.float32).reshape(2, 3, 16) / 7
    encoder = SimpleNamespace(k=16, decoder=torch.empty(32, 2))
    for i in range(2):
        part = slice(i, i + 1)
        store.features(part, {'hidden': (dense[part], ('a', 'b'))},
                       {'sae': (indices[part], magnitudes[part])}, {'sae': encoder})
    store.flush()
    for name, expected, dtype in (('hidden', dense, np.float32), ('sae_index', indices, np.uint16),
                                  ('sae_magnitude', magnitudes, np.float32)):
        actual = np.load(tmp_path / f'feature_{name}.npy', allow_pickle=False)
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, expected.numpy())
    assert store.schema['feature_hidden']['columns'] == ['a', 'b']
    assert store.schema['feature_sae_index']['dictionary_width'] == 32


def test_split_proof_rejects_earlier_or_cross_split_duplicate(monkeypatch):
    monkeypatch.setattr(capture, 'BATCH', 1)
    monkeypatch.setattr(capture.sae_collect, 'EXTRA_TRAIN', (2, 4))
    monkeypatch.setattr(capture.sae_collect, 'EXTRA_DEV', (4, 8))
    monkeypatch.setattr(capture, 'SPLITS', dict(fit=(4, 6), tune=(6, 7), test=(7, 8)))
    train = np.repeat(np.arange(8, dtype=np.uint16)[:, None], 257, axis=1)
    index = np.empty(8, dtype=[('shard', '<i4'), ('line', '<i4'), ('text', 'V32'), ('tokens', 'V32')])
    index['shard'] = 0
    index['line'] = np.arange(8)
    index['text'] = [bytes([n]) * 32 for n in range(8)]
    index['tokens'] = [bytes([n + 8]) * 32 for n in range(8)]
    pools, spans, audit = capture.document_splits(train, index)
    assert spans == capture.SPLITS and all(row['excluded'] == 0 for row in audit.values())
    np.testing.assert_array_equal(np.concatenate([rows[:, 0] for rows, _ in pools.values()]), [4, 5, 6, 7])
    for duplicate in (0, 4):
        changed = train.copy()
        changed[7] = changed[duplicate]
        with pytest.raises(AssertionError):
            capture.document_splits(changed, index)
    monkeypatch.setattr(capture, 'SPLITS', dict(fit=(4, 6), tune=(6, 7), test=(7, 9)))
    with pytest.raises(AssertionError):
        capture.document_splits(train, index)
