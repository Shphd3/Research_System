from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import torch

import e70_train as e70


def template():
    return dict(arch=dict(engine='per_layer', vocab=8192, dim=256, hidden=256, heads=4, experts=4,
                          span=256, depth=3, balance='aux', rotary=True, rotary_layers='rrr'),
                task='natural', dose='base', data='inputs/dclm', batch=32, task_config=dict(rows=65536),
                lr=.002, decay=.1, lb=.01, smoke=False, bf16=True, graph=True, seed=2841, world=2841,
                compact=True, label='rg_native', asset_hash='fixture')


def test_config_and_stage_marks():
    source = template()
    a, b = (e70.config_for(source, seed) for seed in (2841, 2842))
    assert source == template() and a['arch']['rotary_layers'] == 'rrrrrr' and a['arch']['depth'] == 6
    assert b == dict(a, seed=2842, world=2842)
    assert a['task_config'] == dict(rows=65536, data_seed=702841, split='dev', validation=512, curve_rows=512)
    assert not a['compact'] and a['label'] == 'rg6_clean'
    marks, tests = e70.stage_schedule(a, {'steps': 2048})
    assert marks == {128, 512, 1024, 1536, 2048} and tests == {step: ('tail',) for step in marks}
    with pytest.raises(AssertionError):
        e70.stage_schedule(a, {'steps': 2047})
    with pytest.raises(AssertionError):
        e70.config_for(dict(source, arch=dict(source['arch'], lexical=True)), 2841)
    order = e70.row_order(e70.ROWS)
    np.testing.assert_array_equal(order, np.random.default_rng(702841).permutation(65536))
    np.testing.assert_array_equal(np.sort(order), np.arange(65536))
    assert not np.array_equal(order, np.random.default_rng(702841).permutation(205666)[:65536])


def test_replace_stream_uses_only_shuffled_prefix_and_preserves_dev():
    train = np.arange(32, dtype=np.uint16).reshape(8, 4)
    dev = train[-2:]
    groups = np.arange(32) % 3
    cfg = dict(batch=2, arch=dict(span=3, vocab=32), task_config=dict(rows=6, validation=2))

    def digest(words):
        return sha256(words.tobytes()).hexdigest()

    pair = tuple(torch.tensor(values.astype(np.int64)) for values in (dev[:, :-1], dev[:, 1:]))
    world = dict(x=torch.zeros((3, 2, 3)), y=torch.zeros((3, 2, 3)), steps=3, groups=groups,
                 post=digest(dev), tests=dict(tail=pair, curve=pair))
    order = e70.replace_stream(cfg, world, train[:6], groups, dev, digest)
    selected = train[:6][order]
    np.testing.assert_array_equal(world['x'].numpy().reshape(6, 3), selected[:, :-1])
    np.testing.assert_array_equal(world['y'].numpy().reshape(6, 3), selected[:, 1:])
    np.testing.assert_array_equal(world['counts'], [6, 6, 6])
    np.testing.assert_array_equal(world['tail_count'], np.cumsum((groups[selected[:, 1:]] >= 2).reshape(3, -1).sum(1)))
    assert world['stream'] == digest(selected) and world['tests']['tail'] is pair
    with pytest.raises(AssertionError):
        e70.replace_stream(cfg, world, train, groups, dev, digest)


def test_disjoint_audit_checks_real_document_identity():
    from sae_collect import disjoint_documents

    rows = np.arange(20, dtype=np.uint16).reshape(5, 4)
    index = np.zeros(5, dtype=[('text', 'i8'), ('tokens', 'i8'), ('shard', 'i8'), ('line', 'i8')])
    for name in ('text', 'tokens', 'line'):
        index[name] = np.arange(5)
    good = e70.audit_isolation(disjoint_documents, rows[:2], index[:2], rows[2:4], index[2:4], rows[4:], index[4:])
    assert good['t3']['train_overlap'] == 0 and good['dev']['retained'] == 1
    reused = index[2:4].copy()
    reused['text'][0] = index['text'][1]
    with pytest.raises(AssertionError):
        e70.audit_isolation(disjoint_documents, rows[:2], index[:2], rows[2:4], reused, rows[4:], index[4:])
    with pytest.raises(AssertionError):
        e70.audit_isolation(disjoint_documents, rows[:2], index[:2], rows[2:4], index[2:4], rows[:1], index[4:])


def test_dev_physical_shard_preserves_text_identity_check(tmp_path):
    from unittest.mock import Mock, call

    from sae_collect import disjoint_documents

    rows = np.arange(20, dtype=np.uint16).reshape(5, 4)
    index = np.zeros(5, dtype=[('text', 'i8'), ('tokens', 'i8'), ('shard', 'i8'), ('line', 'i8')])
    index['text'] = index['tokens'] = np.arange(5)
    index['shard'] = [0, 1, 2, 1, 0]
    index['line'] = [0, 1, 2, 3, 0]
    view_root = tmp_path / 'inputs' / 'dclm'
    source_path = view_root / 'source.json'
    upstream_root = tmp_path / 'upstream'
    meta_path = upstream_root / 'manifest.json'
    metadata = {
        source_path: dict(root=str(upstream_root), manifest=e70.CORPUS_MANIFEST_SHA, adapter='fixture'),
        meta_path: dict(source=e70.CORPUS_SOURCES, digests=e70.CORPUS_SOURCE_DIGESTS),
    }
    u = Mock()
    u.read.side_effect = metadata.__getitem__
    u.sha.return_value = e70.CORPUS_MANIFEST_SHA
    dev_index = index[4:]
    audit_args = (disjoint_documents, rows[:2], index[:2], rows[2:4], index[2:4], rows[4:])
    with pytest.raises(AssertionError) as local_collision:
        e70.audit_isolation(*audit_args, dev_index)
    assert local_collision.value.args[0]['matches'] == dict(text=0, tokens=0, shard_line=1, row=0)

    audit_index = e70.physical_dev_index(u, view_root, index[:4], dev_index)
    assert u.mock_calls == [call.read(source_path), call.sha(meta_path), call.read(meta_path)]
    np.testing.assert_array_equal(dev_index['shard'], [0])
    np.testing.assert_array_equal(audit_index['shard'], [3])
    audit = e70.audit_isolation(*audit_args, audit_index)
    assert audit['dev']['retained'] == 1
    assert audit['dev']['matches'] == dict(text=0, tokens=0, shard_line=0, row=0)

    text_duplicate = dev_index.copy()
    text_duplicate['text'][0] = index['text'][0]
    duplicate_index = e70.physical_dev_index(u, view_root, index[:4], text_duplicate)
    with pytest.raises(AssertionError) as text_collision:
        e70.audit_isolation(*audit_args, duplicate_index)
    assert text_collision.value.args[0]['matches'] == dict(text=1, tokens=0, shard_line=0, row=0)


def test_checkpoint_payload_clocks_and_state():
    model = torch.nn.Linear(2, 2, bias=False)
    cfg = {'fixture': True}
    moments = torch.zeros_like(model.weight)
    state = dict(config=cfg, step=128, data_cursor=128, coordinate=e70.COORDINATE, tokens=1048576,
                 rng={'fixture': torch.get_rng_state()}, model=model.state_dict(),
                 optimizer=dict(param_groups=[{'params': [0]}],
                                state={0: dict(step=torch.tensor(128.), exp_avg=moments, exp_avg_sq=moments)}))
    e70.audit_payload(state, model, cfg, 128, 1048576)
    for key, value in (('tokens', 0), ('data_cursor', 127), ('config', {}), ('rng', {})):
        with pytest.raises(AssertionError):
            e70.audit_payload(dict(state, **{key: value}), model, cfg, 128, 1048576)
    damaged = deepcopy(state)
    damaged['optimizer']['state'][0]['step'].fill_(127.)
    with pytest.raises(AssertionError):
        e70.audit_payload(damaged, model, cfg, 128, 1048576)


@torch.no_grad()
def test_six_layer_native_model_is_prefix_causal():
    import engine

    cfg = e70.config_for(template(), 2841)
    # Reduce width and vocabulary for the synthetic forward, retaining all six native layers.
    arch = dict(cfg['arch'], dim=16, hidden=16, vocab=32, span=8)
    model = engine.build(arch).eval()
    assert model.depth == 6 and model.rotary_layers == 'rrrrrr'
    assert all(layer.content_path == 'native' for layer in model.layers)
    x = torch.tensor([[1, 2, 3, 4, 5]])
    changed = torch.tensor([[1, 2, 3, 9, 8]])
    factual, alternate = model(x), model(changed)
    assert factual['loads'].shape == (6, 4)
    torch.testing.assert_close(factual['logits'][:, :3], alternate['logits'][:, :3], atol=1e-6, rtol=1e-6)
