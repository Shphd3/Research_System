from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import e1_report as report
import e1_train as trainer
import e21_panel as panel
from test_e70_train import template


@pytest.mark.parametrize('lm, asset, prefix', [
    ('2841_base_01_rg_native', trainer.N8E, 'train/2841_base_01_rg_native'),
    ('e70a2', 'analysis/e70a2', 'train'),
    ('e70b', 'analysis/e70b', 'train'),
])
def test_parent_paths(lm, asset, prefix):
    cfg = dict(lm=lm)
    assert trainer.parent_asset(cfg) == asset
    assert trainer.parent_prefix(cfg) == Path(prefix)
    assert trainer.parent_files(cfg)[:3] == tuple(f'{prefix}/{name}' for name in ('config.json', 'metrics.json', 'final.pt'))


def test_requested_assets_deduplicate_and_reject_parent_traversal(tmp_path):
    config = {'a': {'lm': 'e70a2'}, 'b': {'lm': 'e70b'}, 'old': {'lm': 'legacy'}, 'c': {'lm': 'e70a2'}}
    u = SimpleNamespace(ROOT=tmp_path, read=lambda path: config[path.parent.name])
    assert report.requested_parents(u, list(config)) == ('analysis/e70a2', 'analysis/e70b', trainer.N8E)
    with pytest.raises(AssertionError):
        trainer.parent_files({'lm': '../e70a2'})


def test_e70_parent_checks_sealed_kind_and_seed(tmp_path):
    source = template()
    config = trainer.e70_train.config_for(source, 2841)
    info = dict(stream='train', post='dev', steps=2048, budget=16_777_216, cursor=0, seed=2841)
    metrics = dict(sha='weights', final='fingerprint', info=info)
    stage = dict(step=2048, tokens=16_777_216, checkpoint='train/final.pt', config='train/config.json',
                 sha='weights', fingerprint='fingerprint')
    archived = ('e70_train.py', 'engine.py', 'per_layer.py', 'pyramid.py')
    manifest = dict(kind='v5_e70_train', config=config, stages=[stage],
                    parent=dict(path=trainer.N8E, files={trainer.e70_train.TEMPLATE: 'template'}),
                    input=dict(path=trainer.sae.ORIGINAL_CORPUS, manifest_sha256=source['asset_hash']),
                    stream=dict(protocol=config['e70_protocol'], train_sha256='train', dev_sha256='dev'),
                    code={f'/historical/{name}': name for name in archived},
                    files={'train/final.pt': 'weights', 'template_config.json': 'template',
                           **{f'src/{name}': name for name in archived}})
    contents = {'config.json': config, 'metrics.json': metrics, 'template_config.json': source}
    verified = []
    u = SimpleNamespace(read=lambda path: contents[path.name], check_files=lambda root, files: verified.append(files))
    assert trainer.read_parent(u, tmp_path, manifest, {'lm': 'e70a2'}, source['asset_hash']) == (config, metrics)
    assert verified == [{f'src/{name}': name for name in archived}]
    with pytest.raises(AssertionError):
        trainer.read_parent(u, tmp_path, manifest, {'lm': 'e70b'}, source['asset_hash'])
    with pytest.raises(AssertionError):
        trainer.read_parent(u, tmp_path, dict(manifest, kind='impostor'), {'lm': 'e70a2'}, source['asset_hash'])
    forged = deepcopy(manifest)
    forged['files']['src/per_layer.py'] = 'changed'
    with pytest.raises(AssertionError):
        trainer.read_parent(u, tmp_path, forged, {'lm': 'e70a2'}, source['asset_hash'])


def test_report_rejects_ledger_bound_to_other_lm(tmp_path):
    arm = dict(cfg=dict(lm='e70b', corpus='dclm_e2e'), refs=dict(inputs={
        'analysis/e70a2': {}, trainer.sae.ORIGINAL_CORPUS: {}, trainer.E2E_CORPUS: {},
    }))
    with pytest.raises(AssertionError):
        report.verify_inputs(SimpleNamespace(ROOT=tmp_path), arm, {})


def test_panel_excludes_only_each_own_parent():
    def arm(lm, mode, corpus):
        cfg = dict(lm=lm, mode=mode, batch=16, mix=2, review=1, eval_steps=[0, 2, 3])
        refs = dict(base_fingerprint=lm, inputs={trainer.parent_asset(cfg): lm,
                    trainer.sae.ORIGINAL_CORPUS: 'original', trainer.E2E_CORPUS: corpus})
        return dict(tag=f'{lm}_{mode}', cfg=cfg, refs=refs, stream='same')

    groups = [[arm(lm, mode, 'common') for mode in ('standard', 'continuous')] for lm in ('e70a2', 'e70b')]
    panel.validate_groups(groups)
    for item in groups[1]:
        item['refs']['inputs'][trainer.E2E_CORPUS] = 'different'
    with pytest.raises(AssertionError, match='different corpus bindings'):
        panel.validate_groups(groups)
