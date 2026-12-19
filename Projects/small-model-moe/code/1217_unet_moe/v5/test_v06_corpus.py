from types import SimpleNamespace

import pytest

import sae_collect as corpus
import v06_report as report
import v06_train as trainer
from test_v06_train import spec


@pytest.fixture
def config():
    return dict(lm='toy', seed=7, draw=2, hook='G', batch=16, mix=128, review=64,
                train_start=205666, test_start=254818, test_rows=16, eval_steps=[0, 128, 192],
                arms=[spec()])


def test_legacy_config_and_run_identity(config, tmp_path):
    u = SimpleNamespace(ROOT=tmp_path)
    cfg = dict(config, train_start=160000, test_start=170000)
    trainer.validate_config(cfg)
    assert corpus.bind_run_corpus(u, cfg, {}) == tmp_path / 'inputs/dclm'
    assert corpus.corpus_reserved_end(cfg, 155536) == 155536
    assert 'corpus' not in cfg


@pytest.mark.parametrize('test_start,test_rows', [(254818, 16384), (271202, 32768), (303969, 1)])
def test_extra_preserves_config_and_accepts_whole_split(config, test_start, test_rows):
    cfg = dict(config, corpus='dclm_extra', train_start=254818 - 16 * (128 + 64),
               test_start=test_start, test_rows=test_rows)
    trainer.validate_config(cfg)
    assert cfg['corpus'] == 'dclm_extra'
    assert corpus.corpus_path(cfg) == 'inputs/dclm_extra'
    assert corpus.corpus_reserved_end(cfg, 155536) == 205666


@pytest.mark.parametrize('change', [dict(corpus='dclm'), dict(corpus=None), dict(corpus='other'),
                                    dict(train_start=205665), dict(train_start=254819 - 16 * (128 + 64)),
                                    dict(test_start=254817), dict(test_start=271201, test_rows=2),
                                    dict(test_start=303970)])
def test_extra_rejects_invalid_key_and_out_of_split(config, change):
    cfg = dict(config, corpus='dclm_extra')
    cfg.update(change)
    with pytest.raises(AssertionError):
        trainer.validate_config(cfg)


def test_pinned_manifest_and_sealed_run_binding(config, tmp_path):
    u = SimpleNamespace(ROOT=tmp_path)
    cfg = dict(config, corpus='dclm_extra')
    path = tmp_path / 'inputs/dclm_extra'
    digest = '6a097a169e9eddc83bc9049de8e84eb97f8552f131e337cfdb4fe0a5f013d46b'
    manifest = dict(id='um1217_inputs_dclm_extra', kind='natural', ranges={
        'original_train': dict(start=0, stop=205666), 'fresh_train': dict(start=205666, stop=271202),
        'fresh_test': dict(start=271202, stop=303970)})
    inputs = {str(path): dict(manifest_sha256=digest)}
    corpus.verify_extra_manifest(manifest, digest)
    assert corpus.bind_run_corpus(u, cfg, inputs) == path
    with pytest.raises(AssertionError, match='SHA256'):
        corpus.verify_extra_manifest(manifest, '0' * 64)
    with pytest.raises(AssertionError, match='SHA256'):
        corpus.bind_run_corpus(u, cfg, {str(path): dict(manifest_sha256='0' * 64)})
    with pytest.raises(AssertionError, match='missing declared'):
        corpus.bind_run_corpus(u, cfg, {str(tmp_path / 'inputs/other'): dict(manifest_sha256=digest)})
    with pytest.raises(AssertionError, match='explicit corpus'):
        corpus.bind_run_corpus(u, config, inputs)


@pytest.mark.parametrize('mode', ['select', 'analyze'])
def test_report_rejects_mixed_corpora_even_for_identical_streams(config, mode):
    reference = dict(cfg=config, stream={})
    current = dict(reference, cfg=dict(config, corpus='dclm_extra'))
    with pytest.raises(AssertionError, match='mixed corpora'):
        report.check_pairing(reference, current, mode, {})
