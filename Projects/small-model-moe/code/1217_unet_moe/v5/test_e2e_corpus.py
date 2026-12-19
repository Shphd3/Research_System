from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

import e1_report as report
import e1_train as train
from test_e5_objective import config


E2E_SHA = 'f7465fcb09c33a7a349cacd58e47c6515854d22b5f3d8eae26f15646edd01166'


def e2e_config(**overrides):
    cfg = dict(config(), corpus='dclm_e2e', train_start=303970, test_start=566114, test_rows=16384)
    return dict(cfg, **overrides)


def manifest():
    return dict(id='um1217_inputs_dclm_e2e', kind='natural', train=648034, vocab=8192, span=256,
                source=dict(previous_manifest_sha256=train.sae.EXTRA_CORPUS_SHA256), ranges={
                    name: dict(start=start, stop=stop, rows_sha256='a' * 64, index_sha256='b' * 64)
                    for name, start, stop in (('previous', 0, 303970), ('e2e_train', 303970, 566114),
                                              ('e2e_dev', 566114, 582498), ('e2e_test', 582498, 648034))})


def test_e2e_accepts_exact_training_and_held_boundaries():
    for cfg in (e2e_config(), e2e_config(train_start=566114 - 32, test_start=582498, test_rows=65536),
                e2e_config(mix=16000, review=384, eval_steps=[0, 16000, 16384])):
        train.validate_config(cfg)
        assert train.corpus_path(cfg) == 'inputs/dclm_e2e'
        assert train.corpus_reserved_end(cfg) == 303970


@pytest.mark.parametrize('overrides', [dict(train_start=303969), dict(train_start=566114 - 31),
                                      dict(test_start=566113), dict(test_start=582497, test_rows=2),
                                      dict(test_start=648033, test_rows=2), dict(test_start=303970),
                                      dict(mix=16000, review=385, eval_steps=[0, 16000, 16385]),
                                      dict(corpus='dclm'), dict(corpus='dclm_extra')])
def test_invalid_ranges_and_corpus_rejected(overrides):
    with pytest.raises(AssertionError):
        train.validate_config(e2e_config(**overrides))


def test_manifest_requires_pinned_digest_source_and_ranges():
    cfg = e2e_config()
    sealed = manifest()
    train.verify_corpus_manifest(cfg, sealed, E2E_SHA)
    with pytest.raises(AssertionError, match='wrong dclm_e2e manifest SHA256'):
        train.verify_corpus_manifest(cfg, sealed, train.sae.EXTRA_CORPUS_SHA256)
    wrong = deepcopy(sealed)
    wrong['ranges']['e2e_dev']['stop'] += 1
    with pytest.raises(AssertionError, match='manifest ranges'):
        train.verify_corpus_manifest(cfg, wrong, E2E_SHA)
    for wrong in (dict(sealed, source=dict(previous_manifest_sha256='0' * 64)),
                  dict(sealed, id=train.sae.EXTRA_CORPUS_ID)):
        with pytest.raises(AssertionError):
            train.verify_corpus_manifest(cfg, wrong, E2E_SHA)


def test_legacy_config_and_manifest_keep_original_binding():
    cfg = config()
    sae = train.sae
    train.validate_config(cfg)
    assert train.corpus_path(cfg) == sae.EXTRA_CORPUS
    assert train.corpus_reserved_end(cfg) == sae.EXTRA_TRAIN[0]
    ranges = {name: dict(start=lo, stop=hi) for name, (lo, hi) in (
        ('original_train', (0, sae.EXTRA_TRAIN[0])),
        ('fresh_train', (sae.EXTRA_TRAIN[0], sae.EXTRA_DEV[1])), ('fresh_test', sae.EXTRA_VALIDATION))}
    legacy = dict(id=sae.EXTRA_CORPUS_ID, kind='natural', ranges=ranges)
    train.verify_corpus_manifest(cfg, legacy, sae.EXTRA_CORPUS_SHA256)
    with pytest.raises(AssertionError, match='wrong dclm_extra manifest SHA256'):
        train.verify_corpus_manifest(cfg, legacy, E2E_SHA)


def test_preflight_reads_only_requested_configs_and_refuses_mixed_corpora(tmp_path):
    def read(path):
        return json.loads(path.read_text())

    u = SimpleNamespace(ROOT=tmp_path, read=read)
    for tag, corpus in (('fresh', 'dclm_e2e'), ('old', 'dclm_extra'), ('unrelated', 'unknown')):
        run = tmp_path / 'analysis' / tag
        run.mkdir(parents=True)
        (run / 'config.json').write_text(json.dumps(dict(corpus=corpus)))
    assert report.requested_corpus(u, ['fresh']) == train.E2E_CORPUS
    assert report.requested_corpus(u, ['old']) == train.sae.EXTRA_CORPUS
    with pytest.raises(AssertionError, match='mixed continuation corpora'):
        report.requested_corpus(u, ['old', 'fresh'])
    with pytest.raises(AssertionError, match='invalid E1 corpus'):
        report.requested_corpus(u, ['unrelated'])


def test_replay_rejects_wrong_input_ledger_and_runtime_digest(tmp_path):
    sae = train.sae
    u = SimpleNamespace(ROOT=tmp_path, sha=lambda path: '0' * 64)
    binding = dict(manifest_sha256=E2E_SHA, files=dict.fromkeys(train.CORPUS_FILES, 'a' * 64))
    arm = dict(cfg=e2e_config(), refs=dict(inputs={train.N8E: {}, sae.ORIGINAL_CORPUS: {}, sae.EXTRA_CORPUS: {}}))
    with pytest.raises(AssertionError):
        report.verify_inputs(u, arm, {})
    arm['refs']['inputs'][train.E2E_CORPUS] = binding
    with pytest.raises(AssertionError):
        report.verify_inputs(u, arm, {})
    del arm['refs']['inputs'][sae.EXTRA_CORPUS]
    with pytest.raises(AssertionError, match='inputs/dclm_e2e/manifest.json'):
        report.load_corpus(u, arm)
