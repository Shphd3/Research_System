"""Audit sealed E1 continuations and compare their document-level losses."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

from e1_model import (CUE_READ_GATES, FFN_CONTEXT_WIDTH, FFN_PAIR_WIDTH, QUERY_EXCLUSION_DEFINITION, query_exclusion_dim,
                      active_gate_inputs, reuse_gate_size)
import e1_train as trainer
import e10_write
import e9_task
import nat_report as nr


data, sae = trainer.data, trainer.sae
MODES = ('standard', 'continuous', 'split')
PAIRS = (('split', 'continuous'), ('split', 'standard'), ('continuous', 'standard'))
VARIABLE = {'mode', 'lr', 'adapter_lr', 'spread', 'offset', 'cut', 'public', 'stride', 'advantage_scale',
            'path_grad', 'gain_side', 'path_only', 'residual_rank', 'write_method', 'ffn_context',
            'exclude_query', 'mass_rule', 'gate_signal', 'reuse_gate', 'router_credit', 'ffn_write', 'ffn_velocity',
            'head_write', 'focus', 'q_fallback', 'detail_write', *trainer.ROW_OPTIONS} | trainer.PROJECTION_SCALES | trainer.CREDIT_OPTIONS | trainer.TRANSFER_OPTIONS | trainer.TASK_OPTIONS
VARIABLE.add('query_basis')
SEED, DRAWS = 121818, 4096
SELECT_STEPS = (32, 64, 96, 128)
TARGETS = (.005, .01, .02)
COMMON_MARGIN = .005
COUNTERS = (*nr.EXPOSURES, *trainer.PROBE_COUNTS)
TIMES = ('update_cuda_seconds', 'update_wall_seconds')
PARAMETERS = ('total', 'trainable', 'base_total', 'adapter_total', 'nominal_selected_private', 'nominal_selected_public')
LEGACY_Q_FALLBACK_EVENT_TAGS = frozenset(('e93c', 'e93t', 'e93b', 'e93s'))
LEGACY_Q_FALLBACK_TRAIN_SHA256 = 'fc179516370c3982888fc365142b9e8dac551cfed57e6c6ee912b2b0681d003c'


def close(actual, expected, *, atol=1e-10, rtol=1e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def open_arm(u, tag):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_e1_continuation'
    u.check_files(root, manifest['files'])
    cfg, settings, refs = (u.read(root / name) for name in ('config.json', 'settings.json', 'references.json'))
    trainer.validate_config(cfg)
    assert cfg == settings['config'] and settings == manifest['settings'] and refs == manifest['references']
    assert refs['inputs'] == u.read(root / 'inputs.json')
    assert refs['stream_sha256'] == manifest['files']['stream.json']
    assert manifest['access_sha256'] == manifest['files']['access.json']
    assert (refs['parent_step'], refs['parent_tokens']) == (trainer.PARENT_STEPS, trainer.PARENT_TOKENS)
    assert settings['start_logits_exact'] is True and settings['balance'] == trainer.BALANCE
    if 'mass_rule' in cfg:
        assert {'e16_nested.py', 'test_e16_route.py'} <= {Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in ('ffn_proxy', 'ffn_gain'):
        assert {'e1_model.py', 'e1_train.py', 'test_e22_router.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.PAIR_REUSE_GATES:
        assert {'e1_model.py', 'e1_train.py', 'test_e29_pair.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.HISTORY_QUERY_GATES:
        required = {'e1_model.py', 'e1_train.py', 'test_e30_history.py'}
        if cfg['reuse_gate'] == 'query_seen_bias':
            required.add('test_e30_bias.py')
        assert required <= {Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.WEIGHT_REUSE_GATES:
        assert {'e1_model.py', 'e1_train.py', 'test_e31_weight.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.RELATIVE_REUSE_GATES:
        assert {'e1_model.py', 'e1_train.py', 'test_e32_relative.py'} <= {
            Path(source).name for source in manifest['sources']}
    if 'ffn_execution' in cfg:
        assert {'e32_sparse.py', 'test_e32_sparse.py', 'test_e32_execution.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.VECTOR_GATES:
        assert {'e1_model.py', 'e1_train.py', 'test_e33_gate.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.SUPPLY_GATES:
        assert {'e1_model.py', 'e1_train.py', 'test_e34_supply.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.CHOICE_GATES:
        assert {'e1_model.py', 'e1_train.py', 'test_e35_choice.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.HISTORY_FFN_GATES:
        assert {'e1_model.py', 'e1_train.py', 'test_e36_history.py'} <= {
            Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.CONTEXT_FFN_GATES:
        required = {'e1_model.py', 'e1_train.py', 'e32_sparse.py', 'test_e38_context.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['reuse_gate'] == trainer.reuse_gate_settings(cfg)
        assert settings['ffn_execution'] == trainer.ffn_execution_settings(cfg)
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if 'router_credit' in cfg:
        assert settings['router_credit'] == trainer.router_credit_settings(cfg)
        assert settings['probe'] == trainer.ROUTER_CREDIT_PROBE
        assert {'e1_train.py', 'test_e37_credit.py'} <= {Path(source).name for source in manifest['sources']}
    else:
        assert 'router_credit' not in settings
    if cfg.get('reuse_gate') in trainer.PART_GATES:
        required = {'e1_model.py', 'e1_train.py', 'e32_sparse.py', 'e39_parts.py', 'test_e39_parts.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['reuse_gate'] == trainer.reuse_gate_settings(cfg)
        assert settings['ffn_execution'] == trainer.ffn_execution_settings(cfg)
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if cfg.get('reuse_gate') in trainer.ALL_RECALL_GATES:
        required = {'e1_model.py', 'e1_train.py', 'e32_sparse.py'}
        if cfg['reuse_gate'] in trainer.SOFT_MATCH_GATES:
            required.update(('e53_match.py', 'test_e53_match.py'))
            if cfg['reuse_gate'] in trainer.PRECISION_GATES:
                required.update(('e54_precision.py', 'test_e54_precision.py'))
            if cfg['reuse_gate'] in trainer.SOFT_WRITE_GATES:
                required.update(('test_e55_write.py', 'test_e1_model.py'))
            if cfg['reuse_gate'] in trainer.SEPARATE_GATES:
                required.update(('test_e57_separate.py', 'test_e1_model.py', 'test_e20_reuse.py',
                                 'test_e5_objective.py'))
            if cfg['reuse_gate'] in trainer.KEY_STEER_GATES:
                required.update(('e60_keys.py', 'test_e60_keys.py', 'test_e1_model.py',
                                 'test_e20_reuse.py', 'test_e5_objective.py'))
            if cfg['reuse_gate'] in trainer.EVIDENCE_FFN_GATES:
                required.update(('e65_evidence.py', 'test_e65_evidence.py', 'test_e1_model.py', 'test_e20_reuse.py'))
            if cfg['reuse_gate'] in trainer.DEMAND_GATES:
                required.update(('e67_demand.py', 'test_e67_demand.py', 'test_e1_model.py', 'test_e20_reuse.py',
                                 'test_e5_objective.py'))
            if cfg['reuse_gate'] in trainer.SCORE_GATES:
                required.update(('e64_score.py', 'test_e64_score.py', 'e60_keys.py', 'test_e1_model.py',
                                 'test_e20_reuse.py', 'test_e5_objective.py'))
        else:
            required.update(('e40_recall.py', 'test_e40_recall.py'))
            if cfg['reuse_gate'] in trainer.CONTEXT_READ_GATES:
                required.add('test_e42_context.py')
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['reuse_gate'] == trainer.reuse_gate_settings(cfg)
        assert settings['ffn_execution'] == trainer.ffn_execution_settings(cfg)
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if cfg.get('reuse_gate') == 'rec_half':
        assert 'test_e44_eval.py' in {Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') == 'rec_match_half':
        required = {'test_e42_context.py', 'test_e48_eval.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
    if cfg.get('reuse_gate') in trainer.FEATURE_GATES:
        required = {'e1_model.py', 'e1_train.py', 'e32_sparse.py', 'e50_feature.py', 'test_e50_feature.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['reuse_gate'] == trainer.reuse_gate_settings(cfg)
        assert settings['ffn_execution'] == trainer.ffn_execution_settings(cfg)
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if cfg.get('reuse_gate') in trainer.MASS_GATES:
        required = {'e1_model.py', 'e1_train.py', 'e32_sparse.py', 'test_e41_mass.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['reuse_gate'] == trainer.reuse_gate_settings(cfg)
        assert settings['ffn_execution'] == trainer.ffn_execution_settings(cfg)
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if cfg.get('reuse_gate') in trainer.COMPLEMENT_GATES:
        required = {'e1_model.py', 'e1_train.py', 'e32_sparse.py', 'e52_complement.py', 'test_e52_complement.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['reuse_gate'] == trainer.reuse_gate_settings(cfg)
        assert settings['ffn_execution'] == trainer.ffn_execution_settings(cfg)
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if cfg.get('reuse_gate') in trainer.ACTIVE_GATES:
        required = {'e1_model.py', 'e1_train.py', 'e32_sparse.py', 'test_e56_route.py',
                    'test_e1_model.py', 'test_e20_reuse.py', 'test_e5_objective.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['reuse_gate'] == trainer.reuse_gate_settings(cfg)
        assert settings['ffn_execution'] == trainer.ffn_execution_settings(cfg)
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if 'ffn_write' in cfg:
        required = {'e1_train.py', 'e32_sparse.py', 'e51_write.py', 'test_e51_write.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['ffn_write'] == trainer.ffn_write_settings(cfg)
    else:
        assert 'ffn_write' not in settings
    if 'ffn_velocity' in cfg:
        required = {'e1_train.py', 'e32_sparse.py', 'e66_velocity.py', 'test_e66_velocity.py', 'test_e66_train.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['ffn_velocity'] == trainer.ffn_velocity_settings(cfg)
    else:
        assert 'ffn_velocity' not in settings
    if cfg.get('mix_credit') in trainer.ECHO_ADJUST_METHODS:
        assert {'e1_train.py', 'test_e63_adjust.py'} <= {Path(source).name for source in manifest['sources']}
        assert settings['credit'] == trainer.credit_settings(cfg)
        assert settings['credit_definition'] == trainer.echo_adjust_definition(cfg['mix_credit'])
    if cfg.get('mix_credit') in trainer.e82_policy.METHODS:
        required = {'e1_train.py', 'e1_report.py', 'e82_policy.py', 'test_e82_policy.py',
                    'test_e76_focus.py', 'test_e77_query.py'}
        assert required <= {Path(source).name for source in manifest['sources']}
        assert settings['policy_credit'] == trainer.e82_policy.settings(cfg)
    if 'head_write' in cfg:
        assert {'e1_train.py', 'test_e75_head.py'} <= {Path(source).name for source in manifest['sources']}
    else:
        assert 'head_write' not in settings
    if 'focus' in cfg:
        required = {'e76_focus.py', 'test_e76_focus.py'}
        if trainer.query_teacher(cfg) is not None:
            required.add('test_e77_query.py')
        if 'part' in cfg['focus']:
            required.add('test_e79_component.py')
        if 'writer' in cfg['focus']:
            required.update(('e81_write.py', 'test_e81_write.py'))
        assert required <= {Path(source).name for source in manifest['sources']}
        record = settings['focus']
        assert cfg['focus'] == {key: record[key] for key in cfg['focus']}
        assert record['optimizer_steps'] == cfg['mix'] + cfg['review']
    else:
        assert 'focus' not in settings
    if 'ffn_split' in cfg:
        assert {'e86_split.py', 'test_e86_split.py', 'e32_sparse.py'} <= {
            Path(source).name for source in manifest['sources']}
    if 'credit_path' in cfg:
        assert {'e89_credit.py', 'test_e89_credit.py'} <= {Path(source).name for source in manifest['sources']}
        assert settings['credit_path'] == trainer.e89_credit.settings(cfg)
    else:
        assert 'credit_path' not in settings
    if 'q_fallback' in cfg:
        assert {'e93_fallback.py', 'test_e93_fallback.py', 'e76_focus.py', 'e1_train.py', 'e1_report.py'} <= {
            Path(source).name for source in manifest['sources']}
        assert settings['q_fallback']['method'] == cfg['q_fallback']
        assert settings['q_fallback']['optimizer_steps'] == cfg['mix']
    else:
        assert 'q_fallback' not in settings
    if 'detail_write' in cfg:
        assert {'e94_detail.py', 'test_e94_detail.py', 'e1_train.py', 'e1_report.py'} <= {
            Path(source).name for source in manifest['sources']}
        assert settings['detail_write']['method'] == cfg['detail_write']
    else:
        assert 'detail_write' not in settings
    if 'query_basis' in cfg:
        assert {'e95_signed.py', 'test_e95_signed.py', 'e76_focus.py', 'e1_train.py', 'e1_report.py'} <= {
            Path(source).name for source in manifest['sources']}
        assert settings['query_basis'] == trainer.e95_signed.settings(cfg)
    else:
        assert 'query_basis' not in settings
    for source, sha in manifest['sources'].items():
        assert manifest['files'][f'src/{Path(source).name}'] == sha
    finish = u.read(root / 'finish.json')
    assert finish['checkpoint_reload_exact'] is True and finish['checkpoints'] == {
        name: manifest['files'][name] for name in ('mix.pt', 'final.pt')}
    before, after = (finish[f'base_blocks_{mark}'] for mark in ('before', 'after'))
    assert before.keys() == after.keys() and before and all(before[key] != after[key] for key in before)
    assert u.sha(path) == digest
    arm = dict(tag=tag, root=root, cfg=cfg, refs=refs, finish=finish, manifest_sha256=digest,
               stream=u.read(root / 'stream.json'), budget=u.read(root / 'budget.json'))
    if 'q_fallback' in cfg:
        # check_files above verified the archived bytes against this manifest entry.
        arm['trainer_source_sha256'] = manifest['files']['src/e1_train.py']
    return arm


def compare_design(arms, select):
    first = arms[0]['cfg']
    design = {key: value for key, value in first.items() if key not in VARIABLE | {'lm', 'seed'}}
    groups = {}
    for arm in arms:
        cfg = arm['cfg']
        assert {key: value for key, value in cfg.items() if key not in VARIABLE | {'lm', 'seed'}} == design
        groups.setdefault(cfg['lm'], []).append(arm)
    fingerprints = set()
    for group in groups.values():
        expected = group[0]
        for arm in group:
            assert {key: value for key, value in arm['cfg'].items() if key not in VARIABLE} == {
                key: value for key, value in expected['cfg'].items() if key not in VARIABLE}
            assert arm['refs'] == expected['refs']
        counts = Counter(arm['cfg']['mode'] for arm in group)
        assert counts.keys() == set(MODES) and len(set(counts.values())) == 1
        assert select or counts[MODES[0]] == 1
        fingerprint = expected['refs']['base_fingerprint']
        assert fingerprint not in fingerprints
        fingerprints.add(fingerprint)
    if select:
        assert len(groups) == 1 and set(SELECT_STEPS) <= set(first['eval_steps']) and SELECT_STEPS[-1] <= first['mix']
    return groups


def requested_corpus(u, tags):
    """Use only the requested runs' corpus declarations to select strict assets."""
    paths = {trainer.corpus_path(u.read(u.ROOT / 'analysis' / tag / 'config.json')) for tag in tags}
    assert len(paths) == 1, 'mixed continuation corpora'
    corpus, = paths
    return corpus


def requested_parents(u, tags):
    """Select distinct parent assets in requested run order."""
    return tuple(dict.fromkeys(trainer.parent_asset(u.read(u.ROOT / 'analysis' / tag / 'config.json'))
                               for tag in tags))


def verify_inputs(u, arm, checked):
    refs, cfg = arm['refs'], arm['cfg']
    ledger = refs['inputs']
    asset, files = trainer.parent_asset(cfg), trainer.parent_files(cfg)
    assert ledger.keys() == {asset, sae.ORIGINAL_CORPUS, trainer.corpus_path(cfg)}
    nr.verify_upstream(u, {str(u.ROOT / key): value for key, value in ledger.items()}, checked)
    parent = ledger[asset]
    assert parent['files'].keys() == set(files)
    root = u.ROOT / asset
    path = root / 'manifest.json'
    manifest = u.read(path)
    assert parent['files'] == {name: manifest['files'][name] for name in files}
    config, metrics = trainer.read_parent(u, root, manifest, cfg, ledger[sae.ORIGINAL_CORPUS]['manifest_sha256'])
    assert metrics['final'] == refs['base_fingerprint']
    assert u.sha(path) == parent['manifest_sha256']
    arch = config['arch']
    if 'head_write' in cfg:
        spec = cfg['head_write']
        assert spec['layer'] < arch['depth'] and spec['head'] < arch['heads']
    if 'focus' in cfg:
        spec = cfg['focus']
        assert spec['layer'] < arch['depth'] and spec['head'] < arch['heads']
    if 'q_fallback' in cfg:
        assert arch['depth'] == 6 and arch['dim'] == 256
    if 'detail_write' in cfg:
        assert (arch['depth'], arch['heads'], arch['experts']) == (6, 4, 4)
    if 'query_basis' in cfg:
        assert (arch['depth'], arch['heads'], arch['experts'], arch['dim']) == (6, 4, 4, 256)
    return arch


def load_corpus(u, arm):
    """Open arrays from the corpus binding already checked by verify_inputs."""
    cfg = arm['cfg']
    corpus = trainer.corpus_path(cfg)
    binding = arm['refs']['inputs'][corpus]
    assert set(trainer.CORPUS_FILES) <= binding['files'].keys()
    root = u.ROOT / corpus
    path = root / 'manifest.json'
    digest = u.sha(path)
    assert digest == binding['manifest_sha256'], path
    trainer.verify_corpus_manifest(cfg, u.read(path), digest)
    assert u.sha(path) == digest, path
    return tuple(np.load(root / name, mmap_mode='r', allow_pickle=False) for name in trainer.CORPUS_FILES)


def shared_data(u, arm):
    cfg = arm['cfg']
    train, index, groups = load_corpus(u, arm)
    reserved_end = trainer.corpus_reserved_end(cfg)
    pools, spans, dedup = data.select_documents(train, index, cfg, reserved_end=reserved_end)
    identity = {key: dict(span=list(spans[key]), sha256=u.digest(*pair)) for key, pair in pools.items()}
    identity.update(deduplication=dedup, reserved_end=reserved_end)
    assert identity == arm['stream']
    words, ids = pools['test']
    masks = data.test_masks(words, groups, batch=cfg['batch'])
    counts = np.stack([masks[name].sum(-1) for name in nr.BUCKETS], axis=-1)
    return identity, pools['train'][0], groups, np.arange(*spans['test']), ids, counts


def parameter_counts(arch, mode, *, residual_rank=None, ffn_context=None, reuse_gate=None, focus=None,
                     ffn_split=None, q_fallback=None):
    if reuse_gate == 'rec_match_half':
        reuse_gate = 'rec_match'
    d, h, e, layers, v = (arch[key] for key in ('dim', 'hidden', 'experts', 'depth', 'vocab'))
    base = 2 * v * d + d + layers * (2 * d + 4 * d * d + e * d + 2 * e * d * h)
    core_active = base - layers * (e - 2) * 2 * d * h
    gate = (4 * d + 4) * layers
    if ffn_context is not None:
        assert e == 4 and residual_rank is not None
        gate += (layers - 1) * FFN_CONTEXT_WIDTH * trainer.ROUTES
    if reuse_gate in trainer.ACTIVE_GATES:
        assert mode == 'continuous' and e == trainer.ROUTES
        inputs = active_gate_inputs(reuse_gate, d, h)
        selected = e * (inputs + 1) * layers
        adapter = e * selected
        return dict(total=base + adapter, trainable=base + adapter, base_total=base, adapter_total=adapter,
                    nominal_selected_private=core_active + selected, nominal_selected_public=core_active + selected)
    if reuse_gate is not None:
        gate_inputs = d + (reuse_gate in CUE_READ_GATES)
        adapter = reuse_gate_size(reuse_gate, arch['heads'], e) * (gate_inputs + 1) * layers
        if reuse_gate in trainer.EVIDENCE_FFN_GATES:
            adapter += e * (d + 1) * layers
        if reuse_gate in trainer.DEMAND_GATES:
            adapter += layers * (d + 5)
        if reuse_gate in trainer.PRECISION_GATES:
            adapter += 4 * (d + 5)
        if reuse_gate in trainer.SEPARATE_CONF_GATES:
            adapter += 2 * arch['heads'] * layers
    elif residual_rank is None:
        adapter = {'standard': 0, 'continuous': 8 * d, 'split': 7 * d + 4}[mode] * layers
        route = d * layers
    else:
        route = 2 * residual_rank * d * layers
        adapter = gate + 3 * route
    if focus is not None:
        counts = trainer.e76_focus.parameter_counts(focus['gate'], d, d // arch['heads'], part=focus.get('part'))
        adapter += counts['trainable_parameters']
    if ffn_split is not None:
        adapter += trainer.e86_split.parameter_count(d, e)
    if q_fallback is not None:
        adapter += trainer.e93_fallback.parameter_count(d)
    public = gate if mode == 'split' else adapter
    private = public + route if mode == 'split' else adapter
    return dict(total=base + adapter, trainable=base + adapter, base_total=base, adapter_total=adapter,
                nominal_selected_private=core_active + private, nominal_selected_public=core_active + public)


def audit_projection_settings(cfg, settings):
    targets = trainer.projection_targets(cfg)
    if not targets:
        assert not {'projection_rates', 'projection_scope'} & settings.keys()
        return {}
    expected = {key: float(np.float32(value)) for key, value in targets.items()}
    assert all(0. < value < np.inf for value in expected.values())
    assert settings['projection_scope'] == trainer.PROJECTION_SCOPE
    assert settings['projection_rates'] == expected
    return expected


def audit_query_exclusion(cfg, settings, arch):
    if 'exclude_query' not in cfg:
        assert 'query_exclusion' not in settings
        return
    record = settings['query_exclusion']
    assert record['method'] == cfg['exclude_query'] and record['definition'] == QUERY_EXCLUSION_DEFINITION
    dim = arch['dim']
    k = query_exclusion_dim(dim)
    for layer, row in zip(range(arch['depth']), record['layers'], strict=True):
        assert (row['layer'], row['k'], row['buffer_elements']) == (layer, k, k * dim)
        assert 0. <= row['energy_fraction'] <= 1. + 1e-12
        assert 0. <= row['build_seconds'] < np.inf
        assert re.fullmatch('[0-9a-f]{64}', row['sha256'])


def audit_private_count(top, positions, eligible_private, cut, *, legacy):
    logged = round(positions * sum(top[1:]))
    if cut <= .5:
        assert eligible_private <= logged
        return logged, 0
    # A private winner implies a public prior at most .5. With this cut,
    # every actual private winner is counted by the factual admission mask.
    shortfall = eligible_private - logged
    assert shortfall == 0 or (legacy and shortfall == 1), (eligible_private, logged, cut, legacy)
    return eligible_private, shortfall


def count_first_tail(x, y, keep, vocab_groups):
    """Recount by comparing each eligible gold token with its document prefix."""
    docs, offsets = np.nonzero(keep)
    targets = y[docs, offsets]
    tail = vocab_groups[targets] >= 2
    docs, offsets, targets = docs[tail], offsets[tail], targets[tail]
    visible = np.arange(x.shape[1]) <= offsets[:, None]
    seen = ((x[docs] == targets[:, None]) & visible).any(axis=1)
    return int((~seen).sum())


def count_echo(x, y, keep, method):
    """Independently recount selected receivers using the stored document batch."""
    docs, offsets = np.nonzero(keep)
    donors = (docs - 1) % len(x) if method == 'echo_roll' else docs
    prefix = x[donors]
    positions = np.arange(x.shape[1] - 1)
    earlier = positions < offsets[:, None]
    matches = ((prefix[:, :-1] == x[donors, offsets, None]) &
               (prefix[:, 1:] == y[donors, offsets, None]))
    return int((earlier & matches).any(axis=1).sum())


def audit_query(saved, cfg, phase, x, y, keep):
    teacher = trainer.query_teacher(cfg)
    if teacher is None:
        assert saved.keys().isdisjoint(trainer.QUERY_FIELDS)
        return {}
    fields = {key: int(saved[key]) if key == 'query_target_count' else float(saved[key])
              for key in trainer.QUERY_FIELDS}
    if phase == 'review' or teacher == 'ce':
        assert fields == dict.fromkeys(trainer.QUERY_FIELDS, 0)
        return fields
    assert keep.all()
    method = 'echo_roll' if teacher == 'shuffle' else 'echo_cut'
    count = count_echo(x, y, keep, method)
    assert fields['query_target_count'] == count
    raw, coefficient, weighted = (fields[key] for key in trainer.QUERY_LOSS_FIELDS)
    assert coefficient == trainer.QUERY_COEFFICIENT and 0. <= raw < np.inf
    assert weighted == coefficient * raw
    mass, positive_mass = fields['query_mass'], fields['query_weighted_target']
    # The FP32 softmax mass and reductions can round at the bounds.
    tolerance = 1e-6 * x.size
    assert 0. <= mass <= x.size + tolerance
    assert 0. <= positive_mass <= min(count, mass) + tolerance
    assert mass - positive_mass <= x.size - count + tolerance
    if count == 0:
        assert positive_mass == 0.
    return fields


def audit_focus_writer(saved, cfg, phase):
    keys = trainer.e81_write.FIELDS
    if 'focus' not in cfg or 'writer' not in cfg['focus']:
        assert saved.keys().isdisjoint(keys)
        return {}
    enabled, *metrics = keys
    fields = {enabled: int(saved[enabled]), **{key: float(saved[key]) for key in metrics}}
    assert fields[enabled] == int(phase == 'mix')
    method = cfg['focus']['writer']
    if phase == 'review' or method == 'same':
        assert all(fields[key] == 0. for key in metrics)
    else:
        mean, load, inner, norm = (fields[key] for key in metrics)
        assert np.isfinite([mean, load, inner, norm]).all()
        assert 0. <= mean <= 1. and norm >= 0.
        assert 0. <= load <= 1e-6 * (cfg['batch'] // 2)
        if method == 'align':
            assert inner >= -5e-6
        elif method == 'anti':
            assert inner <= 5e-6
    return fields


def audit_ffn_split(saved, cfg, phase, inputs, tails):
    split = trainer.e86_split
    if 'ffn_split' not in cfg:
        assert saved.keys().isdisjoint(split.FIELDS)
        return {}
    fields = {key: float(saved[key]) for key in split.FIELDS}
    if phase == 'review':
        assert fields == dict.fromkeys(split.FIELDS, 0)
        return fields
    assert fields['es_enabled'] == 1
    raw, coefficient, weighted = (fields[key] for key in split.LOSS_FIELDS)
    assert 0. <= raw < np.inf and coefficient == split.BCE_COEFFICIENT and weighted == raw * coefficient
    fraction = tails / inputs
    constant = -fraction * np.log(split.PRIOR) - (1. - fraction) * np.log1p(-split.PRIOR)
    base, mean, variance, top1, top2 = (fields[key] for key in split.STATS)
    close(base, constant, atol=5e-7, rtol=1e-6)
    assert 0. <= mean <= 1. and 0. <= variance <= mean * (1. - mean) + 1e-7
    for rate in (top1, top2):
        assert 0. <= rate <= 1.
        close(rate, round(rate * inputs) / inputs, atol=1e-7, rtol=0.)
    return fields


def audit_credit(saved, exposure, cfg, phase, *, batch=None):
    policy = trainer.e82_policy
    policy_enabled = cfg.get('mix_credit') in policy.METHODS
    if not policy_enabled:
        assert saved.keys().isdisjoint(policy.FIELDS)
    if not cfg.keys() & trainer.CREDIT_OPTIONS:
        assert not saved.keys() & set(trainer.CREDIT_FIELDS)
        return {}
    raw, coefficient, weighted = (float(saved[key]) for key in trainer.CREDIT_FIELDS[:3])
    denominator, count = (int(saved[key]) for key in trainer.CREDIT_FIELDS[3:])
    assert np.isfinite([raw, coefficient, weighted]).all()
    method, expected = trainer.credit_spec(cfg, phase)
    assert coefficient == expected and weighted == raw * coefficient
    assert denominator == exposure['answers'] and denominator > 0
    if method == 'within_common':
        assert count == denominator and exposure['tails'] == 0
        # The review correction subtracts two FP32 CE reductions.
        assert raw <= 5e-6 and float(saved['ce']) + raw >= -5e-6
    elif method in trainer.ECHO_ADJUST_METHODS:
        x, y, keep, _ = batch
        donor = np.roll(x, 1, axis=0) if method == 'echo_adjust_roll' else x
        assert count == count_echo(donor, y, keep, 'echo_cut')
    elif method in trainer.ECHO_CREDIT_METHODS:
        x, y, keep, _ = batch
        assert count == count_echo(x, y, keep, method)
        if count in (0, denominator):
            assert raw == 0.
    elif method in trainer.FIRST_CREDIT_METHODS:
        assert count == count_first_tail(*batch) and raw >= 0. and (count or raw == 0.)
    elif method == 'policy_frequency':
        assert 0 <= count == exposure['tails'] <= denominator and raw >= 0. and (count or raw == 0.)
    elif method in policy.METHODS:
        assert count == denominator and raw >= 0.
    elif method is not None:
        assert count == exposure['tails'] and raw >= 0. and (count or raw == 0.)
    else:
        assert raw == 0. and count == 0
    fields = dict(zip(trainer.CREDIT_FIELDS, (raw, coefficient, weighted, denominator, count), strict=True))
    if policy_enabled:
        metrics = {key: float(saved[key]) for key in policy.FIELDS}
        mass, observed, multiplier = metrics.values()
        if phase == 'review':
            assert mass == observed == multiplier == 0.
        else:
            tolerance = 1e-6
            assert 0. <= mass <= 1. + tolerance and 0. <= observed <= 1. + tolerance
            assert 0. <= multiplier <= 1. + tolerance
            close(multiplier, coefficient * observed / max(mass, policy.MASS_FLOOR), atol=1e-7, rtol=1e-6)
            if method == 'policy_frequency':
                close(observed, count / denominator, atol=1e-7)
            elif method == 'policy_uncertain':
                lower = 1. / (1 + policy.UNCERTAINTY_SCALE) - tolerance
                assert mass >= lower and observed >= lower
            else:
                assert mass == observed == 1. and raw == float(saved['ce'])
        fields.update(metrics)
    return fields


def audit_transfer(saved, cfg, step, prior_bank_steps, inputs):
    if 'transfer_method' not in cfg:
        assert not saved.keys() & set(trainer.TRANSFER_FIELDS)
        return {}
    fields = {key: float(saved[key]) for key in trainer.TRANSFER_FIELDS if key not in trainer.TRANSFER_COUNTS}
    fields.update({key: int(saved[key]) for key in trainer.TRANSFER_COUNTS})
    assert np.isfinite(list(fields.values())).all()
    layer = (step - 1) % len(prior_bank_steps)
    eligible = int(saved[f'factual_l{layer}_eligible'])
    clock = prior_bank_steps[layer]
    supervised = eligible if clock else 0
    assert fields['transfer_layer'] == layer and fields['transfer_clock'] == clock
    assert fields['transfer_eligible'] == eligible and 0 <= eligible <= inputs
    assert fields['transfer_supervised'] == supervised
    assert fields['transfer_supervised_fraction'] == supervised / inputs
    raw, coefficient, weighted = (fields[key] for key in trainer.TRANSFER_LOSS)
    assert coefficient == cfg['transfer_coefficient'] and raw >= 0. and weighted >= 0.
    close(weighted, coefficient * raw, atol=1e-10, rtol=2e-7)
    assert all(0. <= fields[key] <= 1. for key in ('transfer_acc', 'transfer_null_acc', 'transfer_agree'))
    assert fields['transfer_oracle'] >= 0.
    if not supervised:
        assert raw == weighted == 0. and all(fields[key] == 0. for key in trainer.TRANSFER_DIAGNOSTICS)
    return fields


def audit_task(saved, cfg, phase, depth, x, y, vocab_groups):
    if 'task_method' not in cfg:
        assert not saved.keys() & set(e9_task.TASK_FIELDS)
        return {}
    fields = {key: (float(saved[key]) if key in e9_task.TASK_LOSS_FIELDS else int(saved[key]))
              for key in e9_task.TASK_FIELDS}
    coefficient = cfg['task_coefficient']
    if phase == 'review':
        assert fields == e9_task.zero_fields(coefficient)
        return fields
    masks = data.test_masks(np.concatenate((x, y[:, -1:]), axis=1), vocab_groups, batch=cfg['batch'])
    expected_counts = [int(masks[name].sum()) for name in e9_task.TASK_CLASSES]
    assert sum(expected_counts) == x.size and fields['task_depth'] == depth
    for count, count_key, hit_key, null_key in zip(expected_counts, e9_task.TASK_COUNT_FIELDS,
                                                     e9_task.TASK_HIT_FIELDS, e9_task.TASK_NULL_HIT_FIELDS, strict=True):
        assert fields[count_key] == count
        assert 0 <= fields[hit_key] <= count * depth and 0 <= fields[null_key] <= count * depth
    raw, recorded, weighted = (fields[key] for key in e9_task.TASK_LOSS_FIELDS)
    assert recorded == coefficient and 0. <= raw < np.inf and 0. <= weighted < np.inf
    close(weighted, coefficient * raw, atol=1e-10, rtol=2e-7)
    return fields


def audit_write(saved, cfg, phase, x, y, vocab_groups):
    if 'write_method' not in cfg:
        assert not saved.keys() & set(e10_write.WRITE_FIELDS)
        return {}
    decimal = ('write_loss', *e10_write.WRITE_GRAD_FIELDS)
    fields = {key: (float(saved[key]) if key in decimal else int(saved[key])) for key in e10_write.WRITE_FIELDS}
    if phase == 'review':
        assert fields == e10_write.zero_fields()
        return fields
    masks = data.test_masks(np.concatenate((x, y[:, -1:]), axis=1), vocab_groups, batch=cfg['batch'])
    first, tail = int(masks['tail_first'].sum()), int(masks['tail'].sum())
    assert fields['write_count'] == first > 0
    assert fields['write_tail'] == tail and fields['write_denominator'] == x.size
    selected_first = fields['write_first']
    if cfg['write_method'] == 'first':
        assert selected_first == first
    else:
        assert max(0, first - (tail - first)) <= selected_first <= first
    loss = fields['write_loss']
    cosine, original_norm, new_norm = (fields[key] for key in e10_write.WRITE_GRAD_FIELDS)
    assert all(0. <= value < np.inf for value in (loss, original_norm, new_norm))
    assert -1. - 1e-12 <= cosine <= 1. + 1e-12
    if not original_norm or not new_norm:
        assert cosine == 0.
    return fields


def audit_mass_fields(saved, cfg, step, depth, inputs):
    keys = trainer.mass_trace_fields(depth)
    if 'mass_rule' not in cfg:
        assert not saved.keys() & set(keys)
        return {}
    fields = {key: int(saved[key]) for key in keys}
    assert fields['mass_bootstrap'] == int(step == 1)
    for layer in range(depth):
        counts = [fields[key] for key in trainer.mass_group_columns(layer)]
        assert sum(counts) == inputs and min(counts) >= 0
        if step == 1:
            assert counts == [inputs, 0, 0, 0]
        if cfg['mode'] == 'split':
            top = [float(saved[f'k_l{layer}_route{group}_top1']) for group in range(trainer.ROUTES)]
            close(top, np.asarray(counts) / inputs, atol=1e-7)
    return fields


def audit_velocity(saved, cfg, step, phase, depth):
    keys = (*trainer.VELOCITY_COUNTS, *trainer.VELOCITY_VALUES)
    present = {key for key in saved if key.startswith('e66_')}
    if 'ffn_velocity' not in cfg:
        assert not present, 'trace and velocity config disagree'
        return {}
    assert present == set(keys), 'trace and velocity config disagree'
    mix = step <= cfg['mix']
    assert phase == ('mix' if mix else 'review')
    enabled = int(saved['e66_enabled'])
    assert enabled == int(mix)
    metrics = keys[1:]
    if not mix:
        assert all(saved[key] in ('', None) for key in metrics)
        return dict.fromkeys(metrics) | {'e66_enabled': 0}
    counts = {key: int(saved[key]) for key in trainer.VELOCITY_COUNTS}
    values = {key: float(saved[key]) for key in trainer.VELOCITY_VALUES}
    assert min(counts.values()) >= 0 and np.isfinite(list(values.values())).all()
    if step == 1:
        assert counts['e66_warmup'] == depth
        assert all(counts[key] == 0 for key in counts.keys() - {'e66_enabled', 'e66_warmup'})
        assert not any(values.values())
    else:
        v = trainer.e66_velocity
        sites = v.BATCH * v.SPAN // v.STRIDE
        no_pairs = counts['e66_no_pairs']
        matched, agree_n = counts['e66_matched'], counts['e66_agree_n']
        assert counts['e66_warmup'] == 0 and counts['e66_sampled'] == depth * sites
        assert sum(counts[f'e66_{key}'] for key in ('active', 'no_pairs', 'zero_grad', 'zero_teacher', 'collinear')) == depth
        assert matched % 2 == 0 and 2 * (depth - no_pairs) <= matched <= sites * (depth - no_pairs)
        assert 0 <= agree_n <= matched and 0. <= values['e66_agree'] <= 1.
        if agree_n:
            hits = values['e66_agree'] * agree_n
            assert abs(hits - round(hits)) <= 1e-9
        else:
            assert values['e66_agree'] == 0.
        assert -1. - 1e-12 <= values['e66_cos'] <= 1. + 1e-12
        if not (counts['e66_active'] or counts['e66_collinear']):
            assert values['e66_cos'] == 0.
        assert values['e66_teacher_rms'] >= 0. and (matched or values['e66_teacher_rms'] == 0.)
        error = values['e66_norm_error']
        assert 0. <= error <= 1e-6 * float(saved['base_grad_norm'])
        assert counts['e66_active'] or error == 0.
    return counts | values


def audit_head_write(saved, cfg, phase, settings):
    if 'head_write' not in cfg:
        assert saved.keys().isdisjoint(trainer.HEAD_WRITE_FIELDS)
        return {}
    fields = {key: int(saved[key]) for key in trainer.HEAD_WRITE_FIELDS}
    active = int(trainer.head_write_active(cfg['head_write'], phase))
    assert fields == dict(head_write_active=active, head_write_parameters=active * settings['parameters'])
    return fields


def audit_q_fallback(saved, cfg, phase, answers, tails):
    fallback = trainer.e93_fallback
    present = {key for key in saved if key.startswith('qf_')}
    if 'q_fallback' not in cfg:
        assert not present
        return {}
    assert present == set(fallback.FIELDS)
    result = {key: int(saved[key]) for key in fallback.COUNT_FIELDS}
    result.update({key: float(saved[key]) for key in fallback.LOSS_FIELDS})
    mix = phase == 'mix'
    teacher = mix and cfg['q_fallback'] in fallback.TEACHERS
    assert result['qf_train'] == int(mix) and result['qf_bce_enabled'] == int(teacher)
    raw, coefficient, weighted = (result[key] for key in fallback.LOSS_FIELDS)
    assert 0. <= raw < np.inf and coefficient == (fallback.BCE_COEFFICIENT if teacher else 0.)
    assert weighted == coefficient * raw and (teacher or raw == 0.)
    low, high, low_tail, low_common = (result[key] for key in fallback.COUNT_FIELDS[2:])
    assert min(low, high, low_tail, low_common) >= 0
    assert low + high == answers and low_tail + low_common == low
    assert low_tail <= tails and low_common <= answers - tails
    tolerance = 1e-6
    for group, n in (('low', low), ('high', high), ('low_tail', low_tail), ('low_common', low_common)):
        key = f'qf_{group}_a_mean'
        keys = (key, f'qf_{group}_a_second', f'qf_{group}_p_mean') if group in ('low', 'high') else (key,)
        if not n:
            assert all(saved[name] in ('', None) for name in keys)
            result.update(dict.fromkeys(keys))
            continue
        values = [float(saved[name]) for name in keys]
        result.update(zip(keys, values, strict=True))
        lower, upper = (.5, 1.125) if group == 'high' else (0., 1.25)
        mean = values[0]
        assert lower - tolerance <= mean <= upper + tolerance
        if len(values) == 3:
            second, p = values[1:]
            assert 0. <= p <= 1.
            assert mean ** 2 - tolerance <= second <= (lower + upper) * mean - lower * upper + tolerance
    if low:
        subtotal = sum(result[f'qf_low_{group}_a_mean'] * n for group, n in
                       (('tail', low_tail), ('common', low_common)) if n)
        close(result['qf_low_a_mean'], subtotal / low, atol=tolerance)
    return result


def trace_audit(arm, arch, train, vocab_groups):
    cfg = arm['cfg']
    with (arm['root'] / 'settings.json').open() as handle:
        settings = json.load(handle)
    projection_rates = audit_projection_settings(cfg, settings)
    head_write = None
    if 'head_write' in cfg:
        head_write = trainer.head_write_settings(cfg, dim=arch['dim'], heads=arch['heads'])
        assert settings['head_write'] == head_write
    else:
        assert 'head_write' not in settings
    if 'focus' in cfg:
        assert settings['focus'] == trainer.focus_settings(cfg, dim=arch['dim'], heads=arch['heads'])
    else:
        assert 'focus' not in settings
    if 'ffn_split' in cfg:
        assert settings['ffn_split'] == trainer.e86_split.settings(cfg, arch['dim'], arch['experts'])
    else:
        assert 'ffn_split' not in settings
    if 'q_fallback' in cfg:
        assert settings['q_fallback'] == trainer.e93_fallback.settings(cfg, arch['dim'])
    if 'detail_write' in cfg:
        record = settings['detail_write']
        axes = {key: record[key] for key in ('axis_sha256', 'gram_eigenvalues', 'axis_wall_seconds')}
        assert set(axes['axis_sha256']) == {'pc', 'random'}
        assert all(re.fullmatch('[0-9a-f]{64}', digest) for digest in axes['axis_sha256'].values())
        top, second = axes['gram_eigenvalues']
        assert 0. <= second < top < np.inf and 0. <= axes['axis_wall_seconds'] < np.inf
        assert record == trainer.e94_detail.settings(cfg, axes, arch['hidden'], arch['dim'], arch['experts'])
    audit_query_exclusion(cfg, settings, arch)
    for option, key, expected in (('row_source', 'row_update', trainer.row_update_settings),
                                   ('reuse_gate', 'reuse_gate', trainer.reuse_gate_settings),
                                   ('ffn_execution', 'ffn_execution', trainer.ffn_execution_settings),
                                   ('ffn_write', 'ffn_write', trainer.ffn_write_settings),
                                   ('ffn_velocity', 'ffn_velocity', trainer.ffn_velocity_settings)):
        if option in cfg:
            assert settings[key] == expected(cfg)
        else:
            assert key not in settings
    if 'ffn_execution' in cfg:
        assert settings['budget'] == trainer.selected_ffn_budget(cfg)
    if 'gate_signal' in cfg and 'reuse_gate' not in cfg:
        assert settings['gate_signal'] == trainer.gate_signal_settings(cfg)
    else:
        assert 'gate_signal' not in settings
    if 'mass_rule' in cfg:
        assert settings['mass_rule'] == trainer.mass_settings(cfg)
    else:
        assert 'mass_rule' not in settings
    if cfg.keys() & trainer.CREDIT_OPTIONS:
        assert settings['credit'] == trainer.credit_settings(cfg)
    else:
        assert 'credit' not in settings
    if cfg.get('mix_credit') in trainer.ECHO_ADJUST_METHODS:
        assert settings['credit_definition'] == trainer.echo_adjust_definition(cfg['mix_credit'])
    elif cfg.get('mix_credit') in trainer.ECHO_CREDIT_METHODS:
        assert settings['credit_definition'] == trainer.echo_credit_definition(cfg['mix_credit'])
    if cfg.get('mix_credit') in trainer.e82_policy.METHODS:
        policy = trainer.e82_policy.settings(cfg)
        assert settings['policy_credit'] == policy and settings['credit_definition'] == policy['objective']
    else:
        assert 'policy_credit' not in settings
    if cfg.get('mix_credit') in trainer.FIRST_E23_METHODS:
        assert settings['first_credit'] == trainer.first_e23_settings(cfg['mix_credit'])
    else:
        assert 'first_credit' not in settings
    if 'transfer_method' in cfg:
        assert settings['transfer'] == {key: cfg[key] for key in trainer.TRANSFER_OPTIONS}
    else:
        assert 'transfer' not in settings
    if 'task_method' in cfg:
        assert settings['task'] == {key: cfg[key] for key in trainer.TASK_OPTIONS}
        assert tuple(settings['task_classes']) == e9_task.TASK_CLASSES
    else:
        assert not settings.keys() & {'task', 'task_classes'}
    if 'write_method' in cfg:
        assert settings['write_method'] == cfg['write_method'] and settings['write_seed'] == e10_write.WRITE_SEED
    else:
        assert not settings.keys() & {'write_method', 'write_seed'}
    depth, experts = arch['depth'], arch['experts']
    split = cfg['mode'] == 'split'
    path_only = 'path_only' in cfg
    probing = split and not path_only
    legacy = 'route_top1_source' not in settings
    if split and not legacy:
        assert settings['route_top1_source'] == 'log_gate'
    if 'gain_side' in cfg or 'gain_side' in settings:
        assert settings['gain_side'] == cfg.get('gain_side', 'query')
    if path_only:
        assert not legacy and settings['path_only'] is True and settings['probe_coefficient'] == 0.
    path_grad = cfg.get('path_grad')
    bank_steps = [0] * depth if path_grad is not None else None
    adapter_steps = [0] * depth if cfg['mode'] != 'standard' else []
    layer_totals = [dict.fromkeys(trainer.PROBE_COUNTS, 0) for _ in range(depth)]
    totals = dict.fromkeys(COUNTERS, 0)
    cumulative = [dict(step=0, **totals, base_steps=trainer.PARENT_STEPS, adapter_steps=list(adapter_steps),
                       update_cuda_seconds=0., update_wall_seconds=0.)]
    if bank_steps is not None:
        cumulative[0]['bank_steps'] = list(bank_steps)
    trace, routing = [], []
    ffn_fields = [f'ffn_l{i}_expert{j}_load' for i in range(depth) for j in range(experts)]
    for saved, (step, x, y, keep, exposure) in zip(nr.csv_rows(arm['root'] / 'trace.csv'),
                                                 data.updates(train, vocab_groups, cfg), strict=True):
        phase = 'mix' if step <= cfg['mix'] else 'review'
        assert int(saved['step']) == step and saved['phase'] == phase
        assert all(int(saved[key]) == value for key, value in exposure.items())
        probes = dict.fromkeys(trainer.PROBE_COUNTS, 0)
        path_fields = {}
        layer, supervised, admitted = None, 0, 0
        if probing:
            cycle, layer = divmod(step - 1, depth)
            offset = cycle % cfg['stride']
            selected = keep[:, offset::cfg['stride']]
            sites, supervised = selected.size, int(selected.sum())
            admitted = int(saved['probe_admitted'])
            assert 0 <= admitted <= supervised and (int(saved['probe_layer']), int(saved['probe_offset'])) == (layer, offset)
            if path_grad is None and admitted:
                adapter_steps[layer] += 1
            probes.update(probe_sites=sites, probe_supervised=supervised, probe_admitted=admitted,
                          trial_positions=trainer.ROUTES * sites,
                          upper_trial_positions=trainer.ROUTES * sites * (depth - layer - 1))
            for key, value in probes.items():
                layer_totals[layer][key] += value
            if supervised:
                close(float(saved['probe_admitted_fraction']), admitted / supervised)
                for key in ('probe_mean_posterior_public', 'probe_disagreement'):
                    assert 0. <= float(saved[key]) <= 1.
                assert 0. <= float(saved['probe_mixture_nll']) < np.inf
            else:
                assert all(saved[key] == '' for key in ('probe_admitted_fraction', 'probe_mean_posterior_public',
                                                         'probe_disagreement', 'probe_mixture_nll'))
        else:
            assert all(saved[key] == '' for key in ('probe_raw', 'probe_layer', 'probe_offset', 'probe_admitted_fraction',
                                                     'probe_mean_posterior_public', 'probe_disagreement', 'probe_mixture_nll'))
        if split:
            any_write = admitted > 0
            for i in range(depth):
                mass, top = ([float(saved[f'k_l{i}_route{j}_{kind}']) for j in range(trainer.ROUTES)]
                             for kind in ('mass', 'top1'))
                assert all(0. <= value <= 1. for value in (*mass, *top))
                close([sum(mass), sum(top)], [1., 1.], atol=1e-6)
                shortfall, private_share = 0, sum(top[1:])
                if path_grad is not None:
                    eligible_key, private_key = f'factual_l{i}_eligible', f'factual_l{i}_eligible_private'
                    eligible, eligible_private = int(saved[eligible_key]), int(saved[private_key])
                    assert 0 <= eligible_private <= eligible <= x.size
                    private_count, shortfall = audit_private_count(top, x.size, eligible_private, cfg['cut'], legacy=legacy)
                    if shortfall:
                        private_share = private_count / x.size
                    gate, bank = trainer.path_writes(path_grad, eligible, eligible_private, admitted > 0 and i == layer)
                    adapter_steps[i] += int(gate)
                    bank_steps[i] += int(bank)
                    key = f'bank_l{i}_steps'
                    assert int(saved[key]) == bank_steps[i]
                    path_fields.update({eligible_key: eligible, private_key: eligible_private, key: bank_steps[i],
                                        f'adapter_l{i}_steps': adapter_steps[i]})
                    any_write |= gate or bank
                routing.append(dict(step=step, phase=phase, layer=i, inputs=x.size,
                                    private_top1_share=private_share, private_prior_mass=sum(mass[1:]),
                                    legacy_top1_private_shortfall=shortfall,
                                    probe_supervised=supervised if i == layer else 0,
                                    probe_admitted=admitted if i == layer else 0))
            assert (saved['adapter_grad_norm'] != '') == any_write
            if any_write:
                assert 0. <= float(saved['adapter_grad_norm']) < np.inf
        elif adapter_steps:
            assert 0. <= float(saved['adapter_grad_norm']) < np.inf
            adapter_steps = [step] * depth
        for key, value in {**exposure, **probes}.items():
            assert int(saved[key]) == value
            totals[key] += value
            assert int(saved[f'{key}_total']) == totals[key]
        base_steps = trainer.PARENT_STEPS + step
        assert int(saved['base_steps']) == base_steps
        assert [int(saved[f'adapter_l{i}_steps']) for i in range(len(adapter_steps))] == adapter_steps
        ce, aux, objective, norm = (float(saved[key]) for key in ('ce', 'aux', 'objective', 'base_grad_norm'))
        assert all(0. <= value < np.inf for value in (ce, aux, objective, norm))
        probe = float(saved['probe_raw']) if probing else 0.
        assert 0. <= probe < np.inf and (probes['probe_admitted'] or probe == 0.)
        advantage = 0.
        if 'advantage_scale' in cfg:
            advantage = float(saved['probe_advantage_raw'])
            assert 0. <= advantage < np.inf and (probes['probe_admitted'] or advantage == 0.)
            fields = {key: saved[f'probe_{key}'] for key in trainer.ADVANTAGE_METRICS}
            if probes['probe_supervised']:
                metrics = {key: float(value) for key, value in fields.items()}
                assert np.isfinite(list(metrics.values())).all()
                assert 0. <= metrics['any_private_win'] <= 1.
                assert min(metrics[key] for key in ('oracle_gain', 'prediction_mse', 'best_predicted_gain')) >= 0.
                assert all(metrics[key] <= metrics['oracle_gain'] + 1e-6 for key in
                           ('factual_gain', 'forced_private_gain', 'uniform_gain'))
            else:
                assert all(value == '' for value in fields.values())
            trace_fields = {'advantage': advantage}
        else:
            trace_fields = {}
        mass_fields = audit_mass_fields(saved, cfg, step, depth, x.size)
        credit = audit_credit(saved, exposure, cfg, phase, batch=(x, y, keep, vocab_groups))
        width_field = trainer.e89_credit.WIDTH_FIELD
        if 'credit_path' in cfg:
            width = int(saved[width_field])
            assert width == (int(np.count_nonzero(vocab_groups >= 2)) if credit['credit_count'] else 0)
            credit[width_field] = width
        else:
            assert width_field not in saved
        transfer = audit_transfer(saved, cfg, step, cumulative[-1].get('bank_steps'), x.size)
        weighted = credit['credit_weighted'] if credit else 0.
        if transfer:
            weighted += transfer['transfer_weighted']
        task = audit_task(saved, cfg, phase, depth, x, y, vocab_groups)
        if task:
            weighted += task['task_weighted']
        query = audit_query(saved, cfg, phase, x, y, keep)
        if query:
            weighted += query['query_weighted']
        split_fields = audit_ffn_split(saved, cfg, phase, x.size, exposure['tails'])
        if split_fields:
            if phase == 'mix':
                assert keep.all()
                if step == 1:
                    assert split_fields['es_top1_change'] == split_fields['es_top2_change'] == 0.
                    close(split_fields['es_p_mean'], trainer.e86_split.PRIOR, atol=1e-7)
                    close(split_fields['es_p_var'], 0., atol=1e-12)
                    close(split_fields['es_bce_raw'], split_fields['es_bce_base'], atol=5e-7)
            weighted += split_fields['es_bce_weighted']
        fallback = audit_q_fallback(saved, cfg, phase, exposure['answers'], exposure['tails'])
        if fallback:
            weighted += fallback['qf_bce_weighted']
        write = audit_write(saved, cfg, phase, x, y, vocab_groups)
        velocity = audit_velocity(saved, cfg, step, phase, depth)
        close(objective, ce + trainer.BALANCE * aux + probe + advantage + weighted, atol=5e-6, rtol=1e-6)
        loads = np.array([float(saved[key]) for key in ffn_fields]).reshape(depth, experts)
        assert ((0. <= loads) & (loads <= 1.)).all()
        close(loads.sum(-1), 1., atol=1e-6)
        gpu, wall = (float(saved[key]) for key in ('step_cuda_seconds', 'step_wall_seconds'))
        assert all(0. <= value < np.inf for value in (gpu, wall))
        cumulative.append(dict(step=step, **totals, base_steps=base_steps, adapter_steps=list(adapter_steps),
                               update_cuda_seconds=cumulative[-1][TIMES[0]] + gpu,
                               update_wall_seconds=cumulative[-1][TIMES[1]] + wall))
        if bank_steps is not None:
            cumulative[-1]['bank_steps'] = list(bank_steps)
        assert saved.keys() & trainer.PROJECTION_SCOPE.keys() == projection_rates.keys()
        recorded_rates = {key: float(saved[key]) for key in projection_rates}
        assert recorded_rates == projection_rates
        head_fields = audit_head_write(saved, cfg, phase, head_write)
        detail_fields = trainer.e94_detail.audit(saved, cfg, phase)
        basis_fields = trainer.e95_signed.audit(saved, cfg, step, exposure['tails'])
        if basis_fields and basis_fields['qb_sample']:
            a = count_first_tail(x, y, keep, vocab_groups)
            tail_keep = keep.copy()
            tail_keep[keep] = vocab_groups[y[keep]] >= 2
            c = count_echo(x, y, tail_keep, 'echo_cut')
            assert (basis_fields['qb_a_n'], basis_fields['qb_b_n'], basis_fields['qb_c_n']) == (
                a, exposure['tails'] - a - c, c)
        writer_fields = audit_focus_writer(saved, cfg, phase)
        trace.append(dict(step=step, tokens=totals['answers'], answers=exposure['answers'], ce=ce,
                          aux=aux, probe=probe, objective=objective, **trace_fields, **path_fields, **recorded_rates,
                          **credit, **transfer, **task, **write, **mass_fields, **velocity, **head_fields, **query,
                          **writer_fields, **split_fields, **fallback, **detail_fields, **basis_fields))
    if head_write is not None:
        assert sum(row['head_write_active'] for row in trace) == head_write['triggered_steps']
    budget, finish = arm['budget'], arm['finish']
    rank = cfg.get('residual_rank')
    if rank is not None:
        assert settings['residual_rank'] == rank and settings['budget'] == trainer.RESIDUAL_BUDGET
    context = cfg.get('ffn_context')
    if context is not None:
        zero_weights = (depth - 1) * FFN_PAIR_WIDTH * trainer.ROUTES if context == 'members' else 0
        assert settings['ffn_context'] == context and settings['ffn_context_zero_weights'] == zero_weights
    else:
        assert not settings.keys() & {'ffn_context', 'ffn_context_zero_weights'}
    assert {key: budget[key] for key in PARAMETERS} == parameter_counts(
        arch, cfg['mode'], residual_rank=rank, ffn_context=context, reuse_gate=cfg.get('reuse_gate'),
        focus=cfg.get('focus'), ffn_split=cfg.get('ffn_split'), q_fallback=cfg.get('q_fallback'))
    if 'focus' in cfg:
        record = settings['focus']
        assert cumulative[-1]['adapter_steps'][record['layer']] == record['optimizer_steps']
    assert budget['probe_totals'] == {key: totals[key] for key in trainer.PROBE_COUNTS}
    progress = finish['progress']
    assert progress['probe_by_layer'] == budget['probe_by_layer'] == layer_totals
    for key, expected in cumulative[-1].items():
        if key in TIMES:
            close([progress[key], budget[key]], expected)
        else:
            assert progress[key] == expected
    return cumulative, trace, routing


def audit_events(arm, trace):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(arm['root'] / 'tensorboard'), size_guidance={'scalars': 0}).Reload()
    rows = {key: [row[key] for row in trace] for key in trace[0]}
    steps, tokens = rows['step'], rows['tokens']
    fallback = 'q_fallback' in arm['cfg']
    legacy_q_fallback = (fallback and arm['tag'] in LEGACY_Q_FALLBACK_EVENT_TAGS and
                         arm['trainer_source_sha256'] == LEGACY_Q_FALLBACK_TRAIN_SHA256)
    total = rows['objective']
    fallback_losses = trainer.e93_fallback.LOSS_FIELDS
    if legacy_q_fallback:
        # This sealed writer logged BCE as update telemetry but omitted it from the component guide.
        total = np.asarray(total) - np.asarray(rows['qf_bce_weighted'])

    def check(tag, ticks, values):
        actual = events.Scalars(tag)
        np.testing.assert_array_equal([event.step for event in actual], ticks, err_msg=tag)
        observed = [event.value for event in actual]
        assert np.isfinite(observed).all(), tag
        close(observed, values, atol=5e-6, rtol=1e-6)

    for tag, ticks, values in (
        ('progress/optimizer_step', tokens, steps), ('progress/tokens_seen', steps, tokens),
        ('progress/effective_tokens_per_update', steps, rows['answers']),
        ('updates/learning_rate', steps, arm['cfg']['lr']),
        ('tokens/train_lm_loss', tokens, rows['ce']), ('updates/train_lm_loss', steps, rows['ce']),
        ('tokens/train_total_loss', tokens, total),
    ):
        check(tag, ticks, values)
    if fallback:
        check('updates/objective', steps, rows['objective'])
        for key in fallback_losses:
            check('updates/' + key, steps, rows[key])
    for axis, ticks in (('tokens', tokens), ('updates', steps)):
        prefix = f'{axis}/loss_component/'
        check(prefix + 'balance_raw', ticks, rows['aux'])
        check(prefix + 'balance_weighted', ticks, np.asarray(rows['aux']) * trainer.BALANCE)
        if arm['cfg']['mode'] == 'split' and 'path_only' not in arm['cfg']:
            check(prefix + 'probe_raw', ticks, rows['probe'])
            check(prefix + 'probe_weighted', ticks, rows['probe'])
            check(prefix + 'probe_coefficient', ticks, 1.)
        elif 'path_only' in arm['cfg']:
            assert all(prefix + 'probe_' + suffix not in events.Tags()['scalars']
                       for suffix in ('raw', 'weighted', 'coefficient'))
        for key in (*trainer.CREDIT_FIELDS[:3], *trainer.TRANSFER_LOSS, *e9_task.TASK_LOSS_FIELDS,
                    *trainer.QUERY_LOSS_FIELDS, *trainer.e86_split.LOSS_FIELDS):
            if key in rows:
                check(prefix + key, ticks, rows[key])
            else:
                assert prefix + key not in events.Tags()['scalars']
        for key in fallback_losses:
            tag = prefix + key
            if fallback and not legacy_q_fallback:
                check(tag, ticks, rows[key])
            else:
                assert tag not in events.Tags()['scalars'], tag
        for key in e10_write.WRITE_FIELDS:
            tag = f'{axis}/write_diagnostics/{key}'
            if key in rows:
                check(tag, ticks, rows[key])
            else:
                assert tag not in events.Tags()['scalars'], tag
        if 'advantage_scale' in arm['cfg']:
            check(prefix + 'advantage_raw', ticks, rows['advantage'])
            check(prefix + 'advantage_weighted', ticks, rows['advantage'])
            check(prefix + 'advantage_coefficient', ticks, 1.)
    if 'path_grad' in arm['cfg']:
        for key, values in rows.items():
            if key.startswith(('factual_l', 'bank_l', 'adapter_l')):
                check('updates/' + key, steps, values)
    for key in (*trainer.CREDIT_FIELDS, *trainer.TRANSFER_FIELDS, *e9_task.TASK_FIELDS, *e10_write.WRITE_FIELDS):
        if key in rows:
            check('updates/' + key, steps, rows[key])
    if 'mass_rule' in arm['cfg']:
        for key, values in rows.items():
            if key.startswith('mass_'):
                check('updates/' + key, steps, values)
    for key in (*trainer.VELOCITY_COUNTS, *trainer.VELOCITY_VALUES):
        tag = 'updates/' + key
        if key in rows:
            points = [(step, value) for step, value in zip(steps, rows[key], strict=True) if value is not None]
            ticks, values = zip(*points, strict=True)
            check(tag, ticks, values)
        else:
            assert tag not in events.Tags()['scalars'], tag
    for key in (*trainer.QUERY_FIELDS, *trainer.e81_write.FIELDS, *trainer.e82_policy.FIELDS,
                *trainer.e86_split.FIELDS, trainer.e89_credit.WIDTH_FIELD, *trainer.e94_detail.FIELDS,
                *trainer.e95_signed.FIELDS):
        tag = 'updates/' + key
        if key in rows:
            check(tag, steps, rows[key])
        else:
            assert tag not in events.Tags()['scalars'], tag
    fallback_fields = (*trainer.e93_fallback.COUNT_FIELDS, *trainer.e93_fallback.MOMENT_FIELDS)
    if not fallback:
        fallback_fields += fallback_losses
    for key in fallback_fields:
        tag = 'updates/' + key
        points = [(step, row[key]) for step, row in zip(steps, trace, strict=True)
                  if key in row and row[key] is not None]
        if points:
            ticks, values = zip(*points, strict=True)
            check(tag, ticks, values)
        else:
            assert tag not in events.Tags()['scalars'], tag
    for key in (*trainer.PROJECTION_SCOPE, *trainer.HEAD_WRITE_FIELDS):
        tag = 'updates/' + key
        if key in rows:
            recorded = events.Scalars(tag)
            np.testing.assert_array_equal([event.step for event in recorded], steps, err_msg=tag)
            np.testing.assert_array_equal([event.value for event in recorded], rows[key], err_msg=tag)
        else:
            assert tag not in events.Tags()['scalars'], tag
    receipt = arm['finish']['events']
    assert (receipt['last_step'], receipt['last_token']) == (steps[-1], tokens[-1])


def audit_journal(arm, cumulative):
    with (arm['root'] / 'progress.jsonl').open() as handle:
        events = [json.loads(line) for line in handle]
    evaluated = [row for row in events if row['event'] == 'eval']
    assert [row['step'] for row in evaluated] == arm['cfg']['eval_steps']
    first, = (row for row in events if row['event'] == 'first_update')
    assert first['step'] == 1 and 0. <= first['ce'] < np.inf
    assert first['answers_total'] == cumulative[1]['answers']
    for row in evaluated:
        for key, expected in cumulative[row['step']].items():
            if key in TIMES:
                close(row[key], expected)
            else:
                assert row[key] == expected


def read_curve(arm, cumulative, line, index, counts):
    cfg, root = arm['cfg'], arm['root']
    steps = cfg['eval_steps']
    with np.load(root / 'document_sums.npz', allow_pickle=False) as raw:
        for key, expected in dict(steps=steps, buckets=nr.BUCKETS, line=line, index=index, counts=counts).items():
            assert raw[key].dtype == np.asarray(expected).dtype
            np.testing.assert_array_equal(raw[key], expected, err_msg=key)
        sums = raw['sums']
    assert sums.shape == (len(steps), *counts.shape) and sums.dtype == np.float64
    assert np.isfinite(sums).all() and (sums >= 0.).all() and not sums[:, counts == 0].any()
    for whole, left, right in (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
                               ('tail_seen', 'tail_linked', 'tail_separate')):
        p, a, b = (nr.BUCKETS.index(key) for key in (whole, left, right))
        close(sums[..., p], sums[..., a] + sums[..., b])
    total = sums.sum(axis=1)
    base = total[0]
    mid = total[steps.index(cfg['mix'])]
    denom = counts.sum(axis=0)
    keys = [(i, step, b, bucket) for i, step in enumerate(steps) for b, bucket in enumerate(nr.BUCKETS)]
    rows = []
    identity = dict(run=arm['tag'], lm=cfg['lm'], mode=cfg['mode'], n_models=1)
    previous = 0.
    for saved, (i, step, b, bucket) in zip(nr.csv_rows(root / 'curves.csv'), keys, strict=True):
        assert int(saved['step']) == step and saved['bucket'] == bucket
        n = int(denom[b])
        assert int(saved['n']) == n
        close(float(saved['nll_sum']), total[i, b])
        mean = float(total[i, b] / n) if n else None
        if n:
            close(float(saved['nll']), mean)
        else:
            assert saved['nll'] == ''
        progress = cumulative[step]
        for key in (*COUNTERS, 'base_steps'):
            assert int(saved[key]) == progress[key]
        for key in TIMES:
            close(float(saved[key]), progress[key])
        wall = float(saved['wall_seconds'])
        assert previous <= wall <= arm['finish']['wall_seconds'] and np.isfinite(wall)
        previous = wall
        rows.append(dict(**identity, step=step, bucket=bucket, n=n, nll_sum=float(total[i, b]), nll=mean,
                         delta_from_start=float((total[i, b] - base[b]) / n) if n else None,
                         delta_from_mix=float((total[i, b] - mid[b]) / n) if n and step >= cfg['mix'] else None,
                         wall_seconds=wall, **{key: progress[key] for key in (*COUNTERS, 'base_steps', *TIMES)},
                         adapter_steps=json.dumps(progress['adapter_steps']),
                         **{key: arm['budget'][key] for key in PARAMETERS}))
    return sums, rows


def selection(arms):
    rows = []
    for arm in arms:
        common = arm['levels']['common']
        tail = arm['levels']['tail_first']
        baseline = common[0]['nll']
        common_mean = float(np.mean([common[step]['nll'] for step in SELECT_STEPS]))
        tail_mean = float(np.mean([tail[step]['nll'] for step in SELECT_STEPS]))
        margin = baseline + COMMON_MARGIN
        rows.append(dict(run=arm['tag'], mode=arm['cfg']['mode'], lr=arm['cfg']['lr'], adapter_lr=arm['cfg']['adapter_lr'],
                         start_common=baseline, mean_common=common_mean, mean_tail_first=tail_mean,
                         common_excess=max(0., common_mean - margin), eligible=common_mean <= margin, selected=False))
    winners = {}
    for mode in MODES:
        i = min((i for i, row in enumerate(rows) if row['mode'] == mode),
                key=lambda i: (not rows[i]['eligible'], rows[i]['common_excess'], rows[i]['mean_tail_first']))
        rows[i]['selected'] = True
        winners[mode] = dict(run=arms[i]['tag'], config=arms[i]['cfg'], manifest_sha256=arms[i]['manifest_sha256'])
    return rows, winners


def milestone(steps, nll, common, mix, threshold):
    def passes(step):
        return (nll[0] is not None and nll[step] is not None and common[0] is not None and
                common[step] is not None and nll[step] <= nll[0] - threshold and common[step] <= common[0] + COMMON_MARGIN)

    mixed = [step for step in steps if 0 < step <= mix]
    pair = next(((a, b) for a, b in zip(mixed, mixed[1:]) if passes(a) and passes(b)), None)
    if pair is None:
        return dict(first_step=None, confirm_step=None, retained_through_mix=None,
                    retained_through_final=None, final_pass=None)
    first, confirm = pair
    return dict(first_step=first, confirm_step=confirm,
                retained_through_mix=all(passes(step) for step in mixed if step > confirm),
                retained_through_final=all(passes(step) for step in steps if step > confirm),
                final_pass=passes(steps[-1]))


def milestones(rows, cfg):
    levels = {bucket: {row['step']: row for row in rows if row['bucket'] == bucket} for bucket in nr.BUCKETS}
    common = {step: row['nll'] for step, row in levels['common'].items()}
    for bucket, block in levels.items():
        means = {step: row['nll'] for step, row in block.items()}
        for target in TARGETS:
            result = milestone(cfg['eval_steps'], means, common, cfg['mix'], target)
            confirm = result['confirm_step']
            base = block[0]
            yield dict(**{key: base[key] for key in ('run', 'lm', 'mode', 'n_models', 'n')}, bucket=bucket,
                       threshold=target, **result,
                       **{f'confirm_{key}': block[confirm][key] if confirm is not None else None
                          for key in ('inputs', 'answers', 'update_cuda_seconds', 'update_wall_seconds', 'wall_seconds')})


def contrasts(panel, steps, mix):
    mixed = [i for i, step in enumerate(steps) if 0 < step <= mix]
    middle = steps.index(mix)
    for mode in MODES:
        block = panel[mode]
        yield (mode, mode, 'mix_minus_start'), block[:, middle] - block[:, 0]
        yield (mode, mode, 'final_minus_start'), block[:, -1] - block[:, 0]
        yield (mode, mode, 'review_minus_mix'), block[:, -1] - block[:, middle]
        yield (mode, mode, 'mean_mix_change_from_start'), block[:, mixed].mean(1) - block[:, 0]
        if len(mixed) >= 3:
            yield (mode, mode, 'last_three_mix_change_from_start'), block[:, mixed[-3:]].mean(1) - block[:, 0]
    for a, b in PAIRS:
        delta = panel[a] - panel[b]
        yield (a, b, 'mix'), delta[:, middle]
        yield (a, b, 'final'), delta[:, -1]
        yield (a, b, 'review_minus_mix'), delta[:, -1] - delta[:, middle]
        yield (a, b, 'mean_mix_change_from_start'), delta[:, mixed].mean(1) - delta[:, 0]
        if len(mixed) >= 3:
            yield (a, b, 'last_three_mix'), delta[:, mixed[-3:]].mean(1)


def paired(panel, counts, cfg, lm, *, draws=DRAWS):
    pending = contrasts(panel, cfg['eval_steps'], cfg['mix'])
    while batch := list(islice(pending, 8)):
        labels, values = zip(*batch, strict=True)
        keys = ((a, b, stage, bucket) for a, b, stage in labels for bucket in nr.BUCKETS)
        stats = nr.bootstrap(np.stack(values, axis=2), counts, seed=SEED, draws=draws)
        for (a, b, stage, bucket), stat in zip(keys, stats, strict=True):
            yield dict(lm=lm, mode=a, reference_mode=b, contrast=stage, bucket=bucket, seed=SEED, **stat)


def pooled_learning(arms):
    for mode in MODES:
        blocks = [arm['learning'] for arm in arms if arm['cfg']['mode'] == mode]
        for rows in zip(*blocks, strict=True):
            first = rows[0]
            assert all((r['step'], r['bucket'], r['n']) == (first['step'], first['bucket'], first['n']) for r in rows)
            fields = {}
            for key, value in first.items():
                if key in ('run', 'lm', 'mode', 'n_models', 'step', 'bucket', 'n', 'adapter_steps'):
                    continue
                fields[key] = float(np.mean([r[key] for r in rows])) if value is not None else None
            clocks = [json.loads(r['adapter_steps']) for r in rows]
            yield dict(run='pooled', lm='pooled', mode=mode, n_models=len(rows),
                       **{key: first[key] for key in ('step', 'bucket', 'n')},
                       **fields, adapter_steps=json.dumps(np.mean(clocks, axis=0).tolist()))


def routing_table(arm, routing):
    key = dict(run=arm['tag'], lm=arm['cfg']['lm'], mode=arm['cfg']['mode'])
    groups = {}
    for row in routing:
        groups.setdefault((row['phase'], row['layer']), []).append(row)
        n = row['probe_supervised']
        yield dict(**key, **row, suppressed_fraction=1. - row['probe_admitted'] / n if n else None)
    for (phase, layer), rows in groups.items():
        n = sum(row['probe_supervised'] for row in rows)
        admitted = sum(row['probe_admitted'] for row in rows)
        inputs = sum(row['inputs'] for row in rows)
        shares = {field: sum(row[field] * row['inputs'] for row in rows) / inputs
                  for field in ('private_top1_share', 'private_prior_mass')}
        yield dict(**key, step=None, phase=phase, layer=layer, inputs=inputs, **shares,
                   legacy_top1_private_shortfall=sum(row['legacy_top1_private_shortfall'] for row in rows),
                   probe_supervised=n, probe_admitted=admitted, suppressed_fraction=1. - admitted / n if n else None)


def run(tag, tags, select):
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name not in (tag, 'pooled') for name in tags)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    corpus = requested_corpus(u, tags)
    assets = (corpus, sae.ORIGINAL_CORPUS, *requested_parents(u, tags))
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e1_report.py'), script.with_name('test_e75_head.py'),
             Path(trainer.e76_focus.__file__).resolve(), script.with_name('test_e76_focus.py'),
             script.with_name('test_e2e_corpus.py'),
             script.with_name('test_e15_credit.py'), script.with_name('test_e16_route.py'),
             script.with_name('test_e18_control.py'), script.with_name('test_e20_reuse.py'),
             script.with_name('test_e22_router.py'), script.with_name('test_e23_credit.py'), script.with_name('test_e61_credit.py'),
             script.with_name('test_e63_adjust.py'),
             script.with_name('test_e29_pair.py'), script.with_name('test_e30_history.py'),
             script.with_name('test_e30_bias.py'), script.with_name('test_e31_weight.py'),
             script.with_name('test_e32_relative.py'), script.with_name('e32_sparse.py'),
             script.with_name('test_e32_sparse.py'), script.with_name('test_e32_execution.py'),
             script.with_name('test_e33_gate.py'), script.with_name('test_e34_supply.py'),
             script.with_name('test_e35_choice.py'), script.with_name('test_e36_history.py'),
             script.with_name('test_e37_credit.py'), script.with_name('test_e38_context.py'),
             script.with_name('e39_parts.py'), script.with_name('test_e39_parts.py'),
             script.with_name('e50_feature.py'), script.with_name('test_e50_feature.py'),
             script.with_name('e51_write.py'), script.with_name('test_e51_write.py'),
             script.with_name('e52_complement.py'), script.with_name('test_e52_complement.py'),
             script.with_name('e53_match.py'), script.with_name('test_e53_match.py'),
             script.with_name('e54_precision.py'), script.with_name('test_e54_precision.py'),
             script.with_name('test_e55_write.py'), script.with_name('test_e56_route.py'),
             script.with_name('test_e57_separate.py'), script.with_name('test_e1_model.py'),
             script.with_name('e60_keys.py'), script.with_name('test_e60_keys.py'),
             script.with_name('e64_score.py'), script.with_name('test_e64_score.py'),
             script.with_name('e65_evidence.py'), script.with_name('test_e65_evidence.py'),
             script.with_name('e67_demand.py'), script.with_name('test_e67_demand.py'),
             Path(trainer.e66_velocity.__file__).resolve(), script.with_name('test_e66_velocity.py'),
             script.with_name('test_e66_train.py'),
             script.with_name('test_e5_objective.py'),
             script.with_name('e40_recall.py'), script.with_name('test_e40_recall.py'),
             script.with_name('test_e44_eval.py'), script.with_name('test_e48_eval.py'), script.with_name('test_e41_mass.py'), script.with_name('test_e42_context.py'),
             script.with_name('e1_model.py'),
             Path(trainer.e16_nested.__file__).resolve(),
             *(Path(m.__file__).resolve() for m in (trainer, trainer.e70_train, e9_task, e10_write, nr, data, sae, u)),
             u.REPO / 'tools/check_assets.py')
    arms = [open_arm(u, name) for name in tags]
    if any('focus' in arm['cfg'] and 'part' in arm['cfg']['focus'] for arm in arms):
        paths += (script.with_name('test_e79_component.py'),)
    paths += (Path(trainer.e81_write.__file__).resolve(), Path(trainer.e82_policy.__file__).resolve(),
              Path(trainer.e86_split.__file__).resolve(), Path(trainer.e89_credit.__file__).resolve(),
              script.with_name('test_e89_credit.py'))
    if any('ffn_split' in arm['cfg'] for arm in arms):
        paths += (script.with_name('test_e86_split.py'),)
    if any('q_fallback' in arm['cfg'] for arm in arms):
        paths += (Path(trainer.e93_fallback.__file__).resolve(), script.with_name('test_e93_fallback.py'))
    if any('detail_write' in arm['cfg'] for arm in arms):
        paths += (Path(trainer.e94_detail.__file__).resolve(), script.with_name('test_e94_detail.py'))
    paths += (Path(trainer.e95_signed.__file__).resolve(), script.with_name('test_e95_signed.py'))
    policy = any(arm['cfg'].get('mix_credit') in trainer.e82_policy.METHODS for arm in arms)
    writer = any('focus' in arm['cfg'] and 'writer' in arm['cfg']['focus'] for arm in arms)
    if policy or writer:
        paths += (script.with_name('test_e77_query.py'),)
    if policy:
        paths += (script.with_name('test_e82_policy.py'),)
    if writer:
        paths += (script.with_name('test_e81_write.py'),)
    code = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    assert all(trainer.corpus_path(arm['cfg']) == corpus for arm in arms)
    groups = compare_design(arms, select)
    upstream = {}
    for arm in arms:
        arm['arch'] = verify_inputs(u, arm, upstream)
        assert arm['arch'] == arms[0]['arch']
    identity, train, vocab_groups, line, index, counts = shared_data(u, arms[0])
    assert vocab_groups.shape == (arms[0]['arch']['vocab'],)
    learning, limits, routing, budgets, path_clocks = [], [], [], [], []
    for arm in arms:
        assert arm['stream'] == identity and arm['refs']['inputs'][corpus] == arms[0]['refs']['inputs'][corpus]
        cumulative, trace, route = trace_audit(arm, arm['arch'], train, vocab_groups)
        audit_events(arm, trace)
        audit_journal(arm, cumulative)
        sums, rows = read_curve(arm, cumulative, line, index, counts)
        arm.update(sums=sums, learning=rows,
                   levels={b: {r['step']: r for r in rows if r['bucket'] == b} for b in nr.BUCKETS})
        learning.extend(rows)
        limits.extend(milestones(rows, arm['cfg']))
        routing.extend(routing_table(arm, route))
        if 'path_grad' in arm['cfg']:
            cfg = arm['cfg']
            for row in trace:
                for layer in range(arm['arch']['depth']):
                    path_clocks.append(dict(run=arm['tag'], lm=cfg['lm'], path_grad=cfg['path_grad'], step=row['step'],
                                            layer=layer, eligible=row[f'factual_l{layer}_eligible'],
                                            eligible_private=row[f'factual_l{layer}_eligible_private'],
                                            gate_steps=row[f'adapter_l{layer}_steps'], bank_steps=row[f'bank_l{layer}_steps']))
        budgets.append(dict(run=arm['tag'], lm=arm['cfg']['lm'], mode=arm['cfg']['mode'],
                            **{key: arm['budget'][key] for key in PARAMETERS},
                            elapsed_wall_seconds=arm['finish']['wall_seconds'],
                            peak_allocated_bytes=arm['finish']['peak_allocated_bytes'],
                            peak_reserved_bytes=arm['finish']['peak_reserved_bytes'],
                            **{key: cumulative[-1][key] for key in (*COUNTERS, *TIMES, 'base_steps')},
                            adapter_steps=json.dumps(cumulative[-1]['adapter_steps'])))
        print(arm['tag'], 'verified and recounted', flush=True)
    for group in groups.values():
        for arm in group[1:]:
            np.testing.assert_array_equal(arm['sums'][0], group[0]['sums'][0])
    if select:
        scores, winners = selection(arms)
        nr.write_csv(out / 'selection.csv', scores)
        u.save(out / 'winners.json', winners)
    else:
        pooled = list(pooled_learning(arms))
        learning.extend(pooled)
        cfg = arms[0]['cfg']
        for mode in MODES:
            limits.extend(milestones([row for row in pooled if row['mode'] == mode], cfg))
        lm_panels = {lm: {arm['cfg']['mode']: arm['sums'][None] for arm in group} for lm, group in groups.items()}
        panel = {mode: np.concatenate([block[mode] for block in lm_panels.values()]) for mode in MODES}
        paired_rows = [row for lm, block in lm_panels.items() for row in paired(block, counts, cfg, lm)]
        paired_rows.extend(paired(panel, counts, cfg, 'pooled'))
        nr.write_csv(out / 'paired.csv', paired_rows)
    for filename, rows in (('learning', learning), ('milestones', limits), ('routing', routing), ('budget', budgets)):
        nr.write_csv(out / f'{filename}.csv', rows)
    if path_clocks:
        nr.write_csv(out / 'path_clocks.csv', path_clocks)
    sources = {arm['tag']: dict(path=str(arm['root'] / 'manifest.json'), sha256=arm['manifest_sha256'],
                                lm=arm['cfg']['lm'], mode=arm['cfg']['mode'],
                                base_fingerprint=arm['refs']['base_fingerprint']) for arm in arms}
    for binding in sources.values():
        assert u.sha(Path(binding['path'])) == binding['sha256']
    for path, digest in code.items():
        assert u.sha(Path(path)) == u.sha(src / Path(path).name) == digest
    assert u.sha(receipt) == access
    settings = dict(command=[sys.executable, *sys.argv], select=select, runs=tags, selection_steps=SELECT_STEPS,
                    thresholds=TARGETS, common_margin=COMMON_MARGIN, seed=SEED, draws=DRAWS, interval=.95,
                    selection='Among development configurations within the mean common NLL margin, minimize mean tail-first NLL. If none qualify, minimize common excess and then tail-first NLL. Ties follow input order.',
                    milestones='A qualifying checkpoint meets both the bucket reduction and common margin. Confirm at the first two consecutive scheduled positive mixed checkpoints. Missing confirmations have blank costs. Through-final retention checks every subsequent scheduled evaluation.',
                    contrasts='Mode minus reference. Review change is final minus mix. Mean mix change averages positive scheduled mixed checkpoints relative to the start. Last-three contrasts require three positive mixed checkpoints.',
                    pooling='Equal weights across fixed language models. N and NLL sums use the per-model bucket denominator and mean numerator. The same sampled document multiplicities apply to every model, with no model resampling.',
                    routing='Private share uses all factual input positions. New Top-1 logs use log_gate. For legacy probability Top-1 with cut above .5, the factual private count recovers a one-position shortfall consistent with a public-first probability tie. Corrections are counted in legacy_top1_private_shortfall. Suppression divides rejected probes by supervised probes and is blank with zero supervision.')
    settings['candidates_per_mode_per_lm'] = len(arms) // (len(MODES) * len(groups))
    settings['advantage_scales'] = {arm['tag']: arm['cfg']['advantage_scale'] for arm in arms
                                    if 'advantage_scale' in arm['cfg']}
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e1_report', settings=settings, sources=sources, upstream=upstream,
                     stream=identity, code=code, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--select', action='store_true')
    args = parser.parse_args(argv)
    return run(args.out, args.runs, args.select)


if __name__ == '__main__':
    main()
