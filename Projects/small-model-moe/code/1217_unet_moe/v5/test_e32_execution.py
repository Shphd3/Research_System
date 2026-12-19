import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import e1_report as report
import e1_train as train
import e32_sparse
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe
from test_e5_objective import config


@pytest.mark.parametrize('rule', (None, 'ffn_relative_read'))
def test_selected_forward_and_training_update(rule):
    plain = config() if rule is None else recipe(rule, None)
    cfg = dict(plain, ffn_execution='selected', row_source='input', row_scope='all', row_scale=1.5,
               mix_credit='first_tail', mix_extra=.25)
    train.validate_config(cfg)
    base = base_model()
    model = train.build_model(base, cfg)
    original = e32_sparse.forward
    with torch.no_grad(), patch.object(e32_sparse, 'forward', wraps=original) as sparse:
        out = model(X, trace_choices=True)
        sparse.assert_called_once_with(model, X)
        assert out.keys() == {'logits', 'aux', 'loads', 'route_probs'}
    zero_gate = train.build_model(base, dict(config(), ffn_execution='selected'))
    with torch.no_grad():
        expected = zero_gate(X)
        if rule is None:
            train.verify_tree(out, expected)
        else:
            torch.testing.assert_close(out['logits'], expected['logits'], atol=2e-6, rtol=2e-5)
            for key in ('aux', 'loads', 'route_probs'):
                train.verify_tree(out[key], expected[key])
            routes = original(model, X, trace=True)['routes']
            expected_routes = original(zero_gate, X, trace=True)['routes']
            train.verify_tree(routes, expected_routes)
    assert train.parameter_budget(model) == train.parameter_budget(train.build_model(base, plain))

    optimizer = torch.optim.AdamW(base.parameters(), lr=cfg['lr'], foreach=False)
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    steps = [0] * base.depth if adapters is not None else []
    groups = train.credit_groups(np.arange(base.vocab) % 3, X.device, cfg)
    y = X.roll(-1, 1)
    with patch.object(e32_sparse, 'forward', wraps=original) as sparse:
        row = train.update(model, optimizer, adapters, X, y, torch.ones_like(X, dtype=torch.bool),
                           1, cfg, steps, groups=groups)
    sparse.assert_called_once_with(model, X)
    assert row['probe_sites'] == row['trial_positions'] == 0 and row['credit_count'] > 0
    assert row['objective'] == pytest.approx(row['ce'] + train.BALANCE * row['aux'] + row['credit_weighted'])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if adapters is not None:
        assert steps == [1] * base.depth and any(gate.bias.grad.count_nonzero() for gate in model.adapters)
    with patch.object(e32_sparse, 'forward', side_effect=AssertionError('unexpected sparse forward')):
        train.build_model(base, plain)(X)
        with pytest.raises(AssertionError):
            model(X, probe_layer=0)


@pytest.mark.parametrize('cfg', (dict(config(), ffn_execution='dense'),
                                 dict(recipe('query', None), ffn_execution='selected'),
                                 dict(config(), mode='split', ffn_execution='selected')))
def test_selected_config_rejects_unsupported_paths(cfg):
    with pytest.raises(AssertionError):
        train.validate_config(cfg)
    with pytest.raises(AssertionError):
        train.build_model(base_model(), cfg)


@pytest.mark.parametrize('rule', (None, 'ffn_relative_read'))
@pytest.mark.parametrize('selected', (False, True))
def test_manifest_requires_sparse_sources_only_for_selected_execution(rule, selected, tmp_path):
    legacy = config() if rule is None else recipe(rule, None)
    cfg = dict(legacy, ffn_execution='selected') if selected else legacy
    settings = dict(config=cfg, start_logits_exact=True, balance=train.BALANCE)
    if rule is not None:
        settings['reuse_gate'] = train.reuse_gate_settings(cfg)
        assert ('dense matrix products' in settings['reuse_gate']['definition']) == (not selected)
    if selected:
        execution = train.ffn_execution_settings(cfg)
        assert ('2N' in execution['dispatch'][0]) == (rule is None)
        assert len(execution['dispatch']) == (1 if rule is None else 2)
        settings.update(ffn_execution=execution, budget=train.SELECTED_FFN_BUDGET)
        wrong = dict(settings, ffn_execution=dict(execution, dispatch=[]))
        (tmp_path / 'settings.json').write_text(json.dumps(wrong), encoding='utf-8')
        with pytest.raises(AssertionError):
            report.trace_audit(dict(root=tmp_path, cfg=cfg), {}, None, None)
    refs = dict(inputs={}, stream_sha256='stream', parent_step=train.PARENT_STEPS, parent_tokens=train.PARENT_TOKENS)
    sources = {name: name for name in ('e1_model.py', 'e1_train.py', 'test_e32_relative.py')}
    checkpoints = {'mix.pt': 'mix', 'final.pt': 'final'}
    files = {'stream.json': 'stream', 'access.json': 'access', **checkpoints,
             **{f'src/{name}': sha for name, sha in sources.items()}}
    manifest = dict(kind='v5_e1_continuation', sources=sources, files=files, settings=settings,
                    references=refs, access_sha256='access')
    records = {'manifest.json': manifest, 'config.json': cfg, 'settings.json': settings,
               'references.json': refs, 'inputs.json': {}, 'stream.json': {}, 'budget.json': {},
               'finish.json': dict(checkpoint_reload_exact=True, checkpoints=checkpoints,
                                   base_blocks_before={'block': 'old'}, base_blocks_after={'block': 'new'})}
    u = SimpleNamespace(ROOT=tmp_path, read=lambda path: records[path.name], sha=lambda path: 'manifest',
                        check_files=lambda root, files: None)
    if selected:
        for name in ('e32_sparse.py', 'test_e32_sparse.py', 'test_e32_execution.py'):
            with pytest.raises(AssertionError):
                report.open_arm(u, 'fixture')
            sources[name] = files[f'src/{name}'] = name
    assert report.open_arm(u, 'fixture')['cfg'] == cfg
