from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import e1_model
import e1_report as report
import e1_train as train
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e30_history import SEEN, TOKENS


def test_bias_gate_matches_zero_weight_query_seen_and_ignores_nonzero_weights():
    base = base_model()
    cfg = recipe('query_seen_bias', None)
    train.validate_config(cfg)
    bias = train.build_model(base, cfg)
    seen = train.build_model(base, recipe('query_seen', None))
    train.verify_tree(bias.state_dict(), seen.state_dict())
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        train.verify_tree(bias(TOKENS), dict(base(TOKENS), route_probs=None))
        for i, (a, b) in enumerate(zip(bias.adapters, seen.adapters, strict=True), 1):
            a.bias.copy_(torch.tensor([.2, -.3]) * i)
            b.bias.copy_(a.bias)
        expected = seen(TOKENS)
        train.verify_tree(bias(TOKENS), expected)
        for gate in bias.adapters:
            gate.weight.fill_(2.)
        with patch.object(e1_model, 'scale_reuse_heads', wraps=e1_model.scale_reuse_heads) as scale:
            train.verify_tree(bias(TOKENS), expected)
        assert scale.call_count == base.depth
        for call, gate in zip(scale.call_args_list, bias.adapters, strict=True):
            _, shift = call.args
            expected_shift = (.5 * gate.bias.tanh()).expand_as(shift).masked_fill(~SEEN[..., None], 0.)
            torch.testing.assert_close(shift, expected_shift, atol=0., rtol=0.)
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(bias)
    assert budget == train.parameter_budget(seen)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=cfg['reuse_gate'])

    logits = bias(TOKENS)['logits']
    train.masked_ce(logits, TOKENS.roll(-1, 1), torch.ones_like(TOKENS, dtype=torch.bool)).backward()
    for gate in bias.adapters:
        torch.testing.assert_close(gate.weight.grad, torch.zeros_like(gate.weight), atol=0., rtol=0.)
    assert any(gate.bias.grad.count_nonzero() for gate in bias.adapters)


def test_bias_settings_share_seen_condition_and_reject_external_signal():
    assert e1_model.HISTORY_REUSE_GATES == ('query_seen', 'query_lag')
    assert e1_model.HISTORY_QUERY_GATES == (*e1_model.HISTORY_REUSE_GATES, 'query_seen_bias')
    cfg = recipe('query_seen_bias', None)
    seen = train.reuse_gate_settings(recipe('query_seen', None))
    constant = train.reuse_gate_settings(recipe('query', 'constant'))
    assert train.reuse_gate_settings(cfg) == dict(seen, site='query_seen_bias', signal=constant['signal'])
    with pytest.raises(AssertionError):
        train.validate_config(dict(cfg, gate_signal='constant'))
    with pytest.raises(AssertionError):
        train.build_model(base_model(), dict(cfg, gate_signal='constant'))


@pytest.mark.parametrize('site', ('query_seen', 'query_lag', 'query_seen_bias'))
def test_history_manifest_requires_bias_test_only_for_bias_gate(site, tmp_path):
    cfg = recipe(site, None)
    settings = dict(config=cfg, start_logits_exact=True, balance=train.BALANCE)
    refs = dict(inputs={}, stream_sha256='stream', parent_step=train.PARENT_STEPS, parent_tokens=train.PARENT_TOKENS)
    names = ('e1_model.py', 'e1_train.py', 'test_e30_history.py')
    sources = {name: name for name in names}
    checkpoints = {'mix.pt': 'mix', 'final.pt': 'final'}
    files = {'stream.json': 'stream', 'access.json': 'access', **checkpoints,
             **{f'src/{name}': digest for name, digest in sources.items()}}
    manifest = dict(kind='v5_e1_continuation', sources=sources, files=files, settings=settings,
                    references=refs, access_sha256='access')
    records = {'manifest.json': manifest, 'config.json': cfg, 'settings.json': settings,
               'references.json': refs, 'inputs.json': {}, 'stream.json': {}, 'budget.json': {},
               'finish.json': dict(checkpoint_reload_exact=True, checkpoints=checkpoints,
                                   base_blocks_before={'block': 'old'}, base_blocks_after={'block': 'new'})}
    u = SimpleNamespace(ROOT=tmp_path, read=lambda path: records[path.name], sha=lambda path: 'manifest',
                        check_files=lambda root, files: None)
    if site == 'query_seen_bias':
        with pytest.raises(AssertionError):
            report.open_arm(u, 'fixture')
        sources['test_e30_bias.py'] = files['src/test_e30_bias.py'] = 'bias'
    assert report.open_arm(u, 'fixture')['cfg'] == cfg
