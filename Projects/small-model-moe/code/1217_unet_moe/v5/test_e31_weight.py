from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

import e1_model as model
import e1_report as report
import e1_train as train
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


@pytest.mark.parametrize('pair, weight', zip(model.PAIR_REUSE_GATES, model.WEIGHT_REUSE_GATES, strict=True))
def test_fixed_members_use_exact_e29_scores_and_detached_features(pair, weight):
    native = torch.tensor([[[.2, 0., -.01, -.5]]], requires_grad=True)
    x = torch.ones(1, 1, 4, requires_grad=True)
    values = torch.eye(4).reshape(1, 1, 4, 4).requires_grad_()
    gate = nn.Linear(4, 4)
    with torch.no_grad():
        gate.weight.fill_(.05)
        gate.bias.copy_(torch.tensor([.5, -.25, 1., 0.]))
    native_top = native.topk(2, dim=-1, sorted=False).indices
    corrected, changed_top = model.pair_routing(native, x, values, gate, pair)
    assert changed_top.sort(-1).values.tolist() == [[[0, 2]]]
    topk = torch.Tensor.topk
    calls = []

    def counted(tensor, *args, **kwargs):
        calls.append(tensor)
        return topk(tensor, *args, **kwargs)

    with patch.object(torch.Tensor, 'topk', new=counted):
        scores, top = model.pair_routing(native, x, values, gate, weight)
    assert len(calls) == 1 and calls[0] is native
    train.verify_tree((scores, top), (corrected, native_top))
    torch.testing.assert_close(scores[..., 0], native[..., 0], atol=0., rtol=0.)
    selected = scores.gather(-1, top).softmax(-1)
    loss = (selected * top.eq(1)).sum()
    d_native, d_x, d_values, d_weight, d_bias = torch.autograd.grad(
        loss, (native, x, values, gate.weight, gate.bias), allow_unused=True)
    assert d_x is None and d_values is None
    assert d_native[..., :2].count_nonzero() == 2 and not d_native[..., 2:].any()
    assert d_weight[1].count_nonzero() and d_bias[1] != 0.
    assert not d_bias[[0, 2, 3]].any()


@pytest.mark.parametrize('site', model.WEIGHT_REUSE_GATES)
@pytest.mark.parametrize('tied', (False, True))
def test_zero_start_and_gate_signal_rejection(site, tied):
    cfg = recipe(site, None)
    train.validate_config(cfg)
    base = base_model()
    wrapped = train.build_model(base, cfg)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        if tied:
            for layer in base.layers:
                layer.router.weight.zero_()
        train.verify_tree(wrapped(X), dict(base(X), route_probs=None))
    for signal in ('constant', 'prior_read', 'prior_ffn'):
        invalid = dict(cfg, gate_signal=signal)
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
        with pytest.raises(AssertionError):
            train.build_model(base, invalid)


@pytest.mark.parametrize('site, test_source', [('ffn_pair_read', 'test_e29_pair.py'),
                                               ('ffn_weight_read', 'test_e31_weight.py')])
def test_open_arm_accepts_the_original_e29_source_list(site, test_source, tmp_path):
    cfg = recipe(site, None)
    settings = dict(config=cfg, start_logits_exact=True, balance=train.BALANCE,
                    reuse_gate=train.reuse_gate_settings(cfg))
    refs = dict(inputs={}, stream_sha256='stream', parent_step=train.PARENT_STEPS,
                parent_tokens=train.PARENT_TOKENS)
    snapshots = {name: name for name in ('e1_model.py', 'e1_train.py', test_source)}
    checkpoints = {'mix.pt': 'mix', 'final.pt': 'final'}
    hashes = {'stream.json': 'stream', 'access.json': 'access', **checkpoints,
              **{f'src/{name}': digest for name, digest in snapshots.items()}}
    manifest = dict(kind='v5_e1_continuation', sources=snapshots, files=hashes,
                    settings=settings, references=refs, access_sha256='access')
    records = {'manifest.json': manifest, 'config.json': cfg, 'settings.json': settings,
               'references.json': refs, 'inputs.json': {}, 'stream.json': {}, 'budget.json': {},
               'finish.json': dict(checkpoint_reload_exact=True, checkpoints=checkpoints,
                                   base_blocks_before={'block': 'old'}, base_blocks_after={'block': 'new'})}
    u = SimpleNamespace(ROOT=tmp_path, read=lambda path: records[path.name], sha=lambda path: 'manifest',
                        check_files=lambda root, files: None)
    assert report.open_arm(u, 'fixture')['cfg'] == cfg
    del snapshots[test_source]
    with pytest.raises(AssertionError):
        report.open_arm(u, 'fixture')
    if site == 'ffn_pair_read':
        assert settings['reuse_gate']['definition'] == (
            'Keep the highest scoring expert in the native unsorted Top-2 set. Add '
            '0.5*tanh(gate logits) to the other scores and choose the highest scoring partner. '
            'Use the corrected scores for the selected softmax and balance probabilities, and '
            'count actual selections for loads. Train and deploy the same route. Compute all '
            'four expert outputs once per position with dense matrix products.')
