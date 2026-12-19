from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

import e1_model as model
import e1_train as train
import e36_deploy as deploy
from test_e1_model import base_model, one_thread
from test_e20_reuse import recipe
from test_e30_history import LAG, TOKENS


@pytest.mark.parametrize('rule', (None, 'ffmix_input', 'hist_lag'))
@torch.no_grad()
def test_sparse_deployment_audits_routes_and_cache_across_prefill(rule):
    base = base_model()
    active = model.E1(base, 'standard' if rule is None else 'continuous',
                      reuse_gate=rule, ffn_execution='selected').eval()
    native_top, _ = model.primary_expert(torch.zeros(base.experts))
    alternative = next(expert for expert in range(base.experts) if expert not in native_top.tolist())
    for layer in base.layers:
        layer.router.weight.zero_()
    for gate in active.adapters:
        gate.weight[alternative, 0] = .125
        gate.bias[alternative] = 1.
    before = deepcopy(active.state_dict())

    for bf16 in (False, True):
        measured = deploy.compare(active, TOKENS, 2, 3, bf16=bf16)
        rows = measured['comparisons']
        assert [(row['comparison'], row['start'], row['positions'], row['targets']) for row in rows] == [
            ('prefill_vs_full', 0, 2, 4), ('decode_vs_full', 2, 3, 6)]
        for row in rows:
            assert row['primary_mismatches_by_layer'] == row['partner_mismatches_by_layer'] == [0] * base.depth
            assert row['pair_mismatches_by_layer'] == [0] * base.depth
            assert row['logits_max_abs'] < (0.05 if bf16 else 2e-6)
            if not bf16:
                assert row['argmax_agreement'] == 1.
        if bf16:
            changed = int(LAG.sum()) if rule == 'hist_lag' else 0
            assert len(measured['routing']) == base.depth
            for layer, row in enumerate(measured['routing']):
                assert (row['layer'], row['positions'], row['changed']) == (layer, TOKENS.numel(), changed)
                assert row['rate'] == changed / TOKENS.numel()
                assert row[f'expert_{alternative}_count'] == changed
                assert sum(row[f'expert_{expert}_count'] for expert in range(base.experts)) == 2 * TOKENS.numel()
        else:
            assert measured['routing'] == []
    train.verify_tree(active.state_dict(), before)


def test_pair_mismatch_ignores_slot_order():
    native = torch.tensor([[0, 1], [0, 1]])
    actual = torch.tensor([[1, 0], [0, 2]])
    assert deploy.pair_mismatch(actual, native).tolist() == [False, True]


def test_mix_load_retains_selected_config_and_restores_state(monkeypatch, tmp_path):
    cfg = dict(recipe('ffmix_input', None), ffn_execution='selected')
    active = train.build_model(base_model(), cfg)
    with torch.no_grad():
        active.adapters[0].bias[0] = .2
    parent = dict(manifest_sha256='parent')
    refs = dict(base_fingerprint='start', inputs={train.N8E: parent,
                                                train.sae.ORIGINAL_CORPUS: dict(manifest_sha256='corpus')})
    progress = dict(step=cfg['mix'], base_steps=train.PARENT_STEPS + cfg['mix'], answers=12,
                    update_cuda_seconds=.25, update_wall_seconds=.5)
    saved = dict(config=cfg, references=refs, model=active.state_dict(), progress=progress,
                 step=cfg['mix'], data_cursor=cfg['mix'], tokens=progress['answers'])
    torch.save(saved, tmp_path / 'mix.pt')
    arm = dict(cfg=cfg, refs=refs, root=tmp_path, finish=dict(checkpoints={'mix.pt': 'mix'}, progress=progress))

    def load_base(u, engine, config, ledger, corpus_sha):
        assert config is cfg and corpus_sha == 'corpus'
        ledger[train.N8E] = parent
        return base_model(), None, 'start'

    monkeypatch.setattr(train, 'load_base', load_base)
    restored, binding = deploy.load_mix(SimpleNamespace(sha=lambda path: 'mix'), None, arm)
    assert restored.ffn_execution == 'selected' and restored.reuse_gate == cfg['reuse_gate']
    assert not restored.training and binding['mix_sha256'] == 'mix'
    train.verify_tree(restored.state_dict(), active.state_dict())
