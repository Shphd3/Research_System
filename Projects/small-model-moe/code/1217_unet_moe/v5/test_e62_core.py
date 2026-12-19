from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

sys.path.append(str(Path(__file__).resolve().parents[2] / 'narrow_residual_moe' / 'vendor'))
from moe_baseline.model import MoeConfig
from moe_baseline.token_policy import mask_update_targets

import e62_core as core
from e62_model import RecallMoE


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_four_lanes_use_final_partial_mask_and_both_fingerprints():
    class Lane:
        def __init__(self, rank):
            self.rank = rank

        def batches(self, micro, limit):
            ids = [self.rank + j * 4 for j in range(32)]
            parts = [(torch.zeros((micro, 2048), dtype=torch.long), torch.ones((micro, 2048), dtype=torch.long))
                     for _ in range(32 // micro)]
            return mask_update_targets(parts, limit, self.rank, 4), ids

    limit = 500_000_000 - 1907 * core.GLOBAL_BATCH
    assert 0 < limit < core.GLOBAL_BATCH
    ids = [[rank + j * 4 for j in range(32)] for rank in range(4)]
    mask = np.empty((128, 2048), dtype=np.bool_)
    base, extra = divmod(limit, 4)
    for rank in range(4):
        mask[rank::4] = (np.arange(32 * 2048) < base + (rank < extra)).reshape(32, 2048)
    signature = sha256(np.arange(128, dtype=np.int64).tobytes() + mask.tobytes()).hexdigest()
    expected = [signature, limit, core.LAST_TOKENS, .001, 2.5, digest(ids)]
    for micro in (2, 4, 8):
        batch = core.checked_batch([Lane(rank) for rank in range(4)], micro, limit, core.LAST_TOKENS - limit,
                                   expected, digest)
        assert batch.ids == ids and batch.count == limit and len(batch.micros) == 128 // micro
        by_lane = np.concatenate([y.ne(-100).numpy() for _, y in batch.micros])
        np.testing.assert_array_equal(by_lane, mask[np.asarray(ids).reshape(-1)])
    bad = [*expected[:-1], 'incorrect order digest']
    with pytest.raises(AssertionError):
        core.checked_batch([Lane(rank) for rank in range(4)], 4, limit, core.LAST_TOKENS - limit, bad, digest)
    with pytest.raises(AssertionError):
        core.checked_batch([Lane(0), Lane(1), Lane(2), Lane(2)], 4, limit, core.LAST_TOKENS - limit, expected, digest)


def test_chunked_ce_matches_full_vocabulary():
    rng = torch.Generator().manual_seed(17)
    h = torch.randn(2, 5, 7, generator=rng)
    w = torch.randn(11, 7, generator=rng)
    y = torch.randint(11, (2, 5), generator=rng)
    expected = F.cross_entropy(F.linear(h, w).flatten(0, 1), y.flatten(), reduction='none').view_as(y)
    torch.testing.assert_close(core.position_nll(h, w, y, 3), expected)


class TinyReplay:
    def __init__(self):
        self.cfg = dict(weight_decay=.02, learning_rate=.001, betas=(.9, .95), epsilon=1e-8,
                        fused_optimizer=False, warmup_steps=2)
        self.history = [None] * (core.START_STEP + 3)
        self.history[core.START_STEP - 1] = [None, None, core.START_TOKENS]
        self.progress = core.START_STEP
        x = torch.tensor([[1, 3, 1, 3, 1, 5], [2, 6, 4, 6, 4, 1]])
        self.micros = []
        for offset in (0, 1, 2):
            row = x + offset
            y = row.roll(-1, 1)
            y[0, 0] = -100
            self.micros.append((row, y))
        self.count = 11
        for i in range(3):
            self.history[core.START_STEP + i] = [None, self.count, core.START_TOKENS + (i + 1) * self.count,
                                                  .001, 3., None]

    def states(self):
        return [dict(reference_rank=i, epoch=0, updates_in_epoch=self.progress) for i in range(4)]

    def restore(self, step, tokens, states):
        core.check_cursor(step, tokens, states, self.history)
        self.progress = step

    def take(self, step, tokens):
        assert self.progress == step and tokens == self.history[step - 1][2]
        self.progress += 1
        x, y = self.micros[step - core.START_STEP]
        return core.Batch([(x[:1], y[:1]), (x[1:], y[1:])], [[step]], self.count, 'mask', 'ids', step, step, .001, 3.)


def tiny_core(rule):
    torch.manual_seed(91)
    model = RecallMoE(MoeConfig(vocab_size=19, hidden_size=16, intermediate_size=12, num_hidden_layers=2,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                                max_position_embeddings=12, num_experts=4, num_experts_per_tok=2,
                                ce_chunk_tokens=4, gradient_checkpointing=True))
    replay = TinyReplay()
    cfg = replay.cfg
    params = list(model.parameters())
    opt = torch.optim.AdamW([dict(params=[p for p in params if p.ndim >= 2], weight_decay=.02),
                             dict(params=[p for p in params if p.ndim < 2], weight_decay=0.)],
                            lr=.001, betas=cfg['betas'], eps=cfg['epsilon'], fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., step / 2))
    # Fill the historical AdamW slots without running a production-length prefix.
    for p in params:
        opt.state[p].update(step=torch.tensor(float(core.START_STEP)), exp_avg=torch.zeros_like(p),
                            exp_avg_sq=torch.zeros_like(p))
    sched.last_epoch = core.START_STEP
    sched._last_lr = [.001, .001]
    for group in opt.param_groups:
        group['lr'] = .001
    for block in model.blocks:
        block.moe.load_bias_updates.fill_(core.START_STEP)
    model.enable_recall(rule)
    gate_opt = torch.optim.AdamW(model.gates.parameters(), lr=core.GATE_LR, betas=cfg['betas'],
                                 eps=cfg['epsilon'], weight_decay=0.) if model.gates else None
    return core.Core(model, opt, sched, gate_opt, replay, dict(contract='tiny'))


@pytest.mark.parametrize('rule', ('standard', 'soft_detach'))
def test_update_checkpoint_and_deterministic_restart(rule):
    run = tiny_core(rule)
    first = run.update()
    assert first['optimizer_step'] == core.START_STEP + 1 and first['effective_tokens_per_update'] == 11
    assert first['zero_gate_start'] == (rule != 'standard')
    assert all(row['valid_tokens'] == 11 and row['assignments'] == 22 for row in first['layers'])
    if rule == 'standard':
        assert first['gate_parameter_max_change'] is None
    else:
        assert first['gate_parameter_max_change'] > 0
    snapshot = run.state_dict()
    data = BytesIO()
    torch.save(snapshot, data)
    data.seek(0)
    saved = torch.load(data, weights_only=False)
    torch_value, numpy_value, python_value = torch.rand(2), np.random.random(), random.random()
    expected = run.update()
    expected_state = run.state_dict()
    restored = tiny_core(rule)
    bad = dict(saved, rule='sep_add')
    with pytest.raises(AssertionError):
        restored.load_state_dict(bad)
    bad = dict(saved, binding=dict(contract='other'))
    with pytest.raises(AssertionError):
        restored.load_state_dict(bad)
    bad = dict(saved, lane_states=deepcopy(saved['lane_states']))
    bad['lane_states'][0]['updates_in_epoch'] -= 1
    with pytest.raises(AssertionError):
        restored.load_state_dict(bad)
    restored.load_state_dict(saved)
    torch.testing.assert_close(torch.rand(2), torch_value, atol=0, rtol=0)
    assert np.random.random() == numpy_value and random.random() == python_value
    actual = restored.update()
    for name in ('optimizer_step', 'tokens_seen', 'lm_loss', 'total_loss', 'learning_rate', 'query_gradient_norms',
                 'key_gradient_norms', 'value_gradient_norms', 'router_gradient_norms', 'gate_gradient_norms', 'layers'):
        assert actual[name] == expected[name]
    actual_state = restored.state_dict()
    for name, value in expected_state['model'].items():
        torch.testing.assert_close(actual_state['model'][name], value, atol=0, rtol=0)
    assert actual_state['lane_states'] == expected_state['lane_states']
