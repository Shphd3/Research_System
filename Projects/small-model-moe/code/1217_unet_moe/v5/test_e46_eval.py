from unittest.mock import patch

import pytest
import torch

import e1_model as model
import e1_train as train
import e32_sparse as sparse
import e40_recall as recall
import e46_eval as e46
from test_e1_model import base_model, one_thread
from test_e43_eval import TOKENS


@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_patched_head_matches_native_half_exactly(bf16):
    head = model.E1(base_model(), 'continuous', reuse_gate='rec_head', ffn_execution='selected').eval()
    half = model.E1(base_model(), 'continuous', reuse_gate='rec_half', ffn_execution='selected').eval()
    for gate in head.adapters:
        gate.weight[0, 0] = .125
        gate.bias.copy_(torch.tensor([.4, -.3]))
    half.load_state_dict(head.state_dict(), strict=True)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        full = head(TOKENS)['logits']
        with e46.half_read():
            patched = head(TOKENS)
        train.verify_tree(patched, half(TOKENS))
    assert not torch.equal(full, patched['logits'])
    assert sparse.recall_read is recall.recall_read


@torch.no_grad()
def test_match_half_retains_cue_and_is_causal_with_cache():
    active = model.E1(base_model(), 'continuous', reuse_gate='rec_match', ffn_execution='selected').eval()
    for gate in active.adapters:
        gate.weight[:, -1].copy_(torch.tensor([.35, -.25]))
    before = {key: value.clone() for key, value in active.state_dict().items()}
    expected_cue = torch.zeros_like(TOKENS, dtype=torch.bool)
    expected_cue[0, 4] = True
    expected_cue[1, 2:] = True
    with e46.half_read():
        with patch.object(sparse, 'recall_read', wraps=sparse.recall_read) as read:
            full = sparse.forward(active, TOKENS, trace=True)
        assert read.call_count == active.base.depth
        for call in read.call_args_list:
            cue = call.kwargs['cue']
            train.verify_tree(cue, expected_cue)
            expected = recall.recall_read(*call.args, cue=cue, alpha_scale=.5)
            no_cue = recall.recall_read(*call.args, cue=torch.zeros_like(cue), alpha_scale=.5)
            assert not torch.equal(expected, no_cue)
        changed = TOKENS.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % active.base.vocab
        future = sparse.forward(active, changed, trace=True)
        part = sparse.forward(active, TOKENS[:, :2], cache=(), trace=True)
        train.verify_tree(part['cache'].tokens, TOKENS[:, :2])
        parts = [part]
        for pos in range(2, TOKENS.shape[1]):
            part = sparse.forward(active, TOKENS[:, pos:pos + 1], cache=part['cache'], trace=True)
            train.verify_tree(part['cache'].tokens, TOKENS[:, :pos + 1])
            parts.append(part)
    assert sparse.recall_read is recall.recall_read and not active.training
    train.verify_tree(dict(active.state_dict()), before)
    for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
        train.verify_tree(future[key].narrow(axis, 0, 5), full[key].narrow(axis, 0, 5))
        torch.testing.assert_close(torch.cat([piece[key] for piece in parts], dim=axis), full[key],
                                   atol=2e-6, rtol=2e-5)
