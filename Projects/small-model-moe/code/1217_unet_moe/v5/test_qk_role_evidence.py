import pytest
import torch

import qk_role_evidence as evidence
from test_qk_bridge import fixture


@torch.no_grad()
def test_deletion_variants_match_separate_native_forwards():
    base, _, _, x = fixture()
    base.eval()
    logits = evidence.variant_logits(base, x)
    torch.testing.assert_close(logits[0], base(x, last=True)['logits'])
    for idx, column in enumerate(evidence.QUERY_COLUMNS, 1):
        def delete_component(module, inputs, packed_embeddings):
            result = packed_embeddings.clone()
            result[:, -1] -= module.weight[x[:, column]] / 2
            return result

        hook = base.tok_emb.register_forward_hook(delete_component)
        try:
            expected = base(x, last=True)['logits']
        finally:
            hook.remove()
        torch.testing.assert_close(logits[idx], expected)


def test_calibration_uses_old_visible_inputs_and_standardizes_present_types(monkeypatch):
    base, _, _, x = fixture()
    monkeypatch.setattr(evidence, 'CALIBRATION_BATCHES', 1)
    old = x.repeat(22, 1)[:64]
    training = torch.stack((old, old))
    first, cost = evidence.calibrate(base, training, 11)
    changed = training.clone()
    changed[1].fill_(-1)
    repeated, _ = evidence.calibrate(base, changed, 11)
    torch.testing.assert_close(first, repeated, atol=0, rtol=0)
    assert cost['backbone_forward_examples'] == 320 and cost['verification_forward_examples'] == 64
    assert first['count'].sum() == 256
    assert first['raw'][39, 2] == 1 and first['raw'][23, 2] == 0
    present = first['present_ids']
    torch.testing.assert_close(first['raw'][present, 1], first['count'][present].double().log())
    assert not first['raw'][first['count'] == 0].count_nonzero()
    assert not first['standardized'][first['count'] == 0].count_nonzero()
    torch.testing.assert_close(first['standardized'][present].mean(0), torch.zeros(3))
    donors = first['salience_donor_ids']
    assert torch.equal(donors.sort().values, present)
    assert torch.equal(first['permuted_salience'][present], first['standardized'][donors, 0])
    assert not base.training and all(p.grad is None for p in base.parameters())
    evidence.verify_coverage(first, training)
    changed = old.clone()
    changed[0, 40] = 26
    with pytest.raises(AssertionError, match='absent'):
        evidence.verify_coverage(first, changed)
    features = evidence.feature_table(first, 'proof_echo_only')
    assert torch.equal(features[:, 1], first['standardized'][:, 2])
    assert torch.equal(features[:, 0], torch.ones_like(features[:, 0]))
    assert not features[:, 2].count_nonzero()
