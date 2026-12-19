import pytest
import torch

import ffn_opportunity as f
from test_ffn_credit import reference_content_inputs
from test_nat_gain import backbone, tokens


def test_pair_ids_and_rank_preserve_native_tie_membership():
    pairs = torch.tensor(f.PAIRS)
    expected = torch.arange(len(pairs))
    torch.testing.assert_close(f.pair_ids(pairs), expected)
    torch.testing.assert_close(f.pair_ids(pairs.flip(-1)), expected)
    scores = torch.tensor([[1., 1., 1., 1.], [3., 2., 2., 0.], [0., 3., 1., 2.]])
    native = scores.topk(2, dim=-1, sorted=False).indices
    order = f.rank_order(scores, native.flip(-1))
    torch.testing.assert_close(order[:, :2].sort(dim=-1).values, native.sort(dim=-1).values)
    ranked = scores.gather(-1, order)
    assert (ranked[:, :-1] >= ranked[:, 1:]).all()
    torch.testing.assert_close(order[0, :2], native[0].sort().values)
    remaining = torch.arange(4)[~torch.isin(torch.arange(4), native[0])]
    torch.testing.assert_close(order[0, 2:], remaining)
    damaged = native.clone()
    damaged[0, 0] = remaining[0]
    with pytest.raises(AssertionError, match='Top-2'):
        f.rank_order(scores, damaged)


@pytest.mark.parametrize('design', [('gg', None, None), ('fg', 'stack', 'g')])
@torch.no_grad()
def test_native_ce_and_ffn_capture(design):
    base = backbone(*design)
    arm = f.frozen_arm(base)
    assert arm.training and not arm.model.training
    assert all(not p.requires_grad for p in arm.parameters())
    x = tokens()[:, :8]
    target = x.roll(-1, dims=1)
    read = f.read_prefix(arm, x)
    residual, _ = reference_content_inputs(arm, arm.encode(x))
    torch.testing.assert_close(read['feature_ffn'], arm.model.layers[-1].norm2(residual))
    native = base(x, trace=True)
    torch.testing.assert_close(read['feature_current'], native['scores'][:, :, -1])
    archived = f.capture.nt.per_position_ce(native['logits'], target)
    result = f.measure_pairs(arm, read, target)
    assert 'logits' not in read and result['loss_pairs'].shape == (*x.shape, 6)
    assert result['native_pair'].dtype == result['ranks'].dtype == torch.uint8
    assert max(f.verify_native(result, archived).values()) <= f.CE_ATOL
    with pytest.raises(AssertionError, match='native_vs_u7'):
        f.verify_native(result, archived + .1)
    damaged = dict(result, loss_pairs=result['loss_pairs'] + .1)
    with pytest.raises(AssertionError, match='native_pair_vs_native'):
        f.verify_native(damaged, archived)


@torch.no_grad()
def test_suffix_and_answer_cannot_change_router_features():
    arm = f.frozen_arm(backbone('gg'))
    words = tokens()[:, :9]
    x, target = words[:, :-1], words[:, 1:]
    read = f.read_prefix(arm, x)
    f.check_suffix(arm, read, words)
    first = f.measure_pairs(arm, read, target)
    second = f.measure_pairs(arm, f.read_prefix(arm, x), (target + 1) % arm.model.vocab)
    for key in ('feature_ffn', 'feature_current', 'ranks', 'native_pair'):
        torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
        assert not first[key].requires_grad
    assert not torch.equal(first['loss_pairs'], second['loss_pairs'])
