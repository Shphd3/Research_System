from copy import deepcopy

import numpy as np
import pytest
import torch

import e66_delivery as delivery
from e1_model import E1
from test_e1_model import X, base_model, one_thread


def test_unordered_membership_primary_and_native_weight_mass():
    native = torch.tensor([[[0, 1], [0, 1], [0, 1], [0, 1]]])
    alternate = torch.tensor([[[1, 0], [0, 2], [2, 3], [2, 1]]])
    weights = torch.tensor([.75, .25]).expand_as(native)
    masks = torch.tensor([[[True, True, True, True]], [[True, True, False, False]],
                          [[False, False, False, False]]])
    assert delivery.routing_totals(native, alternate, weights, masks).tolist() == [
        [4., 3., 3., 1., 2.], [2., 1., 1., 0., .25], [0., 0., 0., 0., 0.]]


def test_router_only_transplant_matches_donor_when_other_weights_are_equal_and_restores():
    native, donor = (E1(base_model(), 'standard', ffn_execution='selected').eval() for _ in range(2))
    originals = deepcopy(native.state_dict())
    with torch.no_grad():
        for weight in delivery.router_weights(donor):
            weight.copy_(weight.flip(0))
        expected = delivery.trainer.predict(donor, X)
        baseline = delivery.trainer.predict(native, X)
        assert not torch.equal(expected, baseline)
        with pytest.raises(RuntimeError, match='restore'):
            with delivery.use_routers(native, delivery.router_weights(donor)):
                for name, value in native.state_dict().items():
                    want = donor.state_dict()[name] if name.endswith('router.weight') else originals[name]
                    assert torch.equal(value, want), name
                torch.testing.assert_close(delivery.trainer.predict(native, X), expected, atol=0., rtol=0.)
                raise RuntimeError('restore')
        restored = native.state_dict()
        delivery.trainer.verify_tree(restored, originals)
        for name, original in originals.items():
            assert torch.equal(restored[name].flatten().contiguous().view(torch.uint8),
                               original.flatten().contiguous().view(torch.uint8)), name
        torch.testing.assert_close(delivery.trainer.predict(native, X), baseline, atol=0., rtol=0.)


def test_factual_capture_reconstructs_dispatch_and_keeps_bucket_denominators():
    model = E1(base_model(), 'standard', ffn_execution='selected').eval()
    all_positions = np.ones((len(X), X.shape[1] - 1), dtype=bool)
    masks = {key: all_positions.copy() for key in delivery.nr.BUCKETS}
    masks['common'][1] = False
    masks['tail_first'][:] = False
    counts = np.stack([masks[key].sum(-1) for key in delivery.nr.BUCKETS], axis=1)
    _, baseline, _ = delivery.trainer.evaluate(model, X, 1, masks)
    routers = delivery.router_weights(model)
    measured, totals = delivery.measure_fixed_inputs(model, X, 1, masks, {'native': routers})
    np.testing.assert_array_equal(measured, baseline)
    assert not totals[..., 1:].any()
    rows = list(delivery.routing_rows('native', ('native',), totals, counts))
    by_bucket = {row['bucket']: row for row in rows if row['layer'] == 0}
    assert by_bucket['all']['positions'] == 10 and by_bucket['common']['positions'] == 5
    assert by_bucket['tail_first']['pair_change_rate'] is None
    changed = baseline + .25 * counts
    levels = {row['bucket']: row for row in delivery.loss_rows('native', {'native': baseline, 'donor': changed}, counts)
              if row['run'] == 'donor'}
    assert levels['common']['n'] == 5 and levels['common']['delta_nats'] == pytest.approx(.25)
    assert levels['tail_first']['delta_nats'] is None
