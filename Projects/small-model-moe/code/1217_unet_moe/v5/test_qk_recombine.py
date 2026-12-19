import numpy as np
import pytest
import torch

import qk_recombine as recombine


def test_all_eight_masks_select_whole_components_and_preserve_buffers():
    joint = {name: torch.zeros(2) for name in recombine.STATE_KEYS}
    final = {name: tensor.clone() for name, tensor in joint.items()}
    for bit, names in enumerate(recombine.COMPONENTS, 1):
        for name in names:
            final[name].fill_(bit)
    for mask in recombine.MASKS:
        got = recombine.combine(joint, final, mask)
        for flag, names in zip(mask, recombine.COMPONENTS, strict=True):
            for name in names:
                assert got[name] is (joint, final)[flag][name]
        for name in recombine.FROZEN:
            assert got[name] is joint[name]
    assert [recombine.mask_label(m) for m in recombine.MASKS] == [f'm{i:03b}' for i in range(8)]
    with pytest.raises(AssertionError):
        recombine.combine(joint, dict(final, Q=torch.zeros(3)), (0, 0, 0))
    with pytest.raises(AssertionError):
        recombine.combine(joint, dict(final, W=torch.ones(2)), (1, 1, 1))


def test_hard_route_reads_visible_cues_and_only_the_gate_bit_changes_routes():
    warm = recombine.core.Head(4, 2)
    spec = dict(read='hard', credit='soft', scale=1., jitter=0., split=False, p0=.75)
    model = recombine.gain.Gain(warm, spec, seed=123, mode='gain').eval()
    joint = {k: v.clone() for k, v in model.state_dict().items()}
    joint['A'].zero_()
    joint['A'][0, 0] = 1
    joint['A'][1, 0] = -1
    joint['B'].fill_(1)
    joint['gate.head.weight'].zero_()
    joint['gate.head.weight'][0, 0] = 1
    joint['gate.head.weight'][1, 0] = -1
    joint['gate.head.bias'].zero_()
    final = {k: v.clone() for k, v in joint.items()}
    final['gate.head.weight'].neg_()
    final['V'].fill_(3)
    final['Q'].fill_(2)
    x = torch.zeros((1, 2, 45), dtype=torch.long)
    x[0, :, 42] = torch.tensor([71, 72])
    x[..., 43] = 83
    for mask in recombine.MASKS:
        model.load_state_dict(recombine.combine(joint, final, mask), strict=True)
        expected = [[1, 0]] if mask[0] else [[0, 1]]
        np.testing.assert_array_equal(recombine.hard_routes(model, x), expected)
        x[..., 0] += 1
        np.testing.assert_array_equal(recombine.hard_routes(model, x), expected)


def test_flip_counts_distinguish_switches_and_wrong_from_switched_losses():
    before = np.array([True, False, False, True, True])
    after = np.array([False, False, True, True, False])
    switched = np.array([True, True, True, False, False])
    assert recombine.flips(before, after, switched) == dict(correct_to_wrong=2, wrong_to_correct=1,
        switches=3, switches_and_wrong=2, switches_correct_to_wrong=1)
    with pytest.raises(AssertionError):
        recombine.flips(before, after, switched[:-1])


def test_world_strata_and_reference_differences():
    worlds = [1, 2, 3]
    clean = np.zeros((4, 2), dtype=int)
    points = [dict(n=2, risk=.05, accuracy=1., attn_acc=1., attn_mass=1., nll=.5)] * 4
    rows = []
    for world in reversed(worlds):
        for panel in recombine.PANELS:
            for mask in recombine.MASKS:
                stats = recombine.mask_metrics(points, clean, clean, clean, clean, clean, .04)
                stats['tail_risk'] = world + sum(mask) * world
                rows.append(dict(world=world, panel=panel, mask=recombine.mask_label(mask), arm='route',
                                 hit=world != 3, joint=world == 2, **stats))
    summary, paired = recombine.summarize(rows, worlds)
    strata = {r['subset']: r['worlds'] for r in summary if r['panel'] == 'old_seen' and r['mask'] == 'm001'}
    assert strata == dict(all=3, hit=2, joint=1)
    seen = {r['reference']: r for r in paired if r['panel'] == 'old_seen' and r['mask'] == 'm001'}
    assert seen['m000']['estimate'] == 2 and seen['m111']['estimate'] == -4
    samples = np.array([1, 2, 3])[recombine.confirmation.bootstrap_indices(3)].mean(1)
    np.testing.assert_array_equal([seen['m000']['lo'], seen['m000']['hi']], np.percentile(samples, [2.5, 97.5]))
    with pytest.raises(AssertionError):
        recombine.summarize(rows[:-1], worlds)
