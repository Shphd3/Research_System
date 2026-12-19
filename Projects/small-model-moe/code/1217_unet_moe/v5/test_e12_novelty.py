import math

import numpy as np
import pytest
import torch

import e1_retention as retention


COMMON = torch.tensor([True, True, False, False, False])


def classes(common):
    return tuple(mask.nonzero(as_tuple=True)[0] for mask in (common, ~common))


def test_matches_direct_set_calculation_and_ignores_future_tokens(monkeypatch):
    monkeypatch.setattr(retention, 'CHUNK', 3)
    # Each row is one document. Repeated occurrences contribute one vocabulary type.
    words = torch.tensor([[2, 2, 0, 3, 2], [1, 1, 4, 4, 0]])
    x, y = words[:, :-1], words[:, 1:]
    masses = torch.tensor([2., 3., 5., 7., 11.])
    logits = masses.log().expand(*x.shape, len(masses))
    actual = retention.decompose_novelty(logits, x, y, COMMON)
    expected = torch.empty_like(actual)
    for b, row in enumerate(words.tolist()):
        for t, gold in enumerate(row[1:]):
            prefix = set(row[:t + 1])
            group = {i for i in range(len(masses)) if COMMON[i] == COMMON[gold]}
            subset = group & prefix if gold in prefix else group - prefix
            group_mass = sum(float(masses[i]) for i in group)
            subset_mass = sum(float(masses[i]) for i in subset)
            expected[:, b, t] = torch.tensor([math.log(group_mass / subset_mass),
                                               math.log(subset_mass / float(masses[gold]))])
    torch.testing.assert_close(actual, expected)
    assert actual[1, 0, 0] == 0.  # The current input is the only seen member.
    assert actual[0, 0, 1] == 0.  # No common member has appeared yet.
    changed_x = x.clone()
    changed_x[:, 2:] = 0
    changed = retention.decompose_novelty(logits, changed_x, y, COMMON)
    torch.testing.assert_close(changed[..., :2], actual[..., :2], atol=0., rtol=0.)
    within = retention.decompose(logits, y, COMMON, classes(COMMON))[2]
    retention.check_novelty(actual.numpy(), within.numpy())


def test_large_logits_keep_rare_status_and_choice_in_log_space():
    x = torch.tensor([[2, 2, 2, 2]])
    y = torch.tensor([[3, 3, 2, 3]])
    logits = torch.tensor([[[1e8, 1e8, 0., -1e8, -1e8],
                            [4., 5., -1e8, -1e8, -1e8],
                            [1., 1., 0., -60., -60.],
                            [1., 1., -60., 0., -1e8]]])
    actual = retention.decompose_novelty(logits, x, y, COMMON)
    status, choice = actual[:, 0]
    torch.testing.assert_close(status[:2], torch.tensor([1e8, math.log(1.5)]))
    torch.testing.assert_close(choice[:2], torch.full((2,), math.log(2.)))
    assert choice[2] == 0.
    assert status[2].item() == pytest.approx(2 * math.exp(-60), rel=1e-5, abs=0.)
    assert status[3].item() == pytest.approx(math.exp(-60), rel=1e-5, abs=0.)
    within = retention.decompose(logits, y, COMMON, classes(COMMON))[2]
    retention.check_novelty(actual.numpy(), within.numpy())
    broken = actual.numpy().copy()
    broken[:, 0, 1] += .01
    with pytest.raises(AssertionError):
        retention.check_novelty(broken, within.numpy())


def test_profile_uses_one_forward_per_batch_and_preserves_legacy_sums():
    class Model(torch.nn.Module):
        mode = 'standard'

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            logits = (x[..., None] == torch.arange(len(COMMON))).float() * 2.
            return dict(logits=logits)

    held = torch.tensor([[2, 2, 0, 3], [1, 1, 4, 4], [3, 4, 3, 1]])
    groups = np.array([0, 1, 2, 2, 2])
    masks = retention.data.test_masks(held.numpy(), groups)
    counts = np.stack([masks[key].sum(-1) for key in retention.nr.BUCKETS], axis=-1)
    model = Model()
    legacy, private, timing = retention.measured_profile(model, held, 2, masks, COMMON, initial=False)
    assert model.calls == 2 and private is None and 'novelty_max_abs' not in timing
    measured, _, timing, extra = retention.measured_profile(model, held, 2, masks, COMMON,
                                                            initial=False, novelty=True)
    assert model.calls == 4 and timing['novelty_max_abs'] <= retention.CE_ATOL
    np.testing.assert_array_equal(measured, legacy)
    _, _, _, whole = retention.measured_profile(model, held, len(held), masks, COMMON, initial=False, novelty=True)
    assert model.calls == 5
    np.testing.assert_array_equal(extra, whole)
    assert extra.shape == (2, len(held), len(retention.nr.BUCKETS))
    stages = np.stack([measured] * 3)
    identity = dict(run='fixture', lm='fixture', mode='standard')
    levels = list(retention.level_rows(identity, (0, 1, 2), stages, counts, np.zeros_like(counts)))
    rows = list(retention.novelty_rows(levels, np.stack([extra] * 3)))
    assert len(rows) == 3 * len(retention.nr.BUCKETS)
    for row in rows:
        n = row['n']
        if n:
            assert row['status_nll'] == row['status_nll_sum'] / n
            assert row['choice_nll'] == row['choice_nll_sum'] / n
            assert row['status_nll'] + row['choice_nll'] == pytest.approx(row['within_nll'], abs=retention.CE_ATOL)
        else:
            assert row['status_nll'] is row['choice_nll'] is None
            assert row['status_nll_sum'] == row['choice_nll_sum'] == 0.


@pytest.mark.parametrize('flag, enabled', [([], False), (['--novelty'], True)])
def test_cli_novelty_is_opt_in(monkeypatch, flag, enabled):
    monkeypatch.setattr(retention, 'run', lambda tag, tags, *, novelty: (tag, tags, novelty))
    assert retention.main(['out', 'fixture', *flag]) == ('out', ['fixture'], enabled)
