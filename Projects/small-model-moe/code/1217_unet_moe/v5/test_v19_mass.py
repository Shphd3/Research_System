import numpy as np
import pytest
import torch

import v19_mass as mass


def test_select_arms_from_full_v19_archive():
    labels = 'jfs7 jls5 s5 eqs7 vds7 mbs7 rps7 nas7 nfs7 nss7 nws7'.split()
    archived = []
    for label in labels:
        arm = dict(label=label)
        if label == 's5':
            arm.update(mode='shared', view='none')
        elif label in mass.ARMS:
            arm.update(mode='fused', view='prefix+scores')
        archived.append(arm)
    selected = mass.select_arms(archived)
    assert set(selected) == set(mass.ARMS)
    assert all(selected[arm['label']] is arm for arm in archived if arm['label'] in mass.ARMS)
    with pytest.raises(AssertionError, match='missing U16 arms'):
        mass.select_arms([arm for arm in archived if arm['label'] != 'eqs7'])
    with pytest.raises(AssertionError, match='duplicate U16 arm'):
        mass.select_arms([*archived, selected['eqs7']])
    for label, view in (('s5', 'prefix+scores'), ('eqs7', 'prefix')):
        altered = [dict(arm, view=view) if arm['label'] == label else arm for arm in archived]
        with pytest.raises(AssertionError, match=label):
            mass.select_arms(altered)


def score(probabilities, target):
    groups = np.array([0, 1, 2, 3])
    tail = torch.from_numpy(mass.vocabulary_partition(groups, 4))
    classes = tuple(mask.nonzero(as_tuple=True)[0] for mask in (~tail, tail))
    logits = torch.tensor([probabilities], dtype=torch.float64).log()
    gold = torch.tensor([target])
    values = mass.decompose(logits, gold, tail, classes).numpy()
    native = -logits.log_softmax(-1).gather(-1, gold[:, None]).squeeze(-1).numpy()
    mass.audit_batch(values, native)
    return dict(zip(mass.METRICS, values[:, 0], strict=True))


def test_mass_shift_preserves_conditional_loss_and_prediction():
    start = score([.30, .30, .30, .10], 2)
    final = score([.40, .40, .15, .05], 2)
    assert final['tail_mass'] == pytest.approx(.2)
    assert final['group_nll'] - start['group_nll'] == pytest.approx(np.log(2))
    assert final['nll'] - start['nll'] == pytest.approx(np.log(2))
    assert final['within_nll'] == pytest.approx(start['within_nll'])
    assert start['within_accuracy'] == final['within_accuracy'] == 1
    assert final['accuracy'] == 0


def test_conditional_shift_preserves_group_mass_and_loss():
    start = score([.25, .25, .40, .10], 2)
    final = score([.25, .25, .10, .40], 2)
    assert final['tail_mass'] == pytest.approx(start['tail_mass'])
    assert final['group_nll'] == pytest.approx(start['group_nll'])
    assert final['nll'] - start['nll'] == pytest.approx(np.log(4))
    assert final['within_nll'] - start['within_nll'] == pytest.approx(np.log(4))
    assert start['accuracy'] == start['within_accuracy'] == 1
    assert final['accuracy'] == final['within_accuracy'] == 0


def test_stable_when_gold_class_probability_underflows(monkeypatch):
    logits = torch.tensor([[[1000., 999., -999., -1000.], [0., 0., 0., 0.]]], dtype=torch.float32)
    gold = torch.tensor([[3, 0]])
    tail = torch.tensor([False, False, True, True])
    classes = (torch.tensor([0, 1]), torch.tensor([2, 3]))
    monkeypatch.setattr(mass, 'POSITION_CHUNK', 1)
    values = mass.decompose(logits, gold, tail, classes)
    native = -logits.double().log_softmax(-1).gather(-1, gold[..., None]).squeeze(-1)
    residuals = mass.audit_batch(values.numpy(), native.numpy())
    assert residuals.max() < 1e-12
    assert values[3, 0, 0] == 0 and values[2, 0, 0] > 1
    assert values[4:, 0, 1].tolist() == [1., 1.]
    corrupted = values.numpy().copy()
    corrupted[1, 0, 0] += 1e-4
    with pytest.raises(AssertionError):
        mass.audit_batch(corrupted, native.numpy())
    with pytest.raises(AssertionError):
        mass.audit_batch(values.numpy(), native.numpy() + 1e-4)


@pytest.mark.parametrize('groups,vocab', (([0, 1], 2), ([2, 3], 2), ([-1, 2], 2), ([0, 1, 2], 4)))
def test_invalid_vocabulary_support(groups, vocab):
    with pytest.raises(AssertionError):
        mass.vocabulary_partition(np.array(groups), vocab)


def test_bucket_alignment_and_denominators():
    groups = np.arange(4)
    rows = np.array([[0, 2, 0, 2], [1, 3, 0, 3]])
    tail = mass.vocabulary_partition(groups, len(groups))
    masks = mass.nt.data.test_masks(rows, groups, batch=1)
    counts = np.stack([masks[key].sum(1) for key in mass.nr.BUCKETS], axis=-1)
    mass.validate_support(rows, tail, masks, counts)
    np.testing.assert_array_equal(counts, [[3, 1, 2, 1, 1, 1, 0], [3, 1, 2, 1, 1, 0, 1]])
    np.testing.assert_array_equal(mass.nr.document_sums(np.array([[1., 2., 3.], [4., 5., 6.]]), masks),
                                  [[6, 2, 4, 1, 3, 3, 0], [15, 5, 10, 4, 6, 0, 6]])
    with pytest.raises(AssertionError):
        mass.validate_support(rows[::-1], tail, masks, counts[::-1])
    with pytest.raises(AssertionError):
        mass.validate_support(rows, tail, masks, counts + 1)
    with pytest.raises(AssertionError):
        mass.validate_support(rows, tail, dict(masks, tail=masks['common']), counts)


def test_paired_effects_use_shared_position_denominators_and_draws():
    counts = np.tile(np.array([[1], [3]]), (1, len(mass.nr.BUCKETS)))
    counts[:, -1] = 0
    shape = (4, len(mass.ARMS), len(mass.STAGES), *counts.shape, len(mass.METRICS))
    sums = np.zeros(shape)
    base = mass.ARMS.index(mass.CONTROL)
    sums[:, base, 1] = -counts[..., None]
    sums[:, base, 2] = counts[..., None]
    sums[:, 0, 1] = -3 * counts[..., None]
    sums[:, 0, 2] = 2 * counts[..., None]
    rows = list(mass.paired_rows(sums, counts, draws=16))
    index = {(row['arm'], row['contrast'], row['metric'], row['bucket']): row for row in rows}
    for name, point in (('mix_minus_start', -3.), ('final_minus_mix', 5.), ('final_minus_start', 2.),
                        ('mix', -2.), ('final', 1.), ('extra_forgetting', 3.)):
        row = index['s5', name, 'nll', 'all']
        assert row['point'] == row['lower'] == row['upper'] == point
        assert row['n'] == row['n_models'] == 4 and row['valid_draws'] == 16
    empty = index['s5', 'mix', 'nll', 'tail_separate']
    assert empty['n'] == empty['valid_draws'] == 0 and empty['point'] is None
    model = list(mass.summary_rows(dict(model='pooled', lm='pooled'), sums.mean(0), counts, 4))
    row, = (r for r in model if (r['arm'], r['stage'], r['bucket']) == ('s5', 'final', 'all'))
    assert row['n'] == 4 and row['nll_sum'] == 8. and row['nll'] == 2.
