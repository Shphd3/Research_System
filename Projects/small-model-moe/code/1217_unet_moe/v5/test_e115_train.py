import numpy as np
import pytest
import torch

import e115_train as train
from test_e113_pulse import Toy
from test_e115_prepare import sample


def model_for(lexicon):
    model = Toy().train()
    vocab = len(lexicon.groups)
    model.weight = torch.nn.Parameter(torch.sin(torch.arange(float(vocab * vocab)).reshape(vocab, vocab) / 3))
    return model


def test_only_a_feeds_training_and_measure_uses_exactly_three_variants():
    panel, _, _, _, _, _, lexicon = sample()
    batch = train.pulse.pulse_batch(panel)
    changed_b = panel['prefixes'].copy()
    changed_b[:, 1] = 0
    changed = dict(panel, prefixes=changed_b, b_cross=np.zeros_like(panel['b_cross']))
    other_batch = train.pulse.pulse_batch(changed)
    for key in batch:
        np.testing.assert_array_equal(batch[key], other_batch[key])
    model = model_for(lexicon)
    result = train.measure(model, panel, lexicon.groups)
    a, b = panel['prefixes'].transpose(1, 0, 2, 3)
    expected = np.stack((a, b, panel['b_cross']))
    np.testing.assert_array_equal(torch.cat(model.seen).numpy().reshape(expected.shape), expected)
    np.testing.assert_array_equal(result['variant_names'], ['A', 'B', 'B_cross'])
    np.testing.assert_array_equal(result['source_row'][1], result['source_row'][2])
    assert result['nll'].shape == (3, 1, 2) and result['valid'].all() and model.training
    np.testing.assert_allclose(result['nll'], result['log_z'] - result['target_logit'], atol=5e-7)
    np.testing.assert_allclose(result['nll'], result['class_nll'] + result['within_nll'], atol=5e-7)
    wrong_groups = lexicon.groups.copy()
    wrong_groups[panel['y']] = 0
    with pytest.raises(AssertionError):
        train.measure(model, panel, wrong_groups)


def test_original_orientation_gives_expected_even_and_odd_components():
    panel, _, _, _, _, _, lexicon = sample()
    raw = train.measure(model_for(lexicon), panel, lexicon.groups)
    x_matches = np.arange(2)[None, :] == raw['arm_context'][:, :1]
    desired = np.array([[[0., 0.]], [[6., 4.]], [[-2., 8.]]])
    baseline = np.full_like(desired, 10.)
    x = dict(raw, nll=baseline - np.where(x_matches, desired, 0.))
    y = dict(raw, nll=baseline - np.where(x_matches, 0., desired))
    result = train.cross_contrasts(x, y, dict(raw, nll=baseline))
    np.testing.assert_array_equal(result['D_B'], [[6., 4.]])
    np.testing.assert_array_equal(result['D_B_cross'], [[-2., 8.]])
    np.testing.assert_array_equal(result['long_context'], [[2., 6.]])
    np.testing.assert_array_equal(result['last_word'], [[4., -2.]])
    with pytest.raises(AssertionError):
        train.cross_contrasts(x, dict(y, source_row=y['source_row'][:, :, ::-1]), dict(raw, nll=baseline))


@pytest.mark.parametrize('field', ['b_cross', 'b_cross_offset', 'cue_bpe_width'])
def test_corrupt_cross_is_rejected_before_forward(field):
    panel, _, _, _, _, _, lexicon = sample()
    panel[field] = panel[field].copy()
    panel[field].flat[0] += 1
    model = model_for(lexicon)
    with pytest.raises(AssertionError):
        train.measure(model, panel, lexicon.groups)
    assert not model.seen


def test_wrong_prepare_kind_rejected(tmp_path):
    train.u.save(tmp_path / 'manifest.json', dict(kind='v5_e113_prepare'))
    with pytest.raises(AssertionError):
        train.open_prepared(tmp_path)


def test_run_patches_restore_after_failure(monkeypatch):
    original = (train.base.prepare.open_prepared, train.pulse._evaluation_inputs,
                train.pulse.VARIANTS, train.base.snapshot_code, train.u.seal)

    def stop(tag, pair_tag, at, pilot):
        assert (tag, pair_tag, at, pilot) == ('out', 'e115', 512, True)
        assert train.base.prepare.open_prepared is train.open_prepared
        assert train.pulse._evaluation_inputs is train.evaluation_inputs
        assert train.pulse.VARIANTS == train.VARIANTS
        assert train.base.snapshot_code is train.snapshot_code
        assert train.u.seal is not original[-1]
        raise RuntimeError('stop')

    monkeypatch.setattr(train.base, 'run', stop)
    with pytest.raises(RuntimeError, match='stop'):
        train.run('out', 'e115', 512, True)
    restored = (train.base.prepare.open_prepared, train.pulse._evaluation_inputs,
                train.pulse.VARIANTS, train.base.snapshot_code, train.u.seal)
    assert restored == original
