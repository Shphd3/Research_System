import numpy as np
import pytest
import torch

import e113_train as train
from test_e113_pulse import Toy, panel


@pytest.mark.parametrize('pilot,expected', [
    (True, (8, (0, 1, 8), (0, 8), (1,))),
    (False, (2048, (0, 1, 8, 32, 128, 256, 1024, 2048), (0, 32, 256, 1024, 2048), (32,))),
])
@pytest.mark.parametrize('at', train.AT)
def test_plan_clock_and_capture_budget(pilot, expected, at):
    plan = train.schedule(pilot)
    assert plan == expected
    stop, scores, dev, checkpoints = plan
    reports = train.review.review.report_points(plan)
    bounds = (0, *reports)
    assert [row for lo, hi in zip(bounds[:-1], bounds[1:], strict=True) for row in range(lo, hi)] == list(range(stop))
    assert (set(scores) | set(dev) | set(checkpoints)) - {0} <= set(reports)
    assert stop >= 4 and train.ARMS == ('X', 'Y', 'skip', 'neutral')
    first, initial = train.start.coordinate(at)
    last, tokens = train.start.coordinate(at, stop)
    assert first == at + 1 and initial == at * train.e99.TOKENS_PER_STEP + 256
    assert last - first == stop and tokens - initial == stop * train.e99.TOKENS_PER_STEP


def test_pair_path_checks_analysis_and_input_alias(tmp_path, monkeypatch):
    monkeypatch.setattr(train.u, 'ROOT', tmp_path)
    (tmp_path / 'analysis').mkdir()
    (tmp_path / 'inputs').mkdir()
    archived = tmp_path / 'analysis' / 'pairs'
    archived.mkdir()
    assert train.pairs_path('pairs') == archived
    linked = tmp_path / 'inputs' / 'pairs'
    linked.symlink_to(archived, target_is_directory=True)
    assert train.pairs_path('pairs') == archived
    linked.unlink()
    linked.mkdir()
    with pytest.raises(AssertionError):
        train.pairs_path('pairs')
    archived.rmdir()
    assert train.pairs_path('pairs') == linked


def test_c_is_an_exact_ordered_view_and_packs_only_c(monkeypatch):
    monkeypatch.setattr(train.prepare.pairs, 'SPANS', ((0, 1), (1, 2), (2, 6)))
    monkeypatch.setattr(train.review.common, 'STEPS', 2)
    monkeypatch.setattr(train.start.e70, 'BATCH', 2)
    monkeypatch.setattr(train.start.e70, 'SPAN', 2)
    words = np.arange(21, dtype=np.uint16).reshape(7, 3)
    selected = train.continuation_rows(words, {'C': [2, 6]})
    assert np.shares_memory(selected, words)
    bundle, active = train.review.common.pack(selected, np.ones(21, dtype=int), 'mixed', 'cpu', batch=2)
    np.testing.assert_array_equal(bundle['x'].numpy().reshape(4, 2), words[2:6, :-1])
    np.testing.assert_array_equal(bundle['y'].numpy().reshape(4, 2), words[2:6, 1:])
    np.testing.assert_array_equal(active, [4, 4])
    with pytest.raises(AssertionError):
        train.continuation_rows(words, {'C': [1, 5]})


def test_pulse_inputs_ignore_b_but_scores_read_b(tmp_path):
    data = panel()
    model = Toy().train()
    groups = np.array([0, 2, 2, 0, 4])
    old = train.pulse.pulse_batch(data)
    train.save_scores(tmp_path / 'pre.npz', model, data, groups, -1, 512, 512 * 8192)
    data['prefixes'][:, 1, :, 0] = (data['prefixes'][:, 1, :, 0] + 1) % 5
    for variant in ('unrelated', 'matched'):
        invalid = ~data[f'b_{variant}_valid']
        data[f'b_{variant}_swap'][invalid] = data['prefixes'][invalid, 1]
    new = train.pulse.pulse_batch(data)
    for key in old:
        np.testing.assert_array_equal(old[key], new[key])
    train.save_scores(tmp_path / 'score_0.npz', model, data, groups, 0, *train.start.coordinate(512))
    pre, post = (train.review.review.train.read_npz(tmp_path / name) for name in ('pre.npz', 'score_0.npz'))
    np.testing.assert_array_equal(pre['nll'][0], post['nll'][0])
    assert np.any(pre['nll'][1] != post['nll'][1]) and model.training
    assert (post['local'], post['step'], post['tokens']) == (0, *train.start.coordinate(512))


def test_checkpoint_wrapper_pins_clock_and_next_batch(tmp_path, monkeypatch):
    cfg = {'bf16': True}
    x = torch.arange(6).reshape(2, 3)
    model, opt = object(), object()
    seen = []

    def save(path, saved_model, saved_opt, saved_cfg, **clock):
        assert path == tmp_path / 'step32.pt'
        assert (saved_model, saved_opt, saved_cfg) == (model, opt, cfg)
        seen.append('save')
        return dict(train.start.checkpoint_clock(**clock), sha256='receipt')

    def verify(path, receipt, saved_model, saved_opt, saved_cfg, batch):
        assert path == tmp_path / 'step32.pt' and batch is x
        assert (saved_model, saved_opt, saved_cfg) == (model, opt, cfg)
        assert receipt['arm'] == 'skip' and receipt['active_count'] == 0
        seen.append('reload')
        return dict(exact=True, logits_batch='first_review', step=receipt['step'], tokens=receipt['tokens'])

    monkeypatch.setattr(train.start, 'save_pulse', save)
    monkeypatch.setattr(train.start, 'verify_reload', verify)
    record = train.save_checkpoint(tmp_path, 'step32.pt', model, opt, cfg, 2048, 'skip', 32, 0, x, 'next_review')
    assert seen == ['save', 'reload']
    assert record['checkpoint']['review_steps'] == 32 and record['reload']['logits_batch'] == 'next_review'
    assert (record['reload']['step'], record['reload']['tokens']) == train.start.coordinate(2048, 32)
