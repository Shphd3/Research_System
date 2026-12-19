import pytest
import torch

from e1_model import E1
import e53_speed as speed
from test_e1_model import X, base_model, one_thread


def test_rotation_and_replay_steps():
    tags = ('a', 'b', 'c', 'd', 'e')
    blocks = list(speed.replay_blocks())
    assert [i for i, _ in blocks] == list(range(7))
    assert [len(steps) for _, steps in blocks] == [8] + [16] * 6
    assert [step for _, steps in blocks for step in steps] == list(range(1, 105))
    assert [speed.rotation(tags, i)[0] for i in range(6)] == [*tags, 'a']
    for i in range(6):
        assert set(speed.rotation(tags, i)) == set(tags)


def test_timer_brackets_only_work(monkeypatch):
    calls = []
    labels = iter(('begin', 'end'))
    times = iter((9., 9.75))

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            self.label = next(labels)

        def record(self):
            calls.append(self.label)

        def elapsed_time(self, other):
            assert (self.label, other.label) == ('begin', 'end')
            assert calls[-1] == 'time'
            return 600.

    def clock():
        calls.append('time')
        return next(times)

    monkeypatch.setattr(speed.torch.cuda, 'Event', Event)
    monkeypatch.setattr(speed.torch.cuda, 'synchronize', lambda _: calls.append('sync'))
    monkeypatch.setattr(speed, 'perf_counter', clock)
    result, duration = speed.timed(torch.device('cuda', 0), lambda: calls.append('work') or 7)
    assert result == 7 and duration == {'wall_seconds': .75, 'cuda_seconds': .6}
    assert calls == ['sync', 'time', 'begin', 'work', 'end', 'sync', 'time']


@pytest.mark.parametrize('rule', (None, 'soft_detach'))
@torch.inference_mode()
def test_cached_block_excludes_prefill_and_counts_history_tokens(rule, monkeypatch):
    base = base_model()
    model = E1(base, 'standard' if rule is None else 'continuous', reuse_gate=rule,
               ffn_execution='selected').eval()
    if rule is not None:
        for gate in model.adapters:
            gate.bias.fill_(.3)
    forward = speed.sparse.forward
    calls = []

    def observed(active, tokens, **kwargs):
        calls.append(('forward', tokens.shape[1]))
        return forward(active, tokens, **kwargs)

    def measure(device, work):
        assert device.type == 'cpu' and calls == [('forward', 2)]
        calls.append('begin')
        result = work()
        calls.append('end')
        return result, {'wall_seconds': 2., 'cuda_seconds': 1.}

    monkeypatch.setattr(speed.sparse, 'forward', observed)
    duration, prefill_bytes, end_bytes = speed.cached_block(model, X, 2, 3, measure)
    assert calls == [('forward', 2), 'begin', ('forward', 1), ('forward', 1), ('forward', 1), 'end']
    per_position = X.shape[0] * (2 * base.dim * base.depth * 4 + (X.element_size() if rule else 0))
    assert prefill_bytes == 2 * per_position and end_bytes == 5 * per_position
    assert duration == {'wall_seconds': 2., 'cuda_seconds': 1.}
    comparison = speed.compare_cache(model, X, 2, 3, bf16=False)
    assert comparison['positions'] == 3 * X.shape[0]
    assert comparison['max_abs'] < 2e-6 and comparison['top1_matches'] == comparison['positions']


def test_replay_uses_archived_tolerance_and_exact_counts():
    exposure = dict(inputs=4096, answers=4096)
    losses = dict(ce=2., aux=.5, objective=2.005)
    actual = dict(losses, probe_layer=None, **dict.fromkeys(speed.trainer.PROBE_COUNTS, 0))
    archive = {key: str(value) for key, value in dict(actual, step=9, phase='mix', **exposure).items()}
    archive['probe_layer'] = ''
    checked = speed.replay_check('a', 9, dict(actual, ce=2.000006), archive, exposure, 'digest')
    assert checked['ce_error'] == pytest.approx(6e-6) and not checked['warmup']
    with pytest.raises(AssertionError):
        speed.replay_check('a', 9, dict(actual, ce=2.000008), archive, exposure, 'digest')
    with pytest.raises(AssertionError):
        speed.replay_check('a', 9, actual, dict(archive, answers='4095'), exposure, 'digest')


def test_summary_uses_ratio_of_totals_and_block_median():
    rows = [speed.timing_row('a', phase, i, 1, 1, 100, dict(wall_seconds=float(i), cuda_seconds=float(i) / 2),
                             answers=90 if phase == 'train' else None)
            for phase in ('train', 'full', 'decode') for i in range(1, 7)]
    train, full, decode = speed.summarize(rows, ('a',))
    assert train['answers'] == 540 and full['answers'] is decode['answers'] is None
    assert train['tokens'] == 600 and train['wall_tokens_per_second'] == pytest.approx(600 / 21)
    assert train['wall_median_block_tokens_per_second'] == pytest.approx((100 / 3 + 100 / 4) / 2)
