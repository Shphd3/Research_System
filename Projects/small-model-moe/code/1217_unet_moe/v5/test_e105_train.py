from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

import e105_train as train
from test_e99_fork import TAIL, X, fixture, one_thread
from test_e105_write import CFG, LR, rates


CONFIG = dict(CFG, arch=dict(vocab=len(TAIL)))


def test_schedule_and_head_selection():
    assert train.base.schedule(train.options('e70a2', 'token'))[1] == (1536, 2048)
    for stop in (512, 1536):
        spec = train.options('e70b', 'global', stop=stop, width=512, head=8)
        assert train.base.schedule(spec)[1] == (stop,) and train.END == 2048
    pilot = train.options('e70a2', 'shuffle', pilot=True, trigger=4, head=2)
    assert train.base.schedule(pilot) == ((0, 8), (8,))
    model, opt = fixture()
    writer = train.attach(model, opt, CONFIG, pilot)
    assert writer.alpha.tolist() == [0., 0.]
    train.set_alpha(writer, pilot, 4)
    assert writer.alpha.tolist() == [0., 1.]
    with pytest.raises(AssertionError):
        train.options('e70a2', 'token', policy='replay', head=1)
    with pytest.raises(AssertionError):
        train.options('e70a2', 'token', policy='native', pilot=True, trigger=4)


def test_pilot_native_equivalence_then_actual_single_head_write(monkeypatch):
    model, opt = fixture()
    rates(opt)
    shared, shared_opt = deepcopy((model, opt))
    spec = train.options('e70a2', 'token', pilot=True, trigger=4, head=1)
    writer = train.attach(model, opt, CONFIG, spec)
    assert not hasattr(shared, 'writer')
    audit = train.WindowAudit(writer)
    monkeypatch.setattr(train.engine, 'snapshot', deepcopy)
    y = X.roll(-1, 1)
    rows, reference = [], []
    with patch.object(train.write.Writer, 'rewrite', audit.wrap(train.write.Writer.rewrite)):
        for step in range(1, 9):
            rows.append(train.write.iteration(CFG, model, opt, X, y, LR))
            if step <= 4:
                reference.append(train.engine.iteration(CFG, shared, shared_opt, X, y, LR))
            if step % 4:
                continue
            report = audit.close(writer, spec, step, 4 * X.numel())
            assert report['tokens'] == 4 * X.numel()
            active, inactive = report['heads']
            assert inactive['write_change_max'] == 0. and inactive['active_steps'] == 0
            if step == 4:
                assert active['alpha_used'] == 0. and active['alpha_next'] == 1.
                assert active['active_steps'] == 0 and active['write_change_max'] == 0.
                comparison = train.base.pilot_difference(train.base.native_snapshot(model, opt),
                                                         train.base.native_snapshot(shared, shared_opt),
                                                         torch.stack(rows), torch.stack(reference))
                assert comparison['exact']
            else:
                assert active['alpha_used'] == 1. and active['active_steps'] == 4
                assert active['write_change_max'] > 0. and active['step_norm_error_max_abs'] < 1e-6
    assert writer.steps.item() == 8 and not writer.window_steps.item()


@pytest.mark.parametrize('policy', ('native', 'replay'))
def test_reload_preserves_optimizer_writer_rng_and_prediction(tmp_path, monkeypatch, policy):
    spec = train.options('e70a2', 'token', policy=policy)
    spec['block'] = 2
    model, opt = fixture()
    rates(opt)
    writer = train.attach(model, opt, CONFIG, spec)
    iteration = train.engine.iteration if writer is None else train.write.iteration
    if writer is None:
        for _ in range(2):
            iteration(CFG, model, opt, X, X.roll(-1, 1), LR)
    else:
        monitor = train.WindowAudit(writer)
        with patch.object(train.write.Writer, 'rewrite', monitor.wrap(train.write.Writer.rewrite)):
            for _ in range(2):
                iteration(CFG, model, opt, X, X.roll(-1, 1), LR)
        receipt = monitor.close(writer, spec, 2, 2 * X.numel(), override=[.25, .75])
        assert [head['alpha_next'] for head in receipt['heads']] == [.25, .75]
    monkeypatch.setattr(train.engine, 'make_model', lambda _: fixture())
    monkeypatch.setattr(train.engine, 'snapshot', deepcopy)
    monkeypatch.setattr(train.engine, 'rate', lambda *_: LR.item())
    monkeypatch.setattr(train.engine, 'pack_rng', lambda m, o, c, step, tokens: dict(
        model=m.state_dict(), optimizer=o.state_dict(), config=c, step=step, tokens=tokens,
        data_cursor=step, coordinate=train.e70.COORDINATE, rng=(torch.get_rng_state(), None)))
    path = tmp_path / 'final.pt'
    train.base.save_checkpoint(path, model, opt, CONFIG, spec, 2)
    digest = train.u.sha(path)
    with pytest.raises(AssertionError):
        train.load_checkpoint(path, sha256='wrong')
    rng = torch.get_rng_state()
    torch.rand(5)
    restored, restored_opt, payload = train.load_checkpoint(path, sha256=digest)
    assert torch.equal(torch.get_rng_state(), rng)
    assert payload['stage_config'] == spec and hasattr(restored, 'writer') == (writer is not None)
    train.e99.exact_tree(restored.state_dict(), model.state_dict())
    train.e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    assert train.audit_reload(path, digest, model, opt, X, CONFIG, spec, 2)['exact']
