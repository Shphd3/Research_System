from copy import deepcopy

import numpy as np
import pytest
import torch

import e103_train as train
from test_e99_fork import TAIL, X, fixture, one_thread
from test_e103_query import LR, native_step, set_rates


def test_schedule_width_and_short_runs_share_original_horizon():
    cfg = dict(arch=dict(depth=6, heads=4, dim=256, hidden=256), batch=32)
    assert train.model_config(cfg, 256) is cfg
    big = train.model_config(cfg, 512)
    assert big == dict(arch=dict(depth=6, heads=8, dim=512, hidden=512), batch=32)
    for stop in train.STOPS:
        spec = train.options('e70a2', 'native', 'learned', stop=stop)
        dev, checkpoints = train.schedule(spec)
        assert dev[-1] == checkpoints[-1] == stop
        assert checkpoints == ((1536, 2048) if stop == 2048 else (stop,))
        assert spec['block'] == 128 and train.END == 2048
    pilot = train.options('e70a2', 'fixed', 'learned', trigger=4, pilot=True)
    assert train.schedule(pilot) == ((0, 8), (8,)) and pilot['block'] == 4
    with pytest.raises(AssertionError):
        train.options('e70a2', 'native', 'learned', trigger=4, pilot=True)


def test_window_switch_native_comparison_and_dev_isolation(monkeypatch):
    native, native_opt = fixture()
    model, opt = fixture()
    for optimizer in (native_opt, opt):
        set_rates(optimizer)
    spec = train.options('e70a2', 'fixed', 'learned', trigger=4, pilot=True)
    stage = train.attach(model, opt, spec, TAIL)
    assert not hasattr(native, 'stage')
    never_split = [True] * model.heads
    target = X.roll(-1, 1)
    staged_rows, native_rows = [], []
    monkeypatch.setattr(train.engine, 'snapshot', deepcopy)
    for step in range(1, 9):
        staged_rows.append(train.query.iteration(dict(bf16=True, lb=.01), model, opt, X, target, LR))
        if step <= 4:
            native_rows.append(native_step(native, native_opt, target))
        if step not in (4, 8):
            continue
        audit = train.close_window(model, step, 4 * X.numel(), never_split)
        assert audit['outcomes']['all']['tokens'] == 4 * X.numel()
        assert all(h['alpha_used'] == float(step == 8) for h in audit['heads'])
        assert all(h['alpha_next'] == 1. for h in audit['heads'])
        if step == 4:
            staged, shared = train.native_snapshot(model, opt), train.native_snapshot(native, native_opt)
            rows, ref = torch.stack(staged_rows), torch.stack(native_rows)
            assert train.pilot_difference(staged, shared, rows, ref)['exact']
            changed = ref.clone()
            changed[0, 0] += .01
            mismatch = train.pilot_difference(staged, shared, rows, changed)
            assert not mismatch['exact'] and mismatch['ce_max_abs'] > 0.
        else:
            assert any(row['norm'] > 0. for row in audit['weight_differences']['q'])
    words = torch.cat((X, target[:, -1:]), dim=1).numpy().astype(np.uint16)
    before = deepcopy(stage.state_dict())
    arrays, stats = train.evaluate(model, words, 2 * TAIL.numpy(), TAIL, spec, batch=2, bf16=False)
    assert model.training and arrays['values'].shape == (*X.shape, 3) and stats['overall']['n'] == X.numel()
    train.e99.exact_tree(stage.state_dict(), before)


@pytest.mark.parametrize('policy,rule', [('native', 'learned'), ('replay', 'permuted')])
def test_checkpoint_and_optimizer_restore(tmp_path, monkeypatch, policy, rule):
    model, opt = fixture()
    set_rates(opt)
    spec = train.options('e70a2', policy, rule)
    spec['block'] = 2
    cfg = dict(arch=dict(vocab=len(TAIL)), bf16=True, lb=.01)
    stage = train.attach(model, opt, spec, TAIL)
    target = X.roll(-1, 1)
    for _ in range(2):
        if stage is None:
            native_step(model, opt, target)
        else:
            train.query.iteration(cfg, model, opt, X, target, LR)
    if stage is not None:
        train.close_window(model, 2, 2 * X.numel(), [True] * model.heads, override=[.5, 1.])
    monkeypatch.setattr(train.engine, 'make_model', lambda _: fixture())
    monkeypatch.setattr(train.engine, 'rate', lambda *_: LR.item())
    monkeypatch.setattr(train.engine, 'snapshot', deepcopy)
    monkeypatch.setattr(train.engine, 'pack_rng', lambda m, o, c, step, tokens: dict(
        model=m.state_dict(), optimizer=o.state_dict(), config=c, step=step, tokens=tokens,
        data_cursor=step, coordinate=train.e70.COORDINATE, rng=(torch.get_rng_state(), None)))
    path = tmp_path / 'final.pt'
    train.save_checkpoint(path, model, opt, cfg, spec, 2)
    digest = train.u.sha(path)
    assert train.audit_reload(path, digest, model, opt, X, cfg, spec, 2)['exact']
    with pytest.raises(AssertionError):
        train.load_checkpoint(path, sha256='wrong')
    restored, restored_opt, saved = train.load_checkpoint(path, sha256=digest)
    assert saved['stage_config'] == spec and saved['step'] == saved['data_cursor'] == 2
    assert hasattr(restored, 'stage') == (stage is not None)
    train.e99.exact_tree(restored.state_dict(), model.state_dict())
    train.e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
