import numpy as np
import pytest
import torch

import e101_train as train
from test_e99_fork import TAIL, X, fixture, one_thread


def test_coordinate_schedule_and_pilot_requirements():
    stop, block, dev, saves = train.schedule(False)
    assert (stop, block, saves) == (2048, 128, (1536, 2048))
    assert dev == tuple(sorted({0, *train.base.EVALUATIONS, 256, 384, 640, 768, 896, 1152, 1408}))
    assert train.schedule(True) == (8, 4, (0, 8), (8,))
    spec = train.options('e70a2', 'fixed', 'learned', trigger=4, pilot=True)
    assert (spec['start'], spec['trigger'], spec['layer'], spec['block']) == (0, 4, 4, 4)
    with pytest.raises(AssertionError):
        train.options('e70a2', 'adaptive', 'learned', trigger=4, pilot=True)
    with pytest.raises(AssertionError):
        train.options('e70b', 'fixed', 'prior', trigger=1537)


def test_replay_shape_range_and_values():
    values = [[0., 1., .5, .25] for _ in range(16)]
    assert train.validate_replay(values, 16, 4) == values
    for invalid in (values[:15], [[0.] * 3] + values[1:], [[0., 0., 1.1, 0.]] + values[1:],
                    [[0., 0., float('nan'), 0.]] + values[1:], [[0., 0., True, 0.]] + values[1:]):
        with pytest.raises(AssertionError):
            train.validate_replay(invalid, 16, 4)


def step(model, opt):
    for group in opt.param_groups:
        group['lr'] = torch.tensor(.002)
        group['scale'] = 1.
    return train.iteration(dict(bf16=False, lb=.01), model, opt, X, X.roll(-1, 1), torch.tensor(.002))


def test_pilot_switch_eval_and_window_accounting():
    model, opt = fixture()
    spec = train.options('e70a2', 'fixed', 'learned', trigger=4, pilot=True)
    control = train.attach(model, opt, spec, TAIL)
    before = train.engine.snapshot(control.state_dict())
    assert train.forward_audit(model, X, True)['exact_logits']
    train.base.exact_tree(control.state_dict(), before)
    never = [True] * model.heads
    for i in range(1, 9):
        row = step(model, opt)
        assert row.shape == (4 + model.depth * model.experts,)
        assert torch.isfinite(row).all()
        if i % 4 == 0:
            audit = train.close_window(model, i, 4 * X.numel(), never)
            assert audit['steps'] == 4 and audit['even_steps'] == audit['odd_steps'] == 2
            assert all(route['tokens'] == 4 * X.numel() for route in audit['routes'].values())
            for heads in audit['weight_differences'].values():
                assert all(head['exact_equal'] for head in heads) if i == 4 else any(not head['exact_equal'] for head in heads)
            assert [h['alpha_used'] for h in audit['heads']] == [float(i == 8)] * model.heads
            assert [h['alpha_next'] for h in audit['heads']] == [1.] * model.heads
            assert not control.route_tokens.any()
        if i == 5:
            before = train.engine.snapshot(control.state_dict())
            words = torch.cat((X, X[:, :1]), dim=1).numpy().astype(np.uint16)
            arrays, stats = train.evaluate(model, words, 2 * TAIL.numpy(), TAIL, spec, batch=2, bf16=False)
            assert model.training and arrays['values'].shape == (*X.shape, 3)
            assert stats['overall']['n'] == X.numel()
            train.base.exact_tree(control.state_dict(), before)


@pytest.mark.parametrize('rule', ('learned', 'permute'))
def test_checkpoint_restores_effective_membership_optimizer_rng_and_prediction(tmp_path, monkeypatch, rule):
    cfg = dict(arch=dict(vocab=TAIL.numel()), bf16=False, lb=.01)
    spec = train.options('e70a2', 'replay', rule)
    spec['block'] = 2
    model, opt = fixture()
    control = train.attach(model, opt, spec, TAIL)
    for _ in range(2):
        step(model, opt)
    train.close_window(model, 2, 2 * X.numel(), [True] * model.heads, override=[.25, .75])
    monkeypatch.setattr(train.engine, 'make_model', lambda cfg: fixture())
    monkeypatch.setattr(train.engine, 'rate', lambda *_: .002)
    monkeypatch.setattr(train.engine, 'pack_rng', lambda m, o, c, step, tokens: dict(
        model=m.state_dict(), optimizer=o.state_dict(), config=c, step=step, tokens=tokens,
        data_cursor=step, coordinate=train.e70.COORDINATE, rng=(torch.get_rng_state(), None)))
    path = tmp_path / 'stage.pt'
    train.save_checkpoint(path, model, opt, cfg, spec, 2)
    expected_rng = torch.get_rng_state()
    digest = train.u.sha(path)
    with pytest.raises(AssertionError):
        train.load_checkpoint(path, sha256='wrong')
    assert train.audit_reload(path, digest, model, opt, X, cfg, spec, 2)['exact']
    torch.rand(3)
    restored, restored_opt, saved = train.load_checkpoint(path, sha256=digest)
    assert torch.equal(expected_rng, torch.get_rng_state())
    assert saved['step'] == saved['data_cursor'] == 2
    assert saved['stage_config'] == spec
    train.base.exact_tree(restored.stage.tail, control.tail)
    train.base.exact_tree(restored.stage.alpha, torch.tensor([.25, .75]))
    train.base.exact_tree(step(restored, restored_opt), step(model, opt))
    train.base.exact_tree(restored.state_dict(), model.state_dict())
    train.base.exact_tree(restored_opt.state_dict(), opt.state_dict())
