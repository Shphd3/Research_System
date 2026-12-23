from copy import deepcopy

import numpy as np
import pytest
import torch

import e110_start as start


@pytest.mark.parametrize('at', start.STARTS)
def test_pulse_and_continuation_clock(at):
    assert start.coordinate(at) == (at + 1, at * 8192 + 256)
    assert start.coordinate(at, 7) == (at + 8, (at + 7) * 8192 + 256)
    state = start.checkpoint_clock(origin_step=at, arm='skip', review_steps=7, active_count=0)
    assert state['data_cursor'] == at + 8 and state['coordinate'] == start.COORDINATE
    assert start.check_clock(state) == state
    with pytest.raises(AssertionError, match='clock mismatch'):
        start.check_clock(dict(state, tokens=(at + 8) * 8192))
    with pytest.raises(AssertionError):
        start.check_clock(dict(state, active_count=256))


@pytest.mark.parametrize(('arm', 'active', 'review_steps'), [('skip', 0, 0), ('Y', 256, 3)])
def test_complete_cpu_reload_with_moments_rng_and_prediction(tmp_path, monkeypatch, arm, active, review_steps):
    class Model(torch.nn.Linear):
        def forward(self, x):
            return {'logits': super().forward(x)}

    def make_model(_):
        model = Model(2, 3)
        return model, torch.optim.AdamW(model.parameters(), lr=torch.tensor(.0002))

    def pack(model, opt, cfg, step, tokens):
        return dict(model=model.state_dict(), optimizer=opt.state_dict(), config=cfg,
                    step=step, tokens=tokens, rng=start.store_rng('cpu'))

    monkeypatch.setattr(start.engine, 'make_model', make_model)
    monkeypatch.setattr(start.engine, 'snapshot', deepcopy)
    monkeypatch.setattr(start.engine, 'pack_rng', pack)
    cfg = dict(bf16=False)
    model, opt = make_model(cfg)
    x = torch.tensor([[1., 2.], [3., 4.]])
    model(x)['logits'].sum().backward()
    opt.step()
    step, tokens = start.coordinate(2048, review_steps)
    for state in opt.state.values():
        state['step'].fill_(step)
    path = tmp_path / 'final.pt'
    receipt = start.save_pulse(path, model, opt, cfg, origin_step=2048, arm=arm,
                               review_steps=review_steps, active_count=active)
    torch.rand(3)
    restored, saved_opt, saved = start.load_pulse(path, sha256=receipt['sha256'])
    assert (saved['step'], saved['tokens'], saved['review_steps']) == (step, tokens, review_steps)
    start.e99.exact_tree(restored(x), model(x))
    start.e99.exact_tree(saved_opt.state_dict(), opt.state_dict())
    start.e99.exact_tree(start.store_rng('cpu'), saved['rng'])
    assert start.verify_reload(path, receipt, model, opt, cfg, x)['exact']
    with pytest.raises(AssertionError):
        start.load_pulse(path, sha256='wrong')


def test_event_uses_answer_slots_and_absolute_optimizer_step(tmp_path):
    start.u.save(tmp_path / 'config.json', {'lb': .01})
    update = dict(ce=0., aux=1., ce_xy=[1., 2.], loads=[[.5, .5]],
                  active_count=0, grad_norm=.2, clip_factor=1.)
    report = start.log_pulse(tmp_path, 2048, update, .01)
    assert report['count'] == 1 and report['last_step'] == 2049
    assert report['last_token'] == 2048 * 8192 + 256


def test_masks_and_raw_gradient_projection_keep_direction():
    rows = np.tile(np.array([1, 2, 0], dtype=np.uint16), (32, 1))
    x, mixed, common = start.natural_batch(rows, np.array([0, 1, 2]), 'cpu')
    assert x.shape == mixed.shape == common.shape == (32, 2)
    assert (mixed[:, 0] == 2).all() and (common[:, 0] == -100).all() and (common[:, 1] == 0).all()
    endpoints = {arm: {'p': torch.tensor([value])} for arm, value in (('X', -2.), ('Y', 2.), ('skip', 0.))}
    answer = {arm: {'p': torch.tensor([value])} for arm, value in (('X', 1.), ('Y', -1.), ('diff', 1.))}
    stats = start.update_alignment(endpoints, answer, {'all': ('p',), 'empty': ()})
    for report in stats.values():
        assert report['all']['cosine'] == -1. and report['all']['projection_coefficient'] == -2.
        assert report['empty']['projection_coefficient'] is None
