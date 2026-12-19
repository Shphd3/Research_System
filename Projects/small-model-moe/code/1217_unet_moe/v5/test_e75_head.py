from copy import deepcopy

import pytest
import torch

import e1_report as report
import e1_train as train
from per_layer import PerLayer


def config():
    return dict(lm='e70a2', corpus='dclm_e2e', train_start=train.E2E_RANGES['e2e_train'][0],
                test_start=train.E2E_RANGES['e2e_dev'][0], test_rows=1, batch=16, mix=1, review=1,
                eval_steps=[0, 1, 2], mode='standard', seed=75, lr=.003, adapter_lr=.001,
                spread=.25, offset=-.25, public=.55, cut=.95, stride=4, ffn_execution='selected',
                head_write=dict(layer=4, head=3, part='qk', scale=.25, phase='both'))


def test_head_write_config_scope():
    cfg = config()
    train.validate_config(cfg)
    for gate in ('soft_detach', 'rec_match_half'):
        train.validate_config(dict(cfg, lm='e70b', mode='continuous', reuse_gate=gate, qk_scale=.5, v_scale=2.))
    for other in (dict(lm='../e70a2'), dict(lm='legacy'), dict(mode='split'), dict(mode='continuous'),
                  dict(mode='continuous', reuse_gate='soft_plain'), dict(ffn_execution=None),
                  dict(mix_credit='first_tail', mix_extra=1.)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **other))
    for other in (dict(layer=True), dict(layer=6), dict(head=-1), dict(head=4), dict(head=1.0),
                  dict(part='v'), dict(phase='eval'), dict(scale=True), dict(scale=-.1),
                  dict(scale=float('inf')), dict(scale=float('nan')), dict(other=True)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, head_write=dict(cfg['head_write'], **other)))
    train.validate_config(dict(cfg, head_write=dict(cfg['head_write'], scale=0.)))


@pytest.mark.parametrize('part, scale, phase, step, active', [
    ('q', .25, 'mix', 1, 1), ('q', .25, 'mix', 2, 0),
    ('k', 0., 'review', 1, 0), ('k', 0., 'review', 2, 1),
    ('qk', .25, 'both', 2, 1), ('qk', 1., 'both', 1, 0),
])
def test_real_update_scales_only_head_rows(part, scale, phase, step, active):
    cfg = config()
    cfg['head_write'] = dict(cfg['head_write'], part=part, scale=scale, phase=phase)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(75)
        base = PerLayer(vocab=13, dim=8, heads=4, span=4, experts=4, hidden=8,
                        depth=6, balance='aux', rotary=True)
    model = train.build_model(base, cfg)
    optimizer = torch.optim.AdamW(base.parameters(), lr=.003, betas=(.9, .95), weight_decay=.2, foreach=False)
    for param in base.parameters():
        param.grad = torch.full_like(param, .125)
    optimizer.step()
    control, native = deepcopy((model, optimizer))
    old = {name: param.detach().clone() for name, param in base.named_parameters()}
    x = torch.tensor([[1, 2, 1, 4], [3, 1, 4, 2]])
    y = x.roll(-1, dims=1)
    keep = torch.ones_like(x, dtype=torch.bool)
    baseline_cfg = {key: value for key, value in cfg.items() if key != 'head_write'}
    baseline = train.update(control, native, None, x, y, keep, step, baseline_cfg, [])
    actual = train.update(model, optimizer, None, x, y, keep, step, cfg, [])
    fields = {key: actual.pop(key) for key in train.HEAD_WRITE_FIELDS}
    assert actual == baseline
    assert fields == dict(head_write_active=active, head_write_parameters=active * len(part) * 2 * 8)
    train.verify_tree(optimizer.state_dict(), native.state_dict())
    train.clock(optimizer, base.parameters(), 2)
    native_params = dict(control.base.named_parameters())
    names = {f'layers.4.attn.{site}_proj.weight' for site in part}
    for name, param in base.named_parameters():
        reference = native_params[name]
        torch.testing.assert_close(param.grad, reference.grad, atol=0., rtol=0.)
        expected = reference.detach().clone()
        if name in names:
            rows = slice(6, 8)
            assert torch.count_nonzero(expected[rows] - old[name][rows])
            if active:
                expected[rows] = old[name][rows] + (expected[rows] - old[name][rows]) * scale
        torch.testing.assert_close(param, expected, atol=0., rtol=0.)
    settings = train.head_write_settings(cfg, dim=base.dim, heads=base.heads)
    assert settings['output_rows'] == [6, 8]
    assert settings['triggered_steps'] == (0 if scale == 1. else 2 if phase == 'both' else 1)
    label = 'mix' if step == 1 else 'review'
    saved = {key: str(value) for key, value in fields.items()}
    assert report.audit_head_write(saved, cfg, label, settings) == fields
    with pytest.raises(AssertionError):
        report.audit_head_write(dict(saved, head_write_parameters='1'), cfg, label, settings)
    assert report.audit_head_write({}, baseline_cfg, label, None) == {}
