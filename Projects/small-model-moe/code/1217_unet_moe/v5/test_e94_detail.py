from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

import e1_train as train
import e4_profile as profile
import e94_detail as detail
from test_e76_focus import TOKENS, one_thread, pair
from test_e82_policy import config as policy_config


def config(method):
    return dict(policy_config('policy_frequency'), mix=1024, review=64,
                eval_steps=[0, 1024, 1088], detail_write=method)


BASELINE_GATES = (None, 'rec_match_half', 'soft_detach')


def baseline_config(gate):
    cfg = config('pc')
    del cfg['focus']
    if gate is None:
        del cfg['reuse_gate']
        cfg.update(mode='standard', adapter_lr=0.)
    else:
        cfg.update(reuse_gate=gate, adapter_lr=.0006)
    return cfg


@pytest.mark.parametrize('gate', BASELINE_GATES)
def test_baseline_config_scope(gate):
    cfg = baseline_config(gate)
    train.validate_config(cfg)
    for options in (dict(detail_write='norm'), dict(detail_write='random'), dict(mode='split'),
                    dict(lm='e70b'), dict(corpus='dclm_extra'), dict(ffn_execution=None),
                    dict(v_scale=1.), dict(row_source='output'), dict(row_scope='tail'), dict(row_scale=1.),
                    dict(mix_credit='policy_flat'), dict(mix_extra=.1), dict(mix=512), dict(review=32),
                    dict(qk_scale=1.), dict(review_credit='within_common'), dict(query_basis='rotate'),
                    dict(q_fallback='ce'), dict(credit_path='both'), dict(ffn_split='plain'),
                    dict(reuse_gate='soft_plain'), dict(adapter_lr=.0006 if gate is None else 0.)):
        with pytest.raises(AssertionError):
            train.validate_config(cfg | options)
    if gate is None:
        for reuse_gate in ('rec_match_half', 'soft_detach'):
            with pytest.raises(AssertionError):
                train.validate_config(dict(cfg, reuse_gate=reuse_gate))


def test_config_scope():
    for method in detail.METHODS:
        train.validate_config(config(method))
    cfg = config('pc')
    for options in (dict(detail_write='other'), dict(lm='e70b'), dict(mix=256), dict(review=8),
                    dict(row_scale=1.), dict(v_scale=1.), dict(credit_path='body'), dict(ffn_split='prefix'),
                    dict(q_fallback='ce'), dict(new_option=True), dict(focus=dict(cfg['focus'], head=2))):
        with pytest.raises(AssertionError):
            train.validate_config(cfg | options)


def test_signed_parent_axis_and_rng_independence():
    head = torch.nn.Linear(3, 2, bias=False)
    norm = torch.nn.LayerNorm(3)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[-2., 1., 0.], [-4., 2., 0.]]))
        norm.weight.copy_(torch.tensor([1., 2., 1.]))
    base = SimpleNamespace(lm_head=head, final_norm=norm)
    rng = torch.get_rng_state().clone()
    axes, record = detail.initialize(base)
    repeat, other = detail.initialize(base)
    torch.testing.assert_close(axes, repeat, rtol=0., atol=0.)
    torch.testing.assert_close(axes[0], torch.tensor([1., -1., 0.], dtype=torch.float64) / np.sqrt(2))
    assert record['gram_eigenvalues'] == pytest.approx([40., 0.])
    assert record['axis_sha256'] == other['axis_sha256'] and torch.equal(torch.get_rng_state(), rng)
    assert not axes.requires_grad


@pytest.mark.parametrize('method', detail.METHODS)
def test_geometry_precision_and_zero_expert(method):
    axes = torch.eye(3, dtype=torch.float64)[:2]
    delta = torch.tensor([[[2., 3., -1.], [-1., 0., .5]], [[4., -2., 1.], [0., 1., 0.]],
                          [[0., 0., 0.], [0., 0., 0.]]])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        write, native, pc, random, target = detail.transform(delta, axes, method)
    work = delta.double()
    ref = work * work.new_tensor([1., 2., 2.])
    reference_target = ref.square().sum((-2, -1))
    expected = {'pc': ref, 'norm': work.clone(), 'random': work * work.new_tensor([2., 1., 2.])}[method]
    if method != 'pc':
        scale = (reference_target[:2] / expected[:2].square().sum((-2, -1))).sqrt()
        expected[:2] *= scale[:, None, None]
    torch.testing.assert_close(write, expected, rtol=1e-14, atol=0.)
    torch.testing.assert_close(native, work.square().sum((-2, -1)), rtol=1e-14, atol=0.)
    torch.testing.assert_close(pc, work[..., 0].square().sum(-1), rtol=1e-14, atol=0.)
    torch.testing.assert_close(random, work[..., 1].square().sum(-1), rtol=1e-14, atol=0.)
    torch.testing.assert_close(target, reference_target, rtol=1e-14, atol=0.)
    torch.testing.assert_close(write.square().sum((-2, -1)), reference_target, rtol=1e-14, atol=0.)
    assert not write[-1].count_nonzero() and target[0] != target[1]


@pytest.mark.parametrize('arm_cfg', [config(method) for method in detail.METHODS]
                         + [baseline_config(gate) for gate in BASELINE_GATES],
                         ids=['focus-pc', 'focus-norm', 'focus-random', 'standard-pc', 'recall-pc', 'soft-pc'])
def test_one_native_step_input4_w2_only_and_review_restore(arm_cfg, tmp_path, monkeypatch):
    train.validate_config(arm_cfg)
    monkeypatch.setattr(train, 'PARENT_STEPS', 0)
    cfg = dict(arm_cfg, mix=1, review=1, eval_steps=[0, 1, 2])
    method = cfg['detail_write']
    native_cfg = {key: value for key, value in cfg.items() if key != 'detail_write'}
    _, active = pair(cfg)
    _, native = pair(native_cfg)
    train.verify_tree(active.state_dict(), native.state_dict())
    with torch.no_grad():
        train.verify_tree(active(TOKENS), native(TOKENS))
    arch = {key: getattr(active.base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    assert train.parameter_budget(active) == train.parameter_budget(native) == profile.report.parameter_counts(
        arch, cfg['mode'], reuse_gate=cfg.get('reuse_gate'), focus=cfg.get('focus'))
    assert detail.axis_hashes(active.detail_axes) == active.detail_receipt['axis_sha256']
    assert not hasattr(native, 'detail_axes')
    y = TOKENS.roll(-1, 1)
    keep = torch.ones_like(y, dtype=torch.bool)
    groups = train.credit_groups(np.array([0, 1] + [2] * (active.base.vocab - 2)), y.device, cfg)

    def optimizers(model):
        base = torch.optim.AdamW(model.base.parameters(), lr=torch.tensor(cfg['lr']), weight_decay=.05, foreach=False)
        return base, train.adapter_optimizer(model, cfg['adapter_lr'])

    base, adapters = optimizers(active)
    control_base, control_adapters = optimizers(native)
    standard = cfg['mode'] == 'standard'
    assert (adapters is None) == (control_adapters is None) == standard
    assert len(active.adapters) == (0 if standard else active.base.depth)
    clocks = [] if standard else [0] * active.base.depth
    control_clocks = clocks.copy()
    before = detail.capture(active.base)
    embedding = active.base.tok_emb.weight.detach().clone()
    with patch.object(base, 'step', wraps=base.step) as step, FlopCounterMode(display=False) as active_cost:
        mix = train.update(active, base, adapters, TOKENS, y, keep, 1, cfg, clocks, groups=groups)
        assert step.call_count == 1
    with FlopCounterMode(display=False) as native_cost:
        control = train.update(native, control_base, control_adapters, TOKENS, y, keep, 1,
                               dict(native_cfg, row_scale=1.), control_clocks, groups=groups)
    assert clocks == control_clocks == ([] if standard else [1] * active.base.depth)
    extra = detail.matrix_flops(active.base.hidden, active.base.dim, active.base.experts)
    assert active_cost.get_total_flops() - native_cost.get_total_flops() == extra
    fields = detail.audit(mix, cfg, 'mix')
    assert fields['dw_enabled'] == 1 and fields['dw_native_sq'] > 0.
    assert {key: value for key, value in mix.items() if key not in fields} == control
    expected, *_ = detail.transform(detail.capture(native.base) - before, active.detail_axes, method)
    train.verify_tree(detail.capture(active.base), (before.double() + expected).float())
    expected_state = native.state_dict()
    expected_state['base.tok_emb.weight'] = embedding + 4. * (expected_state['base.tok_emb.weight'] - embedding)
    for layer, value in zip(detail.LAYERS, detail.capture(active.base), strict=True):
        expected_state[f'base.layers.{layer}.expert_w2'] = value
    train.verify_tree(active.state_dict(), expected_state)
    for actual, reference in zip(active.parameters(), native.parameters(), strict=True):
        train.verify_tree(actual.grad, reference.grad)
    train.verify_tree(base.state_dict(), control_base.state_dict())
    if not standard:
        train.verify_tree(adapters.state_dict(), control_adapters.state_dict())

    path = tmp_path / 'mix.pt'
    refs = {'base_fingerprint': 'fixture'}
    progress = dict(step=1, answers=y.numel(), adapter_steps=clocks.copy())
    torch.save(dict(config=cfg, references=refs, step=1, data_cursor=1, tokens=y.numel(), progress=progress,
                    model=active.state_dict(), optimizer=base.state_dict(),
                    adapter_optimizer=None if standard else adapters.state_dict(),
                    rng=torch.get_rng_state()), path)

    def digest(file):
        return sha256(file.read_bytes()).hexdigest()

    arm = dict(cfg=cfg, root=tmp_path, refs=refs, finish=dict(checkpoints={'mix.pt': digest(path)}))
    _, restored = pair(cfg)
    restored_base, restored_adapters = optimizers(restored)
    engine = SimpleNamespace(snapshot=lambda tree: tree, load_rng=torch.set_rng_state)
    with torch.random.fork_rng(devices=[]):
        restored_clocks = profile.restore_mix_update(SimpleNamespace(sha=digest), engine, arm,
                                                       restored, restored_base, restored_adapters, progress)
    with patch.object(detail, 'apply', side_effect=AssertionError('Review must use native AdamW')):
        review = train.update(active, base, adapters, TOKENS, y, y < 2, 2, cfg, clocks, groups=groups)
        replay = train.update(restored, restored_base, restored_adapters, TOKENS, y, y < 2, 2, native_cfg,
                              restored_clocks, groups=groups)
    assert detail.audit(review, cfg, 'review') == dict.fromkeys(detail.FIELDS, 0.)
    assert {key: value for key, value in review.items() if key not in detail.FIELDS} == replay
    train.verify_tree(active.state_dict(), restored.state_dict())
    train.verify_tree(base.state_dict(), restored_base.state_dict())
    assert (restored_adapters is None) == standard
    if not standard:
        train.verify_tree(adapters.state_dict(), restored_adapters.state_dict())
    assert clocks == restored_clocks == ([] if standard else [2] * active.base.depth)
    train.check_clocks(active, base, adapters, 2, clocks)
    train.check_clocks(restored, restored_base, restored_adapters, 2, restored_clocks)
    assert detail.axis_hashes(active.detail_axes) == restored.detail_receipt['axis_sha256']


@pytest.mark.parametrize('arm_cfg', [config('pc')] + [baseline_config(gate) for gate in BASELINE_GATES],
                         ids=['focus', 'standard', 'recall', 'soft'])
def test_profile_samples_only_phase_boundaries(arm_cfg):
    cfg = dict(arm_cfg, mix=3, review=2)
    trace = [dict(step=i, phase='mix' if i <= 3 else 'review', probe_layer='', dw_enabled=int(i <= 3))
             for i in range(1, 6)]
    assert profile.sample_steps(trace, cfg, 6) == ({(-1, True): 1, (-1, False): 4}, {1, 4})
    with pytest.raises(AssertionError):
        profile.sample_steps([dict(trace[0], dw_enabled=0), *trace[1:]], cfg, 6)


@pytest.mark.parametrize('method, tag', [('frequency', 'e93t'), ('shuffle', 'e93s'),
                                        ('ce', 'e93b'), ('constant', 'e93c')])
@pytest.mark.parametrize('legacy', [False, True])
def test_q_fallback_event_totals_and_sealed_writer_scope(tmp_path, method, tag, legacy):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    report = profile.report
    archived_sha = 'fc179516370c3982888fc365142b9e8dac551cfed57e6c6ee912b2b0681d003c'
    current_sha = sha256(b'current trainer fixture').hexdigest()
    cfg = dict(q_fallback=method, mode='continuous', lr=.003)
    arm = dict(root=tmp_path, tag=tag, cfg=cfg, trainer_source_sha256=archived_sha if legacy else current_sha,
               finish=dict(events=dict(last_step=2, last_token=4)))
    trace = []
    with train.event_writer(tmp_path) as events:
        emit = events.log

        def log(*args, guide, **kwargs):
            if legacy:
                guide = {key: pair for key, pair in guide.items() if key != 'qf_bce'}
            emit(*args, guide=guide, **kwargs)

        for step, phase in enumerate(('mix', 'review'), 1):
            mix = phase == 'mix'
            teacher = mix and method in train.e93_fallback.TEACHERS
            mass, p, a = (torch.tensor([[value, value]]) for value in (0., .2, 1.))
            tail = torch.tensor([[mix, False]])
            keep = torch.ones_like(tail)
            qf = train.e93_fallback.fields((None, mass, p, a), tail, keep, mix,
                                         torch.tensor(.75) if teacher else None)
            credit_raw, credit_coefficient = (2., .05) if mix else (0., 0.)
            credit = dict(credit_raw=credit_raw, credit_coefficient=credit_coefficient,
                          credit_weighted=credit_raw * credit_coefficient,
                          credit_denominator=2, credit_count=int(mix))
            ce, aux = 2., 1.
            objective = ce + train.BALANCE * aux + credit['credit_weighted'] + qf['qf_bce_weighted']
            row = dict(step=step, phase=phase, answers=2, answers_total=2 * step, ce=ce, aux=aux,
                       probe_raw=None, objective=objective, **credit, **qf)
            train.log_update(SimpleNamespace(log=log), row, cfg['lr'])
            trace.append(dict(row, tokens=row['answers_total']))
    report.audit_events(arm, trace)

    for wrong_arm in (dict(arm, tag='other'), dict(arm, trainer_source_sha256=current_sha)) if legacy else (
            dict(arm, trainer_source_sha256=archived_sha),):
        with pytest.raises((AssertionError, KeyError)):
            report.audit_events(wrong_arm, trace)

    scalars = EventAccumulator.Scalars

    def altered_value(self, name):
        points = scalars(self, name)
        if name == 'updates/objective':
            return [SimpleNamespace(step=p.step, value=p.value + .125) for p in points]
        return points

    with patch.object(EventAccumulator, 'Scalars', altered_value), pytest.raises(AssertionError):
        report.audit_events(arm, trace)
    with pytest.raises(AssertionError):
        report.audit_events(arm, [dict(trace[0], qf_bce_raw=trace[0]['qf_bce_raw'] + .125), trace[1]])
