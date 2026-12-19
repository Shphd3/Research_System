from unittest.mock import patch

import numpy as np
import pytest
import torch

import v06_train as train
from ffn_credit import CREDITS, FFNCredit
from test_nat_gain import backbone, tokens
from test_v06_train import spec


def ffn_spec(credit='native', **options):
    return dict(dict(label=credit, mode='ffn', view='none', family='ffn', credit=credit,
                     lr={'gate': .01}, cut=.95), **options)


def test_ffn_config_and_shared_validation():
    cfg = dict(lm='toy', seed=7, draw=2, hook='G', batch=2, mix=1, review=1,
               train_start=160000, test_start=170000, test_rows=3, eval_steps=[0, 1, 2],
               arms=[spec('shared'), *(ffn_spec(credit) for credit in CREDITS)])
    train.validate_config(cfg)
    arm = ffn_spec()
    for invalid in (dict(arm, gate_std=0.), dict(arm, view='prefix'), dict(arm, cut=1.),
                    dict(arm, credit='unknown'), dict(arm, family='bad label'),
                    dict(arm, lr={'gain': .01}), *(dict(arm, lr={'gate': rate})
                    for rate in (0., -.01, float('inf'), float('nan')))):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, arms=[invalid]))
    with pytest.raises(AssertionError):
        train.validate_config(dict(cfg, arms=[spec('shared'), dict(arm, label='shared')]))


@pytest.mark.parametrize('credit', CREDITS)
def test_ffn_update_trace_restore_and_deployed_scoring(tmp_path, credit):
    base = backbone('fg', 'stack', 'g')
    cfg = ffn_spec(credit)
    model, optimizer = train.build_arm(base, cfg, {}, 7)
    assert isinstance(model, FFNCredit) and model.credit == credit
    original = base.layers[-1].router.weight
    weight = model.model.layers[-1].router.weight
    assert list(train.nt.trainables(model)) == ['model.layers.2.router.weight']
    group, = optimizer.param_groups
    assert group['name'] == 'gate' and group['params'][0] is weight and group['lr'] == cfg['lr']['gate']
    words = tokens()[:, :9]
    x, y = words[:, :-1], words[:, 1:]
    valid = torch.arange(x.shape[1]).expand_as(x) % 3 != 0
    n = int(valid.sum())

    def context_for(arm, text):
        return train.make_features(arm, text, 'none', None, {}, {})

    def advance(arm, opt, labels):
        return train.train_step(arm, opt, lambda text: arm.predict(*context_for(arm, text)),
                                x, labels, valid, cfg['cut'], frozen_router_weight=original)

    with torch.no_grad():
        native = base(x, trace=True)
        initial = model.predict(*context_for(model, x))
        assert initial['logits'].shape == (*x.shape, 1, base.vocab) and initial['log_gate'] is None
        torch.testing.assert_close(initial['logits'].squeeze(-2), native['logits'], atol=0, rtol=0)
        chosen = native['scores'][:, :, -1].topk(2, sorted=False).indices
        counts = torch.bincount(chosen[valid].flatten(), minlength=base.experts)
    head = model.model.lm_head
    with patch.object(head, 'forward', wraps=head.forward) as projection:
        update = advance(model, optimizer, y)
    assert projection.call_count == (7 if credit == 'exact' else 1)
    assert not torch.equal(weight, original)
    assert all(torch.equal(p, dict(base.named_parameters())[name])
               for name, p in model.model.named_parameters() if not p.requires_grad)
    torch.testing.assert_close(update['ffn_top2_load'], counts)
    assert int(update['admitted']) == n and not update['skip_gain']
    assert update['ffn_top2_switches'] == 0
    exposure = dict(inputs=x.numel(), answers=n, tails=0, tail_targets_present=x.numel() - n, tail_inputs=0)
    row = train.trace_row(2, 1, exposure, exposure, update, .1, .2)
    assert [row[f'ffn_top2_load_{i}'] for i in range(4)] == counts.tolist()
    assert sum(row[f'ffn_top2_load_{i}'] for i in range(4)) == 2 * n
    assert [row[f'top1_load_{i}'] for i in range(4)] == [n, 0, 0, 0]
    assert row['ffn_top2_switches'] == 0
    csv_path = tmp_path / 'trace.csv'
    train.nt.write_csv(csv_path, [row])
    assert train.nr.csv_rows(csv_path)[0].keys() == row.keys()

    model.eval()
    forward = lambda text: model.predict(*context_for(model, text))
    with patch.object(head, 'forward', wraps=head.forward) as projection:
        check, deployed = train.top1_check(model, context_for, words)
    assert projection.call_count == 2 and check['n'] == y.numel() and check['max_abs'] < 1e-5
    scored = train.evaluate(forward, words, len(words))
    np.testing.assert_allclose(scored['top1'], deployed.numpy(), atol=1e-5, rtol=0)
    assert scored['route_ce'].shape == (*x.shape, 1)
    for key in ('mix', 'public', 'oracle', 'uniform'):
        np.testing.assert_array_equal(scored[key], scored['top1'])

    path = tmp_path / 'mix.pt'
    torch.save(train.checkpoint_state(model, optimizer), path)
    restored, restored_opt = train.build_arm(base, cfg, {}, 7)
    saved = torch.load(path, weights_only=True)
    train.restore_checkpoint(restored, restored_opt, saved)
    train.group_clocks(restored_opt, {'gate': 1})
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), saved)
    torch.testing.assert_close(restored.top1(*context_for(restored, x)), model.top1(*context_for(model, x)),
                               atol=0, rtol=0)
    model.train()
    changed = torch.where(valid, y, (y + 1) % base.vocab)
    torch.testing.assert_close(advance(model, optimizer, y), advance(restored, restored_opt, changed), atol=0, rtol=0)
    train.assert_checkpoint_equal(train.checkpoint_state(model, optimizer), train.checkpoint_state(restored, restored_opt))
    train.group_clocks(restored_opt, {'gate': 2})


def test_switch_count_uses_unordered_pairs_and_valid_targets():
    base = backbone('gg')
    model, optimizer = train.build_arm(base, ffn_spec(), {}, 7)
    original = base.layers[-1].router.weight
    with torch.no_grad():
        model.model.layers[-1].router.weight.copy_(-original)
    x = tokens()[:, :8]
    valid = torch.arange(x.shape[1]).expand_as(x) % 2 == 0
    update = train.train_step(model, optimizer, model, x, x.roll(-1, 1), valid, .95,
                              frozen_router_weight=original)
    assert update['ffn_top2_switches'] == valid.sum()


@pytest.mark.parametrize('credit', CREDITS)
def test_ffn_budget_prices_extra_heads_only_in_exact_training(credit):
    base, length = backbone('gg'), 8
    reference, _ = train.build_arm(base, spec('shared'), {}, 7)
    model, _ = train.build_arm(base, ffn_spec(credit), {}, 7)
    baseline, actual = (train.budget(arm, length, None) for arm in (reference, model))
    assert actual.keys() == baseline.keys()
    assert actual['total'] == baseline['total'] and actual['trainable'] == base.experts * base.dim
    extra = 6 * base.dim * base.vocab if credit == 'exact' else 0
    for kind in ('full', 'causal'):
        for unit, scale in (('document', length), ('query', 1)):
            all_key = f'all_{kind}_mac_per_{unit}'
            top1_key = f'top1_{kind}_mac_per_{unit}'
            assert actual[all_key] == baseline[all_key] + extra * scale
            assert actual[top1_key] == baseline[top1_key]
