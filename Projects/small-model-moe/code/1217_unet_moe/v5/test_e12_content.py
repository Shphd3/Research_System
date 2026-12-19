from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_model
import e1_report as report
import e1_train as train
from test_e4_path import X, one_thread
from test_e6_rank import recipe
from test_e11_pair import base_model


SIDES = ('source_content', 'read_content')


def config(mode, side):
    return dict(recipe(mode), residual_rank=4, gain_side=side)


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_content_shares_e8_initialization_and_budget(mode):
    base = base_model()
    reference = train.build_model(deepcopy(base), config(mode, 'query'))
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab')}
    budget = report.parameter_counts(arch, mode, residual_rank=4)
    assert train.parameter_budget(reference) == budget
    options = dict(path_grad='ste') if mode == 'split' else {}
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        native = base(X)
        for side in SIDES:
            cfg = config(mode, side)
            train.validate_config(cfg)
            model = train.build_model(deepcopy(base), cfg)
            train.verify_tree(model.state_dict(), reference.state_dict())
            assert train.parameter_budget(model) == budget
            actual = model(X, trace_choices=True, **options)
            for key in ('logits', 'aux', 'loads'):
                torch.testing.assert_close(actual[key], native[key], atol=0., rtol=0.)
            if mode == 'split':
                assert actual['route_choices'].eq(0).all()
                assert actual['route_probs'].eq(.25).all()


@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_content_sites_and_single_causal_attention(mode):
    base = base_model()
    # Fix only the final residual to separate its local effect from upstream changes.
    delta = torch.zeros(*X.shape, base.dim)
    delta[:, 1] = torch.linspace(-2., 2., base.dim)
    multiplier = (1. + delta.tanh()).reshape(*X.shape, base.heads, base.head_dim).transpose(1, 2)
    sdpa, finish = F.scaled_dot_product_attention, e1_model.finish

    def observe(model, perturb):
        reads, finishes = [], []
        original = model.adapters[-1].forward

        def set_residual(normalized, **kwargs):
            _, *routing = original(normalized, **kwargs)
            return delta, *routing

        def attend(q, k, v, **kwargs):
            assert kwargs['is_causal']
            read = sdpa(q, k, v, **kwargs)
            reads.append((q, k, v, read))
            return read

        def record_finish(layer, h, attention, **kwargs):
            finishes.append(attention)
            return finish(layer, h, attention, **kwargs)

        effect = set_residual if perturb else original
        with (patch.object(model.adapters[-1], 'forward', side_effect=effect),
              patch.object(F, 'scaled_dot_product_attention', side_effect=attend),
              patch.object(e1_model, 'finish', side_effect=record_finish)):
            logits = model(X)['logits']
        assert len(reads) == len(finishes) == base.depth
        return reads[-1], finishes[-1], logits

    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        source, read = (train.build_model(deepcopy(base), config(mode, side)).eval() for side in SIDES)
        (q, k, v, plain_read), plain_finish, _ = observe(source, False)
        (sq, sk, sv, source_read), source_finish, source_logits = observe(source, True)
        (rq, rk, rv, read_read), read_finish, read_logits = observe(read, True)
        for actual, expected in ((sq, q), (rq, q), (sk, k), (rk, k), (rv, v), (plain_finish, plain_read),
                                 (sv, v * multiplier.to(v.dtype)), (read_read, plain_read),
                                 (source_finish, source_read),
                                 (read_finish, plain_read * multiplier.to(plain_read.dtype))):
            torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
        assert source_finish.dtype == read_finish.dtype == plain_read.dtype
        torch.testing.assert_close(read_finish[..., 2:, :], plain_read[..., 2:, :], atol=0., rtol=0.)
        assert not torch.equal(source_finish[..., 2:, :], plain_read[..., 2:, :])
        assert not torch.equal(source_logits, read_logits)


@pytest.mark.parametrize('side', SIDES)
@pytest.mark.parametrize('mode', ('continuous', 'split'))
def test_content_training_and_prefix_causality(mode, side):
    cfg = config(mode, side)
    model = train.build_model(base_model(), cfg)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 2.
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 4) % model.base.vocab
        before = model(X)['logits']
        torch.testing.assert_close(model(changed)['logits'][:, :4], before[:, :4], atol=0., rtol=0.)
        assert not torch.equal(before, model.base(X)['logits'])

    optimizer = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'])
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    steps = [0] * model.base.depth
    banks = steps.copy() if mode == 'split' else None
    keep = torch.ones_like(X, dtype=torch.bool)
    with (patch.object(model, '_trials', side_effect=AssertionError('unexpected trials')),
          patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as attention):
        row = train.update(model, optimizer, adapters, X, X.roll(-1, 1), keep, 1, cfg, steps, banks)
    assert attention.call_count == model.base.depth
    assert all(call.kwargs['is_causal'] for call in attention.call_args_list)
    assert all(row[key] == 0 for key in train.PROBE_COUNTS)
    assert row['objective'] == pytest.approx(row['ce'] + train.BALANCE * row['aux'])
    assert steps == [1] * model.base.depth
    assert not torch.equal(model(X)['logits'], before)
    if mode == 'split':
        assert banks == steps
    for i, adapter in enumerate(model.adapters):
        assert adapter.gate.bias.grad.count_nonzero()
        assert adapter.gate.weight.grad.count_nonzero()
        assert adapter.private.grad[0].count_nonzero()
        assert not adapter.private.grad[1:].any()
        if mode == 'split':
            assert row[f'factual_l{i}_eligible_private'] == X.numel()
            assert row[f'k_l{i}_route1_top1'] == 1.
    train.clock(optimizer, model.base.parameters(), 1)


@pytest.mark.parametrize('side', SIDES)
def test_content_config_restrictions(side):
    cfg = config('split', side)
    assert side not in e1_model.GAIN_SIDES
    for remove in ('residual_rank', 'path_only', 'path_grad'):
        with pytest.raises(AssertionError):
            train.validate_config({key: value for key, value in cfg.items() if key != remove})
    for options in (dict(mode='standard'), dict(path_grad='selected'), dict(cut=.9), dict(public=.55),
                    dict(advantage_scale=1.), dict(mix_credit='raw_tail', mix_extra=.5),
                    dict(review_credit='within_common'), dict(transfer_method='last', transfer_coefficient=.4),
                    dict(task_method='aligned', task_coefficient=.4), dict(write_method='first'),
                    dict(ffn_context='pair')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
    model = train.build_model(base_model(), cfg)
    with pytest.raises(AssertionError, match='disable trials'):
        model(X, probe_layer=0, positions=torch.tensor([2]))
