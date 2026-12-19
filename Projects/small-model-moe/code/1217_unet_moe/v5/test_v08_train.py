import pytest
import torch

from test_nat_gain import backbone, tokens
from test_v06_train import spec, statistics
import v06_train as train
from v08 import V08


def extended(mode='learned', **options):
    return spec(mode, **(dict(site='projected', credit='native', family='sided') | options))


def sided(mode='learned', **options):
    return extended(mode, **(dict(side='q', aggregation='native') | options))


def config(arms):
    return dict(lm='toy', seed=7, draw=2, hook='G', batch=2, mix=1, review=1,
                train_start=160000, test_start=170000, test_rows=3, eval_steps=[0, 1, 2], arms=arms)


def test_config_accepts_all_generations_and_checks_v08_combinations():
    train.validate_config(config([spec('shared'), extended('linear'), sided(),
                                  sided('fused', side='both', aggregation='content_read')]))
    arm = sided()
    missing_side = {key: value for key, value in arm.items() if key != 'side'}
    for invalid in (missing_side, dict(arm, side='none'), dict(arm, aggregation='unknown'),
                    dict(arm, aggregation='score_read'), sided('shared'),
                    sided('fused', site='input', aggregation='content_read')):
        with pytest.raises(AssertionError):
            train.validate_config(config([invalid]))


def test_both_native_matches_v07_constructor_and_budget_exactly():
    base, stats = backbone('gg'), statistics()
    before = torch.random.get_rng_state()
    current, optimizer = train.build_arm(base, sided(side='both', gate_std=.3), stats, 7)
    reference, old_opt = train.build_arm(base, extended(gate_std=.3), stats, 7)
    assert type(current) is V08
    assert torch.equal(before, torch.random.get_rng_state())
    torch.testing.assert_close(current.state_dict(), reference.state_dict(), atol=0, rtol=0)
    train.assert_checkpoint_equal(train.checkpoint_state(current, optimizer), train.checkpoint_state(reference, old_opt))
    assert train.budget(current, 8, None, view='prefix') == train.budget(reference, 8, None, view='prefix')


@pytest.mark.parametrize('arm_cfg', [sided(credit='expected_post'), sided(side='k'),
                                     sided('fused', side='k', aggregation='score_read'),
                                     sided('fused', aggregation='content_read')])
def test_initial_public_output_training_and_checkpoint_resume(tmp_path, arm_cfg):
    base, stats = backbone('fg', 'stack', 'g'), statistics()
    arm, optimizer = train.build_arm(base, arm_cfg, stats, 7)
    assert type(arm) is V08 and (arm.side, arm.aggregation) == (arm_cfg['side'], arm_cfg['aggregation'])
    assert arm.delta.shape == (3, base.dim)
    words = tokens()[:, :9]
    x, y = words[:, :-1], words[:, 1:]
    valid = torch.arange(x.shape[1]).expand_as(x) % 3 != 0
    view = arm_cfg['view']

    def context_for(model, text):
        return train.make_features(model, text, view, None, stats, {})

    def advance(model, opt):
        return train.train_step(model, opt, lambda text: model.predict(*context_for(model, text)), x, y, valid, .95)

    with torch.no_grad():
        native = base(x)['logits']
        if arm.mode == 'learned':
            torch.testing.assert_close(arm.predict(*context_for(arm, x))['logits'][..., 0, :], native, atol=0, rtol=0)
            torch.testing.assert_close(arm.top1(*context_for(arm, x)), native, atol=0, rtol=0)
        else:
            initial = arm.delta.clone()
            arm.delta.fill_(1.)
            torch.testing.assert_close(arm.top1(*context_for(arm, x)), native, atol=2e-6, rtol=1e-5)
            arm.delta.copy_(initial)
    before = arm.delta.detach().clone()
    update = advance(arm, optimizer)
    assert update['admitted'] == valid.sum() and not update['skip_gain']
    assert int(update['loads'].sum()) == int(valid.sum()) and not torch.equal(arm.delta, before)
    train.group_clocks(optimizer, dict(gain=1, gate=1))
    check, _ = train.top1_check(arm, context_for, words)
    assert check['n'] == y.numel() and check['max_abs'] < 1e-5
    path = tmp_path / 'mix.pt'
    torch.save(train.checkpoint_state(arm, optimizer), path)
    restored, restored_opt = train.build_arm(base, arm_cfg, stats, 7)
    train.restore_checkpoint(restored, restored_opt, torch.load(path, weights_only=True))
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), train.checkpoint_state(arm, optimizer))
    torch.testing.assert_close(advance(restored, restored_opt), advance(arm, optimizer), atol=0, rtol=0)
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), train.checkpoint_state(arm, optimizer))
    train.group_clocks(restored_opt, dict(gain=2, gate=2))


@pytest.mark.parametrize('site', ('input', 'projected'))
@pytest.mark.parametrize('side', ('q', 'k'))
def test_independent_budget_counts_projections_and_active_gains(site, side):
    base, stats, length = backbone('gg'), statistics(), 19
    d = base.dim
    legacy, _ = train.build_arm(base, extended(site=site), stats, 7)
    model, _ = train.build_arm(base, sided(site=site, side=side), stats, 7)
    old, new = (train.budget(arm, length, None, view='prefix+match+prediction') for arm in (legacy, model))
    assert new.keys() == old.keys()
    assert old['total'] - new['total'] == old['trainable'] - new['trainable'] == 3 * d
    assert new['nominal_active_all'] - new['nominal_active_top1_private'] == 2 * d
    assert new['nominal_active_all'] - new['nominal_active_top1_public'] == 3 * d
    assert new['private_gain_q_parameters_per_route'] == (d if side == 'q' else 0)
    assert new['private_gain_k_parameters_per_route'] == (d if side == 'k' else 0)
    assert new['top1_k_cache_elements_per_document'] == (1 if side == 'q' else 4) * length * d
    for kind in ('full', 'causal'):
        all_key, selected_key = f'all_{kind}_mac_per_document', f'top1_{kind}_mac_per_document'
        assert old[all_key] - new[all_key] == (6 if site == 'projected' else 3) * length * d**2
        assert old[selected_key] - new[selected_key] == (3 * length * d**2 if side == 'q' and site == 'input' else 0)


@pytest.mark.parametrize('side', ('q', 'k', 'both'))
@pytest.mark.parametrize('aggregation', ('score_read', 'content_read'))
def test_fused_budget_counts_one_output_and_explicit_attention_products(side, aggregation):
    base, stats, length = backbone('gg'), statistics(), 19
    d, square, triangle = base.dim, length**2, length * (length + 1) // 2
    legacy, _ = train.build_arm(base, extended('fused'), stats, 7)
    native, _ = train.build_arm(base, sided('fused', side=side), stats, 7)
    model, _ = train.build_arm(base, sided('fused', side=side, aggregation=aggregation), stats, 7)
    old, channel, new = (train.budget(arm, length, None) for arm in (legacy, native, model))
    assert new.keys() == old.keys()
    assert new['trainable'] == channel['trainable'] == old['trainable'] - (3 * d if side != 'both' else 0)
    assert new['top1_k_cache_elements_per_document'] == (1 if side == 'q' else 4) * length * d
    if side != 'both':
        assert old['all_full_mac_per_document'] - channel['all_full_mac_per_document'] == 5 * d * length
    if side == 'q' and aggregation == 'score_read':
        assert new == channel
        return
    if aggregation == 'score_read':
        full_delta, causal_delta = 3 * d * square, 5 * d * square - 2 * d * triangle
        multiplications = 3 * base.heads * square
    else:
        full_delta, causal_delta = 6 * d * square, 6 * d * triangle
        multiplications = 3 * length * d
    assert f'Excluded gate-mix multiplications per document: {multiplications}.' in new['scope']
    for kind, extra in (('full', full_delta), ('causal', causal_delta)):
        for path in ('all', 'top1'):
            key = f'{path}_{kind}_mac_per_document'
            assert new[key] - old[key] == extra - 8 * d * length
            assert new[f'{path}_{kind}_mac_per_query'] == new[key] / length
