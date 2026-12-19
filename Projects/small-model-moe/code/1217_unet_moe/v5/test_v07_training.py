from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from per_layer import PerLayer
from test_nat_gain import backbone, tokens
from test_v06_train import spec, statistics
import v06
import v06_report as report
import v06_train as train
import v07


CPU = torch.device('cpu')


def extended(**options):
    return spec('learned', **(dict(site='input', credit='native', family='expected_gate') | options))


def test_config_accepts_mixed_arms_and_preserves_view():
    old = spec('prior')
    new = extended(view='prefix+match+sae', site='projected', credit='expected_post')
    cfg = dict(lm='toy', seed=7, draw=2, hook='G', batch=2, mix=1, review=1,
               train_start=160000, test_start=170000, test_rows=3, eval_steps=[0, 1, 2], arms=[old, new])
    train.validate_config(cfg)
    assert new['view'] == 'prefix+match+sae'
    missing_family = {key: value for key, value in new.items() if key != 'family'}
    for bad in (missing_family, dict(new, site='before'), dict(new, family='two words'),
                dict(new, credit='posterior'), dict(old, view='match'), dict(new, view='prefix+prefix'),
                dict(new, view='sae+random'), dict(new, view='prefix+unknown'), dict(new, view='none'),
                dict(old, site='input', credit='expected', family='invalid'),
                dict(spec('uniform'), site='projected', credit='native', family='uniform', view='prefix')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, arms=[bad]))


def test_legacy_and_v07_input_native_share_seeded_start_and_checkpoint_layout():
    base = backbone('fg', 'stack', 'g')
    stats = statistics()
    cfg = spec('learned', gate_std=.3)
    rng = torch.random.get_rng_state()
    old, old_opt = train.build_arm(base, cfg, stats, 8)
    current, current_opt = train.build_arm(base, extended(gate_std=.3), stats, 8)
    assert type(old) is v06.V06 and type(current) is v07.V07
    assert torch.equal(rng, torch.random.get_rng_state())
    torch.testing.assert_close(old.state_dict(), current.state_dict(), atol=0, rtol=0)
    state = train.checkpoint_state(old, old_opt)
    train.restore_checkpoint(current, current_opt, state)
    train.assert_checkpoint_equal(train.checkpoint_state(current, current_opt), state)
    with torch.no_grad():
        x = tokens()[:, :6]
        old_ctx = train.make_features(old, x, 'prefix', None, stats, {})
        new_ctx = train.make_features(current, x, 'prefix', None, stats, {})
        torch.testing.assert_close(old_ctx[1], new_ctx[1], atol=0, rtol=0)
        torch.testing.assert_close(old.predict(*old_ctx), current.predict(*new_ctx), atol=0, rtol=0)
        torch.testing.assert_close(old.top1(*old_ctx), current.top1(*new_ctx), atol=0, rtol=0)


@pytest.mark.parametrize('credit', ['expected', 'expected_post'])
def test_train_step_uses_v07_risk_and_credit_gradients(credit):
    base = backbone('gg')
    stats = statistics()
    arm, optimizer = train.build_arm(base, extended(credit=credit), stats, 4)
    reference, _ = train.build_arm(base, extended(credit=credit), stats, 4)
    x = tokens()[:, :6]
    y = x.roll(-1, dims=1)
    valid = x.remainder(3) != 0
    pred = train.predict(reference, x, 'prefix', None, stats, {})
    expected, expected_stats = reference.objective(pred, y, valid)
    marginal, _ = v06.objective(pred, y, valid, 'learned')
    assert expected > marginal
    expected.backward()
    torch.nn.utils.clip_grad_norm_(list(train.nt.trainables(reference).values()), 1., foreach=False)
    update = train.train_step(arm, optimizer, lambda words: train.predict(arm, words, 'prefix', None, stats, {}),
                              x, y, valid, .95)
    torch.testing.assert_close(update['loss'], expected.detach(), atol=0, rtol=0)
    assert update['admitted'] == expected_stats['admitted'] and not update['skip_gain']
    gradients = train.nt.trainables(arm)
    assert gradients['delta'].grad.abs().sum() > 0 and gradients['gate.weight'].grad.abs().sum() > 0
    for name, parameter in train.nt.trainables(reference).items():
        torch.testing.assert_close(gradients[name].grad, parameter.grad, atol=0, rtol=0)


def test_calibration_keeps_legacy_prefix_and_uses_one_rms_per_block(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        base = PerLayer(vocab=23, dim=8, heads=2, span=256, experts=4, hidden=12, depth=3,
                        balance='aux', topk=2, lexical=True, first_window=16, match='gg',
                        rotary=True, rotary_layers='rrr', last_phase='heads').eval()
    rows = np.random.default_rng(41).integers(23, size=(32, 256), dtype=np.uint16)
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    baseline, before = train.nt.calibrate_features(base, rows, 16, ['prefix'], {}, legacy, CPU)
    view = 'prefix+match'
    basis, stats = train.calibrate_features(base, rows, 16, ['prefix', 'match', view], {}, tmp_path, CPU, seed=3)
    torch.testing.assert_close(basis, baseline, atol=0, rtol=0)
    torch.testing.assert_close(stats['prefix'], before['prefix'], atol=0, rtol=0)
    mean, scale = stats[view]
    torch.testing.assert_close(mean, torch.cat([stats[name][0] for name in ('prefix', 'match')]))
    for part, name in zip(scale.split([6, 18]), ('prefix', 'match'), strict=True):
        assert stats[name][1].ndim == 0
        torch.testing.assert_close(part, stats[name][1].expand_as(part))
    with np.load(tmp_path / 'features.npz', allow_pickle=False) as archive, \
         np.load(legacy / 'features.npz', allow_pickle=False) as old:
        for key in old.files:
            np.testing.assert_array_equal(archive[key], old[key])
        np.testing.assert_array_equal(archive[f'{view}_scale'], scale.numpy())
        assert all(name.startswith('prefix/') for name in archive[f'{view}_names'][:6])
        assert all(name.startswith('match/') for name in archive[f'{view}_names'][6:])


def test_combined_public_features_keep_prefix_causal_and_sparse_selection():
    base = backbone('fg', 'stack', 'g')
    view = 'prefix+match+prediction'
    x = tokens()[:, :8]
    seed_arm = v07.V07(base, 'uniform')
    value, names = v07.features(seed_arm, seed_arm.encode(x), None, {}, view)
    stats = {view: train.view_normalization(value, names, view)}
    arm, _ = train.build_arm(base, extended(site='projected', view=view), stats, 11)
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % base.vocab
    with torch.no_grad():
        arm.gate.bias.copy_(torch.tensor([0., 1., 0., 0.]))
        context_for = lambda model, words: train.make_features(model, words, view, None, stats, {})
        first, other = [context_for(arm, words) for words in (x, changed)]
        mean, scale = stats[view]
        torch.testing.assert_close(first[1], (value - mean) / scale)
        torch.testing.assert_close(first[1][:, :5], other[1][:, :5])
        torch.testing.assert_close(arm.top1(*first)[:, :5], arm.top1(*other)[:, :5], atol=1e-6, rtol=1e-5)
        check, _ = train.top1_check(arm, context_for, F.pad(x, (0, 1)))
        assert check['n'] == x.numel() and check['max_abs'] < 1e-5


def test_extended_budget_charges_combined_features_and_shared_k():
    base = backbone('gg')
    length, width = 8, base.dim
    dictionary = SimpleNamespace(encoder=torch.zeros(20, width), b_dec=torch.zeros(width), b_enc=torch.zeros(20))
    view = 'prefix+match+prediction+sae'
    stats = statistics() | {view: (torch.zeros(53), torch.ones(53))}
    legacy, _ = train.build_arm(base, spec('learned'), stats, 4)
    arm, _ = train.build_arm(base, extended(view=view, site='projected'), stats, 4)
    old = train.budget(legacy, length, None)
    assert old == train.budget(legacy, length, None, view='prefix')
    same_width, _ = train.build_arm(base, extended(view=view), stats, 4)
    plain = train.budget(same_width, length, None)
    budget = train.budget(arm, length, dictionary, view=view)
    assert old.keys() == budget.keys()
    match_cost = 2 * length * width**2 + width * length**2
    prediction_cost = length * (4 * width**2 + 2 * base.experts * width * base.hidden
                                + base.experts * width + width * base.vocab) + 2 * width * length**2
    dictionary_cost = length * dictionary.encoder.numel()
    cost = match_cost + prediction_cost + dictionary_cost
    assert budget['dictionary_encoder'] == sum(t.numel() for t in vars(dictionary).values())
    assert budget['all_full_mac_per_document'] - plain['all_full_mac_per_document'] == cost
    assert budget['top1_full_mac_per_document'] - plain['top1_full_mac_per_document'] == cost - 3 * length * width**2
    assert budget['top1_k_cache_elements_per_document'] == old['top1_k_cache_elements_per_document']


def test_ranking_selects_families_independently_with_one_base_mode():
    arms = [spec('learned', label='old'), extended(label='risk_a'), extended(label='risk_b'),
            extended(label='post', family='post_gate', credit='expected_post')]
    scores = {'old': 4., 'risk_a': 2., 'risk_b': 3., 'post': 1.}
    rows = [dict(model='dev', arm=arm['label'], step=step, bucket=bucket,
                 top1_nll=scores[arm['label']], uniform_nll=5.)
            for arm in arms for step in report.SELECT_STEPS for bucket in ('all', 'tail')]
    ranked, selected = report.rank_variants(arms, rows)
    assert [(row['mode'], row['arm'], row['rank']) for row in ranked] == [
        ('expected_gate', 'risk_a', 1), ('expected_gate', 'risk_b', 2),
        ('learned', 'old', 1), ('post_gate', 'post', 1),
    ]
    assert selected == [arms[1], arms[0], arms[3]]
