from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

import nat_review as review


def fixture(groups=('gain', 'gate')):
    model = nn.ParameterDict({name: nn.Parameter(torch.tensor([2., -.5])) for name in groups})
    opt = torch.optim.AdamW([dict(name=name, params=[model[name]]) for name in groups],
                            lr=.1, betas=(.9, .95), weight_decay=0., foreach=False)
    return model, opt


def checkpoint(groups=('gain', 'gate')):
    model, opt = fixture(groups)
    for p in model.values():
        p.grad = torch.tensor([1., -2.])
    opt.step()
    return deepcopy(dict(weights=dict(model), optimizer=opt.state_dict()))


@pytest.mark.parametrize(('policy', 'blocks'), [('reset', ('gain',)), ('reset_all', ('gain', 'gate')),
                                                ('original', ()), ('fixed', ('gain',)),
                                                ('fixed_all', ('gain', 'gate')),
                                                ('momentum_only', ('gain',)), ('momentum_all', ('gain', 'gate'))])
def test_policy_moments_clocks_and_branch_isolation(policy, blocks):
    saved = checkpoint()
    intact = deepcopy(saved)
    model, opt = fixture()
    review.restore(model, opt, dict(model), saved)
    baseline = {p: p.detach().clone() for p in model.values()}
    state = {p: deepcopy(opt.state[p]) for p in model.values()}
    operation, selected = review.intervention(opt, policy)
    assert {id(p) for p in selected} == {id(model[name]) for name in blocks}
    for name, p in model.items():
        before = state[p]
        review.exact(opt.state[p]['step'], before['step'])
        review.exact(opt.state[p]['exp_avg_sq'], before['exp_avg_sq'])
        expected = torch.zeros_like(before['exp_avg']) if operation == 'reset' and name in blocks else before['exp_avg']
        review.exact(opt.state[p]['exp_avg'], expected)
        p.grad = torch.tensor([.1, .2])
    review.apply_after_clip(operation, selected)
    opt.step()
    for name, p in model.items():
        changed = name in blocks
        if operation == 'fixed' and changed:
            review.check_fixed(opt, [p], baseline, state)
            assert p.grad is None
        else:
            assert int(opt.state[p]['step']) == 2
            assert not torch.equal(p, baseline[p])
        if operation == 'momentum' and changed:
            torch.testing.assert_close(opt.state[p]['exp_avg'], .9 * state[p]['exp_avg'])
            torch.testing.assert_close(opt.state[p]['exp_avg_sq'], .95 * state[p]['exp_avg_sq'])
    review.exact(saved, intact)
    reopened, opt2 = fixture()
    review.restore(reopened, opt2, dict(reopened), saved)
    review.exact(opt2.state_dict(), intact['optimizer'])
    for name in model:
        review.exact(reopened[name], intact['weights'][name])


def test_shared_and_linear_target_entire_group():
    for group in ('shared', 'gain'):
        model, opt = fixture((group,))
        review.restore(model, opt, dict(model), checkpoint((group,)))
        operation, selected = review.intervention(opt, 'reset')
        assert operation == 'reset' and len(selected) == 1 and selected[0] is model[group]
        assert not opt.state[model[group]]['exp_avg'].count_nonzero()


def test_loss_mask_does_not_change_visible_input_and_intervention_follows_clipping():
    model, opt = fixture()
    review.restore(model, opt, dict(model), checkpoint())
    x = torch.tensor([[2., 100.]])
    y = torch.tensor([[0, 1]])
    keep = torch.tensor([[True, False]])
    seen = []

    def forward(tokens):
        seen.append(tokens.clone())
        return tokens[..., None] * (model['gain'] + model['gate'])

    base = deepcopy(opt.state[model['gain']])
    torch.testing.assert_close(review.supervised_labels(y, keep), torch.tensor([[0, -100]]))
    loss, norm = review.update(opt, dict(model), forward, x, y, keep, 'momentum', (model['gain'],))
    review.exact(seen[0], x)
    assert loss.isfinite() and norm > 0
    torch.testing.assert_close(opt.state[model['gain']]['exp_avg'], .9 * base['exp_avg'])
    assert int(opt.state[model['gate']]['step']) == 2
    assert model['gate'].grad.count_nonzero()


def test_checkpoint_coordinates_and_exposure_integrity():
    saved = checkpoint()
    cfg, arm, refs = dict(lm='a'), dict(label='r2'), dict(model='a')
    totals = np.arange(len(review.nr.EXPOSURES))
    saved.update(config=cfg, arm=arm, references=refs,
                 progress=dict(step=1, **dict(zip(review.nr.EXPOSURES, totals.tolist(), strict=True))))
    review.check_checkpoint(saved, cfg, arm, refs, 1, totals)
    with pytest.raises(AssertionError):
        review.check_checkpoint(saved, cfg, arm, refs, 1, totals + 1)
    with pytest.raises(AssertionError):
        review.check_checkpoint(saved, cfg, arm, dict(model='b'), 1, totals)


def test_paired_contrast_uses_frozen_models_and_shared_document_counts():
    n_buckets = len(review.nr.BUCKETS)
    counts = np.tile(np.array([[1], [3]]), (1, n_buckets))
    start = np.broadcast_to(counts * 10., (4, 2, n_buckets))
    all_sums = {}
    for arm in review.ARMS:
        for policy in review.policies(arm):
            drift = np.broadcast_to(counts * 2., start.shape)
            if policy != 'original':
                drift = drift + np.arange(4.)[:, None, None] * counts
            all_sums[arm, policy] = np.stack((start, start, start + drift), axis=1)
    rows = review.paired_rows(all_sums, counts, seed=7, draws=64, batch=8)
    key = {(r['arm'], r['policy'], r['contrast'], r['bucket']): r for r in rows}
    original = key['es3', 'original', 'final_minus_mix', 'all']
    assert (original['point'], original['lower'], original['upper']) == (2., 2., 2.)
    delta = key['r2', 'fixed_all', 'drift_minus_original', 'tail']
    assert (delta['point'], delta['lower'], delta['upper']) == (1.5, 1.5, 1.5)
    assert (delta['n_models'], delta['n'], delta['valid_draws']) == (4, 4, 64)
    trajectory = list(review.document_rows({}, all_sums['r2', 'fixed_all'][0], counts))
    assert trajectory[-1]['review_step'] == 64 and trajectory[-1]['drift'] == 2.
