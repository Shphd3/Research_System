from copy import deepcopy

import numpy as np
import pytest
import torch

import v15_protect as protect
from test_nat_gain import backbone


@pytest.mark.parametrize('policy', ['ordinary', *protect.INTERVENTIONS])
def test_first_step_projects_weights_and_preserves_adam_state(policy):
    base = backbone('gg')

    def build():
        arm = protect.exchange.V15(base, 6, compatibility='relative', query_power=2)
        groups = arm.optimizer_groups()
        for group in groups:
            group['lr'] = .02
        return arm, torch.optim.AdamW(groups, betas=(.9, .95), weight_decay=0., foreach=False)

    def advance(arm, optimizer, action, keys):
        tokens = torch.tensor([[2, 5, 6, 2, 4]])
        raw = torch.arange(30, dtype=torch.float32).reshape(1, 5, 6) / 30
        y = tokens.roll(-1, dims=-1)
        keep = torch.tensor([[True, False, True, True, False]])
        return protect.review_step(arm, optimizer, lambda x: arm(x, raw), tokens, y, keep, .95, action, keys)

    mix, initial = build()
    advance(mix, initial, None, ())
    saved = deepcopy(protect.trainer.checkpoint_state(mix, initial))
    saved['progress'] = {'group_steps': {'gain': 1, 'gate': 1}}
    ordinary, ordinary_opt = protect.fork(build, saved)
    branch, branch_opt = protect.fork(build, saved)
    protect.trainer.assert_checkpoint_equal(protect.trainer.checkpoint_state(branch, branch_opt), saved)
    action, keys = protect.INTERVENTIONS[policy] if policy != 'ordinary' else (None, ())
    expected = advance(ordinary, ordinary_opt, None, ())
    actual = advance(branch, branch_opt, action, keys)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for opt in (ordinary_opt, branch_opt):
        protect.trainer.group_clocks(opt, {'gain': 2, 'gate': 2})
    branch_state = branch_opt.state_dict()
    ordinary_state = ordinary_opt.state_dict()
    assert branch_state['param_groups'] == ordinary_state['param_groups']
    torch.testing.assert_close(branch_state['state'], ordinary_state['state'], atol=0, rtol=0)
    expected_weights = protect.nt.trainables(ordinary)
    for key, param in protect.nt.trainables(branch).items():
        original = saved['weights'][key]
        if key not in keys:
            torch.testing.assert_close(param, expected_weights[key], atol=0, rtol=0)
        elif action == 'hold':
            torch.testing.assert_close(param, original, atol=0, rtol=0)
        else:
            update = expected_weights[key].detach().double() - original.double()
            wanted = original.double() + update - update.mean(0)
            torch.testing.assert_close(param.double(), wanted, atol=2e-7, rtol=0)
    protect.trainer.assert_checkpoint_equal(protect.trainer.checkpoint_state(mix, initial), saved)


def test_rate_controls_and_matching_use_only_calibration_common_tokens():
    assert tuple(protect.RATE_POLICIES.values()) == (0., 1/32, 1/16, 1/8, 1/4, 1/2, 3/4, 1.)
    counts = np.tile(np.array([[1], [3], [2], [4]]), (1, len(protect.nr.BUCKETS)))
    base = (10. + np.arange(4)[:, None, None]) * counts
    policies = [base - rate * counts for rate in protect.RATE_POLICIES.values()]
    policies += [base - .375 * counts for _ in protect.INTERVENTIONS]
    panel = np.stack(policies, axis=1)
    hold = protect.POLICIES.index('hold_D')
    unmatched = protect.POLICIES.index('hold_B')
    panel[:, unmatched, :2] = base[:, :2] + counts[:2]
    matches = protect.fit_matches(panel[:, :, :2], counts[:2])
    found = matches['hold_D']
    assert (found['left_rate'], found['right_rate'], found['right_weight'], found['common_n']) == (.25, .5, .5, 4)
    assert not matches['hold_B']['matched'] and matches['hold_B']['right_weight'] is None
    panel[:, hold, 2:] -= .125 * counts[2:]
    assert protect.fit_matches(panel[:, :, :2], counts[:2]) == matches
    diffs = dict(protect.differences(panel[:, :, 2:], matches))
    np.testing.assert_array_equal(diffs['hold_D', 'interpolated_ordinary'],
                                  np.broadcast_to(-.125 * counts[2:], (4, *counts[2:].shape)))
    assert ('hold_B', 'interpolated_ordinary') not in diffs
    rows = {(r['policy'], r['reference'], r['bucket']): r for r in
            protect.paired_rows(panel[:, :, 2:], counts[2:], matches, draws=16)}
    for bucket in protect.nr.BUCKETS:
        row = rows['hold_D', 'interpolated_ordinary', bucket]
        assert (row['point'], row['lower'], row['upper'], row['n_models_negative'], row['n']) == (-.125, -.125, -.125, 4, 6)
        assert rows['hold_D', 'frozen', bucket]['point'] == -.5
        assert rows['hold_D', 'ordinary', bucket]['point'] == .5
