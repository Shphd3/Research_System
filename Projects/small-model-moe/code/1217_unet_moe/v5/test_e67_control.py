from unittest.mock import patch

import numpy as np
import pytest
import torch

from e1_model import E1
import e67_control as control
from test_e1_model import X, base_model, one_thread


def test_scales_use_logit_sign_and_roll_only_documents():
    logit = torch.tensor([[-2., 1.], [0., -1.], [2., 3.]])
    p = logit.sigmoid()
    policies = {key: control.policy_scale(key, logit, p, None, 0)
                for key in ('p_replay', 'full', 'half', 'roll', 'sharp', 'flip')}
    assert policies['p_replay'] is p
    assert policies['full'].eq(1.).all() and policies['half'].eq(.5).all()
    assert torch.equal(policies['roll'], p[[2, 0, 1]])
    assert torch.equal(policies['sharp'], (4. * logit).sigmoid())
    assert torch.equal(policies['flip'], (-logit).sigmoid())
    assert torch.equal(policies['sharp'] > p, logit > 0)
    torch.testing.assert_close(policies['flip'] + p, torch.ones_like(p))


def test_fit_minimizes_squared_correction_error_and_keeps_zero_energy_in_mean():
    p = np.array([[.25, .75, .875], [.125, .5, .5]])
    energy = np.array([[1., 3., 0.], [0., 0., 0.]])
    constants = control.fit_constants([[np.stack((p[:1], energy[:1])), np.stack((p[1:], energy[1:]))]])
    assert constants['mean'] == [float(p.mean())]
    assert constants['fit'] == [.625] and constants['energy_sums'] == [4.]
    fit = constants['fit'][0]
    error = (energy * (p - fit) ** 2).sum()
    for neighbor in (fit - .1, fit + .1):
        assert error < (energy * (p - neighbor) ** 2).sum()
    with pytest.raises(AssertionError, match='zero correction energy'):
        control.fit_constants([[np.stack((p, energy * 0))]])


def test_calibration_uses_first_mix_inputs_in_order():
    span = control.trainer.data.SPAN
    words = np.broadcast_to(np.arange(1040)[:, None], (1040, span))
    cfg = dict(batch=16, mix=65)
    requested = []

    def updates(train, groups, config):
        for start in range(0, len(train), config['batch']):
            requested.append(start)
            yield start // 16 + 1, train[start:start + 16], None, None, None

    with patch.object(control.trainer.data, 'updates', updates):
        visible = control.calibration_inputs(words, None, cfg)
        np.testing.assert_array_equal(visible, words[:1024])
        assert requested == list(range(0, 1024, 16))
        with pytest.raises(AssertionError, match='1024 mix rows'):
            control.calibration_inputs(words, None, dict(cfg, mix=63))


@torch.no_grad()
def test_model_identity_half_reference_prefix_and_restore():
    reference = E1(base_model(), 'continuous', reuse_gate='soft_detach', ffn_execution='selected').eval()
    post = E1(base_model(), 'continuous', reuse_gate='need_post', ffn_execution='selected').eval()
    for i, gate in enumerate(reference.adapters):
        gate.weight.fill_(.025)
        gate.bias.fill_(.45 + .1 * i)
    missing, unexpected = post.load_state_dict(reference.state_dict(), strict=False)
    assert missing and all('.demand.' in key for key in missing) and not unexpected
    for gate in post.adapters:
        gate.demand.weight.fill_(.01)
        gate.demand.bias.fill_(.7)
    control.verify_shared_state(post, reference)
    tokens = X[:, :-1]
    original = control.sparse.demand_read
    factual = control.trainer.predict(post, tokens)
    half = control.trainer.predict(reference, tokens)
    assert not torch.equal(factual, half)
    with control.patch_read(post, 'half', None):
        assert torch.equal(control.trainer.predict(post, tokens), half)
    with pytest.raises(RuntimeError, match='restore'):
        with control.patch_read(post, 'p_replay', None):
            assert torch.equal(control.trainer.predict(post, tokens), factual)
            raise RuntimeError('restore')
    assert control.sparse.demand_read is original
    assert torch.equal(control.trainer.predict(post, tokens), factual)
    alternate = tokens.clone()
    alternate[:, 3:] = (alternate[:, 3:] + 1) % post.base.vocab
    for policy in ('p_replay', 'full', 'half', 'mean', 'fit', 'roll', 'sharp', 'flip'):
        constants = {'mean': [.6] * post.base.depth, 'fit': [.7] * post.base.depth}
        with control.patch_read(post, policy, constants):
            logits = control.trainer.predict(post, tokens)
            changed = control.trainer.predict(post, alternate)
        torch.testing.assert_close(logits[:, :3], changed[:, :3], rtol=2e-5, atol=2e-6)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        factual = control.trainer.predict(post, tokens)
        with control.patch_read(post, 'p_replay', None):
            assert torch.equal(control.trainer.predict(post, tokens), factual)
    post.base.tok_emb.weight[0, 0].add_(1.)
    with pytest.raises(AssertionError, match='tok_emb'):
        control.verify_shared_state(post, reference)


def test_bucket_denominators_and_paired_sign():
    p = np.array([[.25, .75], [.5, .875]])
    energy = np.array([[0., 3.], [1., 0.]])
    buckets = control.nr.BUCKETS
    masks = {key: np.ones((2, 2), dtype=bool) for key in buckets}
    masks['common'] = np.array([[True, False], [False, True]])
    masks['tail_first'][:] = False
    counts = np.stack([masks[key].sum(axis=1) for key in buckets], axis=1)
    rows = {row['bucket']: row for row in control.demand_rows([[np.stack((p, energy))]], masks, counts)}
    assert rows['all']['n'] == 4 and rows['all']['p_std'] == float(p.std())
    assert rows['all']['nonzero_energy_n'] == 2 and rows['all']['energy_weighted_p'] == .6875
    assert rows['common']['n'] == 2 and rows['common']['p_mean'] == .5625
    assert rows['common']['energy_weighted_p'] is None
    assert rows['tail_first']['p_mean'] is None
    measured = {policy: 2. * counts for policy in control.POLICIES}
    measured['p'] = 1.75 * counts
    pairs = {(row['reference'], row['bucket']): row for row in control.paired_rows(measured, counts)}
    assert pairs['half', 'all']['delta_nats'] == -.25
    assert pairs['half', 'all']['n'] == 4
    assert pairs['half', 'tail_first']['delta_nats'] is None
    assert pairs['half', 'tail_first']['valid_draws'] == 0
