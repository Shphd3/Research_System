from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import e62_recurrence as recurrence
import e62_run as runner
import e62_strength as strength


def test_read_scope_changes_only_mix_and_restores_on_error():
    model = torch.nn.Linear(1, 1).eval()
    attention = torch.tensor([4.])
    calls = []

    def mix(read, correction, *, training):
        calls.append(training)
        return read + (.5 if training else .25) * correction

    api = SimpleNamespace(mix_soft_read=mix)

    def read():
        assert not model.training
        return api.mix_soft_read(attention, 4., training=model.training)

    with strength.read_scope(api, 'deploy'):
        assert api.mix_soft_read is mix and read().item() == 5.
    with strength.read_scope(api, 'full'):
        assert read().item() == 6.
    assert api.mix_soft_read is mix
    with pytest.raises(RuntimeError, match='scope exit'):
        with strength.read_scope(api, 'off'):
            assert read() is attention
            raise RuntimeError('scope exit')
    assert api.mix_soft_read is mix and read().item() == 5.
    assert calls == [False, True, False]


def test_checkpoint_rejects_wrong_digest_contract_rule_and_coordinates(tmp_path):
    def sha(path):
        return sha256(path.read_bytes()).hexdigest()

    path = tmp_path / 'rolling.pt'
    state = dict(binding=dict(branch_contract_sha256='contract'), rule=strength.RULE,
                 optimizer_step=strength.STEP, tokens_seen=strength.TOKENS, model={'weight': torch.ones(1)})
    digest = runner.publish_state(path, state, sha)
    model, actual = strength.load_checkpoint(path, runner, sha, digest, 'contract')
    assert actual == digest and torch.equal(model['weight'], state['model']['weight'])
    with pytest.raises(AssertionError, match='sealed E62d'):
        strength.load_checkpoint(path, runner, sha, 'wrong digest', 'contract')
    with pytest.raises(AssertionError):
        strength.load_checkpoint(path, runner, sha, digest, 'wrong contract')
    for change in (dict(rule='standard'), dict(optimizer_step=strength.STEP - 1),
                   dict(tokens_seen=strength.TOKENS - 1)):
        digest = runner.publish_state(path, dict(state, **change), sha)
        with pytest.raises(AssertionError):
            strength.load_checkpoint(path, runner, sha, digest, 'contract')


def test_paired_direction_group_and_bucket_denominators():
    x = np.array([[1, 1, 1], [3, 4, 3]])
    y = np.array([[1, 1, 8], [4, 3, 8]])
    whole = np.ones(x.shape, dtype=bool)
    empty = ~whole
    masks = dict(all=whole, common=whole, middle=empty, tail_first=empty, tail_seen=empty)
    groups = recurrence.group_masks(masks, *recurrence.classify(x, y))
    counts = np.stack([mask.sum(1) for mask in groups.values()], axis=1)
    base = np.full(x.shape, 3.)
    effect = 2. * groups['all', 'suggestion', 'hit']
    losses = dict(deploy=base, full=base + effect, off=base - effect, e62f=base, e62h=base)
    sums = {run: recurrence.sequence_sums(loss, groups) for run, loss in losses.items()}
    draws = np.array([[2., 0.], [1., 1.], [0., 2.]])
    rows = list(strength.summary_rows(sums, counts, tuple(groups), draws, recurrence))
    assert tuple(dict.fromkeys((r['run'], r['reference']) for r in rows)) == strength.PAIRS
    assert {r['step'] for r in rows} == {1932}
    by_group = {(r['run'], r['reference'], r['bucket'], r['layer'], r['group']): r for r in rows}
    hit = by_group['full', 'deploy', 'all', 'suggestion', 'hit']
    assert (hit['n'], hit['bucket_n']) == (1, 6)
    assert hit['delta_nats'] == 2. and hit['contribution_nats'] == pytest.approx(1 / 3)
    assert (hit['mean_lower_95'], hit['mean_upper_95']) == (2., 2.)
    assert (hit['mean_zero_denominator_draws'], hit['contribution_zero_denominator_draws']) == (1, 0)
    assert hit['contribution_lower_95'] == pytest.approx(1 / 60)
    assert hit['contribution_upper_95'] == pytest.approx(13 / 20)
    opposite = by_group['off', 'deploy', 'all', 'suggestion', 'hit']
    assert opposite['delta_nats'] == -2.
    assert opposite['contribution_upper_95'] == pytest.approx(-hit['contribution_lower_95'])
    total = by_group['full', 'deploy', 'all', 'total', 'all']
    assert total['delta_nats'] == hit['contribution_nats']
    blank = by_group['full', 'deploy', 'tail_first', 'suggestion', 'hit']
    assert blank['n'] == 0 and blank['delta_nats'] is blank['contribution_nats'] is None
