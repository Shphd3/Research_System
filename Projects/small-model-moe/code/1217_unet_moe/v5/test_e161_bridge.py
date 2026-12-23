from pathlib import Path

import numpy as np
import pytest
import torch

import e161_bridge as exp


def fixture(rotation):
    trials = exp.prior.relations.build(14702, rotation)
    words = ['At', 'Ġthe', 'Ġin', ',', 'Ġwill', 'Ġcan', 'Ġwear', 'Ġget', 'Ġbuy']
    words.extend((*exp.prior.COLOR_PIECES, *exp.prior.MARKER_ANSWERS))
    words.extend('Ġ' + s for row in exp.prior.ROLE_WORDS for s in row.split())
    pairs, lex = exp.prior.encode(trials, {t:i for i, t in enumerate(words)}, 14702)
    k = {name+'_'+axis:v for name, pair in pairs.items() for axis, v in zip('xy', pair)}
    return trials, k, lex, np.arange(12) + 200


@pytest.mark.parametrize('unit', range(6))
def test_counterbalance(unit):
    inputs = [fixture(r) for r in range(3)]
    known = [exp.known_sites(data[0], r)[unit] for r, data in enumerate(inputs)]
    assert sum(known) == 2
    for kind, pol in exp.ARMS:
        a, *others = [exp.lesson(*data, unit, kind, pol) for data in inputs]
        for b in others:
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        assert a['change'].sum() == 4
        assert len(np.unique(a['probe_x'][:8], axis=0)) == 8
        assert np.unique(a['train_y'], return_counts=True)[1].tolist() == [16, 16]
        assert (a['train_y'][:, 0] != a['train_y'][:, 1]).all()
        assert set(a['train_x'][..., 6].ravel()) == set(a['probe_x'][:8, 6])
        assert set(a['train_x'][..., 6].ravel()).isdisjoint(a['probe_x'][8:, 6])
        assert np.unique(a['train_x'][..., 8]).item() != np.unique(a['probe_x'][:8, 8]).item()
    for data in inputs:
        a, b, c, d = [exp.lesson(*data, unit, k, p) for k, p in exp.ARMS]
        for l, r in [(a, c), (b, d)]:
            diff = l['train_x'] != r['train_x']
            want = np.zeros_like(diff)
            want[1::2, :, 4] = True
            np.testing.assert_array_equal(diff, want)
            for key in ('probe_x', 'probe_y', 'change', 'train_y'):
                np.testing.assert_array_equal(l[key], r[key])
        for l, r in [(a, b), (c, d)]:
            for key in ('probe_x', 'train_x', 'change'):
                np.testing.assert_array_equal(l[key], r[key])
            np.testing.assert_array_equal(l['train_y'], r['train_y'][:, ::-1])
            assert (l['probe_y'][:8] != r['probe_y'][:8]).all()
            np.testing.assert_array_equal(l['probe_y'][8:], r['probe_y'][8:])


def test_bad_history():
    t, *_ = fixture(1)
    with pytest.raises(AssertionError):
        exp.known_sites(t, 2)


def test_bad_digest(tmp_path):
    path = tmp_path / 'dose16.pt'
    path.write_bytes(b'bad')
    with pytest.raises(AssertionError):
        exp.restore_branch(path, '0' * 64, Path('unreached'))


def test_full_reset_and_step():
    torch.manual_seed(955)
    model = torch.nn.Linear(2, 3)
    model.forward = lambda x, last: dict(logits=torch.nn.functional.linear(x, model.weight, model.bias))
    old = {k:v.clone() for k, v in model.state_dict().items()}
    arm = exp.forks.DonorUpdate(model,'full','all',.0001,{})
    x, y = torch.eye(2), torch.tensor([1, 0])
    for _ in range(16):
        arm.step(x, y, False)
    assert arm.delta_l2() > 0
    assert all(arm.opt.state[t]['step'].item() == 16 for t in arm.trainable)
    model.load_state_dict(old)
    assert arm.delta_l2() == 0
