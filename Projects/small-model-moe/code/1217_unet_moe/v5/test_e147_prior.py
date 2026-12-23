import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e147_prior as prior
import e147_relations as relations


SEED = 14701


def vocabulary():
    pieces = ['At', 'Ġthe', 'Ġin', ',', 'Ġwill', 'Ġwear', 'Ġget', 'Ġcan', 'Ġbuy',
              'Ġcoffee', 'Ġwater', 'Ġred', 'Ġblue']
    pieces.extend('Ġ' + name for bank in prior.ROLE_WORDS for name in bank.split())
    return {piece: i for i, piece in enumerate(pieces)}


@pytest.mark.parametrize('order', prior.ORDERS)
@pytest.mark.parametrize('neutral', prior.NEUTRALS)
def test_all_vocab_rows_and_templates(order, neutral):
    data = relations.build(SEED, 0)
    before = {key: value.copy() for key, value in data.items()}
    vocab = vocabulary()
    pack, lexicon = prior.encode(data, vocab, SEED, order=order, neutral=neutral)
    assert json.loads(json.dumps(lexicon)) == lexicon
    assert set(pack) == data.keys() - {'truth'}
    rng = np.random.default_rng(SEED + 8354)
    for role, bank in zip('abc', prior.ROLE_WORDS, strict=True):
        words = bank.split()
        pieces = ['Ġ' + words[i] for i in rng.permutation(20)]
        assert lexicon['roles'][role] == dict(pieces=pieces, ids=[vocab[piece] for piece in pieces])
    for key, (x, y) in pack.items():
        rows = data[key]
        assert x.shape == (len(rows), 9) and y.shape == (len(rows),)
        assert x.dtype == y.dtype == np.int64
        for col, role in zip((2, 4, 6), order, strict=True):
            expected = np.asarray(lexicon['roles'][role]['ids'])[rows[:, 'abc'.index(role)]]
            np.testing.assert_array_equal(x[:, col], expected)
        fixed = [vocab[k] for k in ('At', 'Ġthe', 'Ġin', ',')]
        np.testing.assert_array_equal(x[:, [0, 1, 3, 5]], np.broadcast_to(fixed, (len(rows), 4)))
        t = rows[:, 4]
        if key == 'neutral' and neutral == 'marker':
            np.testing.assert_array_equal(x[:, 7], np.array([vocab['Ġwill'], vocab['Ġcan']])[t])
            assert (x[:, 8] == vocab['Ġbuy']).all()
            np.testing.assert_array_equal(y, np.array([vocab['Ġcoffee'], vocab['Ġwater']])[t])
        else:
            assert (x[:, 7] == vocab['Ġwill']).all()
            np.testing.assert_array_equal(x[:, 8], np.array([vocab['Ġwear'], vocab['Ġget']])[t])
            colors = np.array([vocab['Ġred'], vocab['Ġblue']])
            if key == 'neutral':
                assert set(y) == set(colors)
            else:
                np.testing.assert_array_equal(y, colors[rows[:, 3]])
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)


def test_exact_lookup_and_smaller_population():
    data = relations.build(SEED, 0, pairs=3, support=4)
    vocab = vocabulary()
    _, lexicon = prior.encode(data, vocab, SEED)
    assert len(lexicon['roles']['a']['ids']) == 10
    del vocab['Ġwear']
    with pytest.raises(KeyError, match='Ġwear'):
        prior.encode(data, vocab, SEED)
    with pytest.raises(ValueError, match='population'):
        prior.encode(relations.build(SEED, 0, pairs=9), vocabulary(), SEED)


@pytest.mark.parametrize('neutral', prior.NEUTRALS)
def test_history_order_and_no_future_or_hidden_label_dependency(neutral):
    histories = []
    vocab = vocabulary()
    for rotation in range(3):
        data = relations.build(SEED, rotation)
        pack, _ = prior.encode(data, vocab, SEED, neutral=neutral)
        x, y = prior.history(data, pack)
        assert x.shape == (5632, 9) and y.shape == (5632,)
        np.testing.assert_array_equal(x[:1024], pack['base'][0])
        np.testing.assert_array_equal(y[:1024], pack['base'][1])
        hidden = data['audit'][:, 6] == data['audit'][:, 7]
        assert hidden.sum() == 1536
        for name, selected in (('singles', ~hidden), ('neutral', hidden)):
            np.testing.assert_array_equal(x[1024:][selected], pack[name][0])
            np.testing.assert_array_equal(y[1024:][selected], pack[name][1])
        histories.append(x)
        data['truth'][:] = -999
        for name in set(data) - {'truth', 'base', 'singles', 'neutral', 'audit'}:
            data[name][:, :3] = 0
            data[name][:, 3] ^= 1
        data['audit'][:, 3] ^= 1
        data['neutral'][:, 3] = 99
        changed, _ = prior.encode(data, vocab, SEED, neutral=neutral)
        # The packed audit data is also unavailable to history construction.
        del changed['audit']
        other_x, other_y = prior.history(data, changed)
        np.testing.assert_array_equal(other_x, x)
        np.testing.assert_array_equal(other_y, y)
    for x in histories[1:]:
        np.testing.assert_array_equal(x[:, :7], histories[0][:, :7])
        if neutral == 'coin':
            np.testing.assert_array_equal(x, histories[0])


def test_schedule_permutation_and_pilot_prefix():
    seed = SEED + 147000
    expected = np.random.default_rng(seed)
    batches = prior.batch_order(seed, 2, False)
    assert batches.shape == (88, 128)
    for epoch in batches.reshape(2, -1):
        np.testing.assert_array_equal(epoch, expected.permutation(5632))
        np.testing.assert_array_equal(np.sort(epoch), np.arange(5632))
    np.testing.assert_array_equal(prior.batch_order(seed, 16, True), batches[:8])
    assert prior.schedule(16, False) == tuple(range(0, 705, 44))
    assert prior.schedule(16, True) == (0, 8)


def small_arch(vocab):
    return dict(engine='per_layer', vocab=len(vocab), dim=8, hidden=12, heads=2, span=9,
                experts=4, depth=2, balance='aux', rotary=True)


def test_measure_keeps_full_vocabulary_and_exact_probe_denominators():
    vocab = vocabulary()
    data = relations.build(SEED, 0, pairs=3, support=4)
    pack, lexicon = prior.encode(data, vocab, SEED)
    model = prior.engine.build(small_arch(vocab)).train()
    arrays, scores = prior.measure(model, data, pack, lexicon['colors'], bf16=False)
    assert model.training
    assert not any('mismatch' in key for key in arrays)
    for name in prior.PROBES:
        x, y = pack[name]
        assert scores[name]['n'] == len(y)
        assert arrays[f'{name}_nll'].dtype == np.float32
        assert len(arrays[f'{name}_argmax']) == len(y)
        assert scores[name]['top1'] == (arrays[f'{name}_argmax'] == y).mean()
        if name in ('bridge', 'atomic'):
            unknown = data[name][:, 6] == data[name][:, 7]
            np.testing.assert_array_equal(arrays[f'{name}_unknown'], unknown)
            assert scores[f'{name}_unknown']['n'] == unknown.sum()
            assert scores[f'{name}_known']['n'] == (~unknown).sum()
    x, y = pack['atomic']
    with torch.no_grad():
        logits = model(torch.from_numpy(x), last=True)['logits'].float()
    np.testing.assert_array_equal(arrays['atomic_nll'], F.cross_entropy(logits, torch.from_numpy(y), reduction='none'))
    np.testing.assert_array_equal(arrays['atomic_argmax'], logits.argmax(-1))
    np.testing.assert_array_equal(arrays['atomic_red_minus_blue'], logits[:, vocab['Ġred']] - logits[:, vocab['Ġblue']])


def test_cpu_checkpoint_fresh_adamw_clocks_and_exact_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(prior, '_build', prior.engine.build)
    vocab = vocabulary()
    data = relations.build(SEED, 1, pairs=3, support=4)
    pack, _ = prior.encode(data, vocab, SEED)
    cfg = dict(arch=small_arch(vocab), seed=SEED, order_seed=SEED + 147000, batch=prior.BATCH,
               lr=.0004, epochs=16, pilot=True, bf16=False, lb=.01)
    model = prior.engine.build(cfg['arch'])
    opt = prior.make_optimizer(model, cfg['lr'])
    assert not opt.state
    assert [group['betas'] for group in opt.param_groups] == [(.9, .95), (.9, .95), (.9, .999)]
    assert [group['weight_decay'] for group in opt.param_groups] == [0., .1, .1]
    assert opt.param_groups[-1]['params'][0] is model.lm_head.weight
    x, y = (torch.from_numpy(array[:4]) for array in pack['base'])
    for _ in range(prior.PILOT_STEPS):
        row = prior.update(cfg, model, opt, x, y)
        prior.engine.check_steps(cfg, row.cpu().numpy()[None, :])
    path = tmp_path / 'final.pt'
    prior.save_prior(path, model, opt, cfg, prior.PILOT_STEPS)
    digest = prior.u.sha(path)
    before = torch.get_rng_state()
    assert prior.audit_reload(path, digest, model, opt, x)['exact']
    torch.rand(5)
    restored, restored_opt, saved = prior.load_prior(path, sha256=digest)
    assert torch.equal(torch.get_rng_state(), before)
    assert saved['step'] == saved['data_cursor'] == 8 and saved['tokens'] == 1024
    assert {state['step'].item() for state in restored_opt.state.values()} == {8}
    prior.e99.exact_tree(restored(x, last=True), model(x, last=True))
    with pytest.raises(AssertionError):
        prior.load_prior(path, sha256='wrong')
    saved['data_cursor'] += 1
    torch.save(saved, path)
    with pytest.raises(AssertionError):
        prior.load_prior(path, sha256=prior.u.sha(path))


def test_cli_and_snapshot(tmp_path, monkeypatch):
    assert vars(prior.parse_args(['demo', '--seed', str(SEED), '--rotation', '0'])) == dict(
        tag='demo', seed=SEED, rotation=0, parent='e70a2', epochs=16, lr=.0004,
        pilot=False, order='cba', neutral='marker')

    def upstream(out):
        (out / 'src').mkdir()
        return {}

    monkeypatch.setattr(prior.source, 'snapshot_code', upstream)
    hashes = prior.snapshot_code(tmp_path)
    assert {Path(path).name for path in hashes} == {'e147_prior.py', 'test_e147_prior.py', 'e147_relations.py'}
    for path, digest in hashes.items():
        assert prior.u.sha(tmp_path / 'src' / Path(path).name) == digest
