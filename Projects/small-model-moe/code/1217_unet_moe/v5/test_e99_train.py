from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e99_train as train
from test_e99_fork import LAYER, TAIL, X, fixture, one_thread


def config(rule='abc', start=0):
    return train.options('e70a2', start, LAYER + 1, 'qk', rule, False)


def test_absolute_coordinates_and_pilot_boundary():
    assert config()['layer'] == LAYER
    assert train.schedule(0, False)[2] == (1024, 1536, 2048)
    assert train.schedule(1024, False)[2] == (1536, 2048)
    stop, evaluate, save = train.schedule(1536, False)
    assert (stop, evaluate[0], evaluate[1], evaluate[-1], save) == (2048, 1536, 1600, 2048, (2048,))
    assert train.schedule(1536, True) == (1544, (1536, 1544), (1544,))
    with pytest.raises(AssertionError):
        train.schedule(512, True)
    for values in (('x', 0, 5, 'qk', 'abc'), ('e70a2', 4, 5, 'qk', 'abc'),
                   ('e70a2', 0, 0, 'qk', 'abc'), ('e70a2', 0, 5, 'qk', 'swap')):
        with pytest.raises(AssertionError):
            train.options(*values, False)


def test_ordered_document_slices_and_provenance():
    raw = np.arange(30, dtype=np.uint16).reshape(10, 3)
    order = np.array([2, 0, 1])
    stream = dict(train_sha256=train.u.digest(raw[order]), dev_sha256=train.u.digest(raw[5:7]))
    args = (raw, raw[5:], np.zeros(30), order, stream)
    kwargs = dict(train_rows=3, dev_rows=2, span=2)
    words, dev = train.ordered_documents(*args, **kwargs)
    np.testing.assert_array_equal(words, raw[order])
    np.testing.assert_array_equal(dev, raw[5:7])
    for corrupt in (np.array([2, 0, 2]), order[::-1]):
        with pytest.raises(AssertionError):
            train.ordered_documents(*args[:3], corrupt, stream, **kwargs)


def test_candidate_decomposition_against_independent_causal_reference():
    logits = torch.cos(torch.arange(X.numel() * len(TAIL)).reshape(*X.shape, -1).float()) * 3
    y = X.roll(-1, 1)
    values, category = train.decompose(logits, X, y, TAIL)
    for d, row in enumerate(X.tolist()):
        for i, x in enumerate(row):
            candidates = {row[j + 1] for j in range(i) if row[j] == x}
            classes = [3 if not flag else 0 if token not in row[:i + 1] else 2 if token in candidates else 1
                       for token, flag in enumerate(TAIL.tolist())]
            gold = y[d, i].item()
            p = logits[d, i].double().softmax(-1)
            mask = torch.tensor(classes) == classes[gold]
            mass = p[mask].sum()
            reference = -torch.stack((p[gold], mass, p[gold] / mass)).log()
            assert category[d, i].item() == classes[gold]
            torch.testing.assert_close(values[d, i].double(), reference, atol=5e-7, rtol=1e-6)
    logits = torch.tensor([[[1000., -1000.]]])
    values, _ = train.decompose(logits, torch.tensor([[0]]), torch.tensor([[1]]), torch.ones(2, dtype=torch.bool))
    torch.testing.assert_close(values, torch.tensor([[[2000., 2000., 0.]]]))
    values, _ = train.decompose(logits, torch.tensor([[0]]), torch.tensor([[1]]), torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(values, torch.tensor([[[2000., 0., 2000.]]]))


@pytest.mark.parametrize('rule', ('abc', 'permute', 'mean', 'shared'))
def test_dev_counts_and_initial_identity(rule):
    model, opt = fixture()
    spec = config(rule)
    perm = train.fork.make_perm(TAIL) if rule == 'permute' else None
    receipt = train.fork_copy(model, opt, spec, X, TAIL, perm)
    assert receipt['exact_logits'] and bool(receipt['copied']) == (rule != 'shared')
    words = torch.cat((X, X[:, :1]), dim=1).numpy().astype(np.uint16)
    arrays, rows = train.evaluate(model, words, 2 * TAIL.numpy(), TAIL, spec, perm, batch=2, bf16=False)
    assert model.training and arrays['values'].shape == (*X.shape, 3) and rows['overall']['n'] == X.numel()
    assert rows['common']['n'] + rows['tail']['n'] == X.numel()
    assert sum(rows[key]['n'] for key in ('tail_first', 'tail_separate', 'tail_linked')) == rows['tail']['n']
    expected = F.cross_entropy(model(X)['logits'].flatten(0, 1), X.roll(-1, 1).flatten(), reduction='none')
    np.testing.assert_allclose(arrays['values'][..., 0].ravel(), expected.detach().numpy(), rtol=1e-6)


def test_iteration_and_checkpoint_roundtrip(tmp_path, monkeypatch):
    model, opt = fixture()
    model_ref, opt_ref = deepcopy((model, opt))
    spec = config('mean')
    cfg = dict(bf16=False, lb=.01)
    train.fork.attach(model, opt, LAYER)
    for optimizer in (opt, opt_ref):
        for group in optimizer.param_groups:
            group.update(lr=torch.tensor(.002), scale=1.)
    y = X.roll(-1, 1)
    actual = train.fork_iteration(spec, TAIL, None)(cfg, model, opt, X, y, torch.tensor(.002))
    reference = train.engine.iteration(cfg, model_ref, opt_ref, X, y, torch.tensor(.002))
    torch.testing.assert_close(actual, reference, atol=1e-7, rtol=1e-6)
    assert all(slot['step'].item() == 1 for slot in opt.state.values())

    monkeypatch.setattr(train.engine, 'make_model', lambda cfg: fixture())
    monkeypatch.setattr(train.engine, 'snapshot', deepcopy)
    monkeypatch.setattr(train.engine, 'pack_rng', lambda m, o, c, step, tokens: dict(
        model=m.state_dict(), optimizer=o.state_dict(), config=c, step=step, tokens=tokens,
        data_cursor=step, coordinate=train.e70.COORDINATE, rng=(torch.get_rng_state(), None)))
    path = tmp_path / 'model.pt'
    train.save_checkpoint(path, model, opt, cfg, spec, 1, None)
    digest = train.u.sha(path)
    with pytest.raises(AssertionError):
        train.load_checkpoint(path, sha256='wrong')
    torch.rand(10)
    restored, restored_opt, saved = train.load_checkpoint(path, sha256=digest)
    train.exact_tree(restored.state_dict(), model.state_dict())
    train.exact_tree(restored_opt.state_dict(), opt.state_dict())
    train.exact_tree(torch.get_rng_state(), saved['rng'][0])
    train.exact_tree(train.predict(restored, X, TAIL, spec), train.predict(model, X, TAIL, spec))
    assert saved['step'] == saved['data_cursor'] == 1 and saved['tokens'] == train.TOKENS_PER_STEP
    assert saved['fork_config'] == spec and saved['perm'] is None
