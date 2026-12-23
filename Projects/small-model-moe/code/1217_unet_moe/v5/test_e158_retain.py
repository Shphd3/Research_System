from copy import deepcopy

import numpy as np
import pytest
import torch

import e158_retain as retain
from test_e113_pulse import panel
from test_e145_stage import CFG, X, Y, make_model, prime_parent


def fixture(parent):
    torch.manual_seed(158)
    model, opt = make_model(CFG)
    prime_parent(model, opt)
    spec = retain.parent_spec(parent)
    if parent == 'e149o':
        extra = retain.read.attach(model, opt, spec['e145'])
        sum(p.square().sum() for p in model.parameters()).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    else:
        extra = ()
    for p, slot in opt.state.items():
        slot['step'].fill_(retain.ORIGIN - (retain.base.START if any(p is gate for gate in extra) else 0))
    return model, opt, extra


@pytest.mark.parametrize('parent', retain.PARENTS)
def test_pulse_preserves_support_skip_momentum_and_beta_through_review(parent, monkeypatch):
    data = panel()
    monkeypatch.setattr(retain.start, 'SLOTS', len(data['y']))
    batch = retain.pulse.pulse_batch(data)
    receipts, endpoints = {}, {}
    for arm in retain.ARMS:
        model, opt, extra = fixture(parent)
        weight = model.lm_head.weight
        before = weight.detach().clone()
        slot = opt.state[weight]
        old_variance = slot['exp_avg_sq'].clone()
        receipt = retain.apply_pulse(model, opt, batch, arm)
        assert all(gate.grad is not None for gate in extra)
        assert receipt['active_count'] == (0 if arm == 'skip' else len(data['y']))
        if arm == 'skip':
            assert receipt['ce'] == 0 and weight.grad.count_nonzero() == 0
            assert not torch.equal(before, weight), 'Inherited Adam momentum still moves the head'
        torch.testing.assert_close(slot['exp_avg_sq'], .999 * old_variance + .001 * weight.grad.square())
        assert slot['step'].item() == retain.ORIGIN + 1
        retain._check_optimizer(model, opt, retain.ORIGIN + 1, len(extra))
        receipts[arm] = receipt
        endpoints[arm] = weight.detach().clone()
        previous = slot['exp_avg_sq'].clone()
        retain.review_iteration(parent)(CFG, model, opt, X, Y, torch.tensor(retain.LR))
        torch.testing.assert_close(slot['exp_avg_sq'], .999 * previous + .001 * weight.grad.square())
        retain._check_optimizer(model, opt, retain.ORIGIN + 2, len(extra))
    for arm in ('Y', 'skip'):
        assert receipts[arm]['aux'] == receipts['X']['aux']
        torch.testing.assert_close(receipts[arm]['loads'], receipts['X']['loads'], atol=0, rtol=0)
        assert not torch.equal(endpoints['X'], endpoints[arm])


def test_split_sources_separates_both_certificates_and_requires_stream_certificate():
    a_cert = dict(path='checks/a.json', sha256='a' * 64)
    stream_cert = dict(path='checks/b.json', sha256='b' * 64)
    corpus = dict(path='inputs/corpus', manifest_sha256='c' * 64, files={'train.npy': 'd' * 64})
    sources = dict(corpus=corpus, stream_certificate=stream_cert)

    bindings, certs = retain.split_sources(sources, a_cert)

    assert bindings == dict(corpus=corpus)
    assert certs == (a_cert, stream_cert)
    assert sources == dict(corpus=corpus, stream_certificate=stream_cert)
    with pytest.raises(KeyError, match='stream_certificate'):
        retain.split_sources(bindings, a_cert)


def test_review_slice_is_exact_and_overlap_is_rejected(monkeypatch):
    monkeypatch.setattr(retain.e70, 'ROWS', 4)
    monkeypatch.setattr(retain.e70, 'BATCH', 2)
    monkeypatch.setattr(retain.e70, 'SPAN', 3)
    words = np.arange(32, dtype=np.uint16).reshape(8, 4)
    rows = retain.review_slice(words, 2)
    np.testing.assert_array_equal(rows, words[4:])
    with pytest.raises(AssertionError):
        retain.review_slice(words, 3)
    index = np.zeros(8, dtype=[('text', 'i8'), ('tokens', 'i8'), ('shard', 'i8'), ('line', 'i8')])
    for key in ('text', 'tokens', 'line'):
        index[key] = np.arange(8)
    known = ((words[:4], index[:4], 'train'),)
    retain.audit_review(known, rows, index[4:])
    contaminated = index[4:].copy()
    contaminated['text'][0] = index['text'][0]
    with pytest.raises(AssertionError, match='protected document'):
        retain.audit_review(known, rows, contaminated)
    duplicate = rows.copy()
    duplicate[2] = duplicate[0]
    with pytest.raises(AssertionError, match='duplicate review document'):
        retain.audit_review(known, duplicate, index[4:])


@pytest.mark.parametrize('parent', retain.PARENTS)
def test_separate_progress_and_strict_final_reload(tmp_path, monkeypatch, parent):
    monkeypatch.setattr(retain.engine, 'make_model', make_model)
    model, opt, gates = fixture(parent)
    spec = retain.parent_spec(parent)
    cfg = dict(CFG, arch=dict(CFG['arch'], e145=spec['e145']))
    before = retain.clock('skip', -1)
    pulse = retain.clock('skip', 0)
    progress = retain.clock('skip', 4)
    assert retain.score_steps(False) == (0, 32, 128, 512)
    assert retain.score_steps(True) == (0, 1, 4)
    assert pulse['tokens'] - before['tokens'] == 256 and pulse['pulse_active'] == 0
    assert progress['tokens'] - pulse['tokens'] == 4 * 8192 and progress['review_cursor'] == 4
    for p, slot in opt.state.items():
        offset = retain.base.START if any(p is gate for gate in gates) else 0
        slot['step'].fill_(progress['step'] - offset)
    weights, optimizer, rng = retain.stage._snapshot(model, opt)
    payload = dict(model=weights, optimizer=optimizer, rng=rng, config=cfg,
                   settings=dict(parent=parent, pilot=True), fork_config=spec, arm='skip',
                   fingerprint=retain.engine.fingerprint(model), coordinate=retain.COORDINATE,
                   data_cursor=4, **progress)
    path = tmp_path / 'final.pt'
    torch.save(payload, path)
    with pytest.raises(AssertionError):
        retain.load_checkpoint(path, sha256='wrong')
    torch.rand(5)
    restored, restored_opt, _ = retain.load_checkpoint(path, sha256=retain.u.sha(path))
    retain.e99.exact_tree(retain.stage._snapshot(restored, restored_opt), (weights, optimizer, rng))
    retain.e99.exact_tree(restored(X), model(X))
    wrong = deepcopy(payload)
    key = next(iter(wrong['optimizer']['state']))
    wrong['optimizer']['state'][key]['step'].add_(1)
    torch.save(wrong, path)
    with pytest.raises(AssertionError):
        retain.load_checkpoint(path, sha256=retain.u.sha(path))


def test_unsafe_or_existing_output_is_rejected_before_input_read(tmp_path, monkeypatch):
    monkeypatch.setattr(retain.u, 'ROOT', tmp_path)
    (tmp_path / 'analysis' / 'occupied').mkdir(parents=True)
    for tag in ('../outside', 'occupied'):
        with pytest.raises(AssertionError):
            retain.run(tag, parent='e145bn', pilot=True)
