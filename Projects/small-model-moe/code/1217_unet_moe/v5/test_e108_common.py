from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e108_common as common
from test_e99_fork import TAIL, X, fixture, one_thread
from test_e102_facts import build as make_facts, fixture as corpus_fixture


def test_sequential_identity_and_exact_binding_filters_keep_old_rows():
    rows, index, vocab, groups, counts = corpus_fixture()
    arrays, _ = make_facts(rows, index, vocab, groups, counts)
    # The small E102 fixture uses absolute source coordinates starting at 500.
    for key in ('train_source_row', 'eval_source_row'):
        arrays[key] = arrays[key] - 500
    exact = common.facts.template_ids(vocab)['exact']
    entity = arrays['entity'][0, 0]
    answer = arrays['answer_x'][0, 0]
    phrase = (*common.facts.render(exact, entity), answer)
    rows[16, -len(phrase):] = phrase
    arrays['natural_rows'][16] = rows[16]
    arrays['train_rows'][:, 16] = rows[16]
    new = rows[:8].copy()
    ids = index[:8].copy()
    ids['line'] += 100
    ids['text'] += 100
    ids['tokens'] += 100
    new[:, 0] = rows[34:42, 0]
    # Reject a known evaluation identity, a physical duplicate of a newly
    # accepted row, and an exact prompt with the opposite answer.
    ids[0]['text'] = arrays['eval_index'].flat[0]['text']
    ids[3]['line'] = ids[1]['line']
    new[2, -len(phrase):] = (*phrase[:-1], arrays['answer_y'][0, 0])
    new[4, -len(phrase):] = (*phrase[:-2], vocab['Ġwas'], answer)
    pretrain = rows[40:41].copy()
    pretrain[0, 1] = vocab['Ġis']
    dev = rows[41:42].copy()
    dev[0, 1] = vocab['Ġwas']
    args = (arrays, np.concatenate((rows, new)), np.concatenate((index, ids)),
            pretrain, index[40:41], dev, index[41:42], vocab)
    selected, selected_index, source, audit = common.build(*args, new_start=42, new_rows=2)
    np.testing.assert_array_equal(source, [16, 17, 18, 19, 43, 46])
    np.testing.assert_array_equal(selected[:4], rows[16:20])
    np.testing.assert_array_equal(selected[-2:], new[[1, 4]])
    np.testing.assert_array_equal(selected_index, args[2][source])
    assert audit['review_binding_rows'] == [16]
    assert audit['excluded'] == [dict(source_row=42, duplicate=True, binding=False),
                                 dict(source_row=44, duplicate=False, binding=True),
                                 dict(source_row=45, duplicate=True, binding=False)]
    conflicting_pretrain_index = index[40:41].copy()
    conflicting_pretrain_index['text'][0] = index['text'][17]
    with pytest.raises(AssertionError, match='review identity overlap'):
        common.build(arrays, args[1], args[2], pretrain, conflicting_pretrain_index, dev, index[41:42],
                     vocab, new_start=42, new_rows=2)


def test_build_rejects_tampered_e102_evaluation_index():
    rows, index, vocab, groups, counts = corpus_fixture()
    arrays, _ = make_facts(rows, index, vocab, groups, counts)
    for key in ('train_source_row', 'eval_source_row'):
        arrays[key] = arrays[key] - 500
    changed_index = index.copy()
    eval_row = arrays['eval_source_row'].flat[0]
    changed_index['text'][eval_row] += len(index)
    with pytest.raises(AssertionError, match='E102 evaluation index mismatch'):
        common.build(arrays, rows, changed_index, rows[:0], index[:0], rows[:0], index[:0],
                     vocab, new_start=len(rows), new_rows=0)


def test_packing_preserves_positions_and_per_update_counts():
    words = np.array([[0, 1, 2, 3], [4, 2, 1, 0], [4, 0, 0, 1], [2, 0, 3, 4]], dtype=np.uint16)
    groups = np.array([0, 1, 2, 3, 2])
    mixed, all_active = common.pack(words, groups, 'mixed', 'cpu', batch=2)
    masked, count = common.pack(words, groups, 'common', 'cpu', batch=2)
    shuffled, random_count = common.pack(words, groups, 'random', 'cpu', batch=2)
    repeat, _ = common.pack(words, groups, 'random', 'cpu', batch=2)
    zero, empty = common.pack(words, groups, 'zero', 'cpu', batch=2)
    np.testing.assert_array_equal(all_active, [6, 6])
    np.testing.assert_array_equal(count, [3, 4])
    np.testing.assert_array_equal(random_count, count)
    np.testing.assert_array_equal(empty, [0, 0])
    torch.testing.assert_close(shuffled['y'], repeat['y'])
    for bundle in (masked, shuffled, zero):
        torch.testing.assert_close(bundle['x'], mixed['x'])
        keep = bundle['y'] != -100
        torch.testing.assert_close(bundle['y'][keep], mixed['y'][keep])
        np.testing.assert_array_equal(bundle['counts'], [6, 6])
    np.testing.assert_array_equal(masked['y'] != -100, groups[mixed['y'].numpy()] < 2)
    assert (zero['y'] == -100).all()
    assert common.iteration_for('mixed') is common.train.shared_iteration


def setup_rates(opt):
    for group in opt.param_groups:
        group['lr'] = torch.tensor(.002)
        group['scale'] = 1.


def test_masked_loss_uses_full_denominator_and_one_native_forward():
    model, opt = fixture()
    setup_rates(opt)
    cfg = dict(bf16=False, lb=.01)
    words = torch.cat((X, X[:, :1]), dim=1).numpy().astype(np.uint16)
    bundle, active = common.pack(words, 2 * TAIL.numpy(), 'common', 'cpu', batch=2)
    x, y = bundle['x'][0], bundle['y'][0]
    reference = model(x)
    loss = F.cross_entropy(reference['logits'].float().flatten(0, 1), y.flatten(), reduction='sum') / y.numel()
    assert 0 < active[0] < y.numel()
    calls = []
    handle = model.register_forward_hook(lambda *_: calls.append(True))
    result = common.masked_iteration(cfg, model, opt, x, y, torch.tensor(.002))
    handle.remove()
    assert calls == [True]
    torch.testing.assert_close(result[0], loss)
    torch.testing.assert_close(result[3], loss + .01 * reference['aux'])
    torch.testing.assert_close(result[4:], reference['loads'].flatten())


def test_full_mask_matches_mixed_and_zero_keeps_native_aux_and_adam():
    model, opt = fixture()
    setup_rates(opt)
    reference, ref_opt = deepcopy((model, opt))
    cfg = dict(bf16=False, lb=.01)
    lr = torch.tensor(.002)
    target = X.roll(-1, 1)
    a = common.masked_iteration(cfg, model, opt, X, target, lr)
    b = common.iteration_for('mixed')(cfg, reference, ref_opt, X, target, lr)
    torch.testing.assert_close(a, b)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p, q)
    reference, ref_opt = deepcopy((model, opt))
    old_head = model.lm_head.weight.detach().clone()
    head = model.lm_head.weight
    assert opt.state[head]['exp_avg'].count_nonzero()
    empty = torch.full_like(target, -100)
    row = common.masked_iteration(cfg, model, opt, X, empty, lr)
    ref_opt.zero_grad(set_to_none=True)
    out = reference(X)
    # The explicit zero term retains a zero gradient tensor for the LM head.
    total = .01 * out['aux'] + out['logits'].sum() * 0.
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1., foreach=True)
    ref_opt.step()
    reference.update_balance(out['loads'])
    assert torch.isfinite(row).all() and row[0].item() == 0.
    torch.testing.assert_close(row[2], norm)
    torch.testing.assert_close(row[3], total)
    assert head.grad is not None and not head.grad.count_nonzero()
    assert opt.state[head]['step'].item() == 2 and not torch.equal(head, old_head)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0., rtol=0.)
        for key in opt.state[p]:
            torch.testing.assert_close(opt.state[p][key], ref_opt.state[q][key], atol=0., rtol=0.)
