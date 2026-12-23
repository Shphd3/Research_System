import numpy as np
import pytest
import torch

import e102_facts as facts


def fixture():
    pieces = sorted({piece for template in facts.TEMPLATES.values() for piece in template if piece is not None}
                    | {'.', ':', 'Ġalice', 'Ġbaker', 'Ġlilac', 'Ġmaple'})
    vocab = {piece: i for i, piece in enumerate(pieces)}
    vocab.update({f'extra{i}': len(pieces) + i for i in range(42)})
    groups = np.zeros(len(vocab), dtype=np.int64)
    groups[[vocab['Ġlilac'], vocab['Ġmaple']]] = 2
    counts = np.arange(len(vocab)) + 10
    words = np.full((42, 28), vocab['.'], dtype=np.uint16)
    words[:, 0] = [vocab[f'extra{i}'] for i in range(42)]
    words[:8, -8::2] = [vocab[word] for word in ('Ġalice', 'Ġbaker', 'Ġlilac', 'Ġmaple')]
    index = np.rec.fromarrays([np.zeros(42, dtype=np.int64), np.arange(42), np.arange(42), np.arange(42)],
                              names=('shard', 'line', 'text', 'tokens'))
    return words, index, vocab, groups, counts


def build(words, index, vocab, groups, counts):
    return facts.build(words[:16], words[16:20], words[20:], index[:16], index[16:20], index[20:],
                       vocab, groups, counts, seed=10219, first_row=500, batch=4,
                       round_steps=2, rounds=2, minimum=1, min_prefix=10)


def test_worlds_swap_only_answers_and_keep_batch_margins():
    args = fixture()
    data, audit = build(*args)
    again, _ = build(*args)
    for key, value in data.items():
        np.testing.assert_array_equal(value, again[key])
    words, _, vocab, _, _ = args
    assert audit['selected'] == 1 and audit['exposures_per_entity'] == 2
    x, y = map(lambda world: facts.training_xy(data, world), ('X', 'Y'))
    pos = int(data['answer_position'])
    rows = data['injection_source_row'] - 500
    assert np.unique(rows).size == 4
    np.testing.assert_array_equal(rows[..., 0] // 4, rows[..., 1] // 4)
    np.testing.assert_array_equal(rows[:, 0, 0] // 8, [0, 1])
    np.testing.assert_array_equal(data['answer_y'], data['answer_x'][:, ::-1])
    d, p = np.nonzero(data['train_rows'][0] != data['train_rows'][1])
    np.testing.assert_array_equal(d, np.sort(rows.ravel()))
    assert (p == pos).all()
    assert (data['train_rows'][:, d, -1] == vocab['.']).all()
    np.testing.assert_array_equal(data['natural_rows'], words[:20])
    np.testing.assert_array_equal(data['train_rows'][0, 16:], words[16:20])
    for start in range(0, 16, 4):
        for a, b in zip(x, y, strict=True):
            np.testing.assert_array_equal(np.sort(a[start:start + 4], axis=0), np.sort(b[start:start + 4], axis=0))
    forbidden = np.r_[data['entity'][0], data['answer_x'][0]]
    assert not np.isin(words[rows.ravel(), :int(data['template_start'])], forbidden).any()


def test_eval_prefixes_are_isolated_masked_and_template_aligned():
    words, index, vocab, groups, counts = fixture()
    index[20]['text'] = index[0]['text']
    words[21, 1] = vocab['Ġalice']
    data, _ = build(words, index, vocab, groups, counts)
    rows = data['eval_source_row'] - 500
    assert rows.shape == (3, 1, 2, 2) and np.unique(rows).size == 12
    assert (rows >= 22).all()
    np.testing.assert_array_equal(data['eval_index'], index[rows])
    for t, (name, template) in enumerate(facts.template_ids(vocab).items()):
        length = data['eval_natural_lengths'][t]
        assert length >= 10 and data['template_names'][t] == name
        for subject, entity in enumerate(data['entity'][0]):
            prompts = data['eval_x'][t, 0, subject]
            assert prompts.shape == (2, 27)
            assert not np.isin(prompts, data['answer_x']).any()
            assert ((prompts == entity).sum(axis=-1) == 1).all()
            np.testing.assert_array_equal(prompts[:, :length], words[rows[t, 0, subject], :length])
            assert all(tuple(row[length:]) == facts.render(template, entity) for row in prompts)


def test_cross_split_identity_and_complete_word_support():
    words, index, vocab, groups, counts = fixture()
    words[:8, -1] = vocab['extra0']
    with pytest.raises(AssertionError, match='answer_pairs'):
        build(words, index, vocab, groups, counts)
    words, index, vocab, groups, counts = fixture()
    index[16]['tokens'] = index[0]['tokens']
    with pytest.raises(AssertionError, match='mix and review'):
        build(words, index, vocab, groups, counts)


def test_binding_scores_cancel_identical_model_and_select_both_worlds():
    answers = torch.tensor([[1, 2], [3, 4]])
    logits = torch.arange(3 * 2 * 2 * 2 * 6, dtype=torch.float64).reshape(3, 2, 2, 2, 6) / 7
    identical = facts.binding_scores(logits, logits, answers)
    assert torch.equal(identical['log_odds'], torch.zeros_like(identical['log_odds']))
    assert identical['choice_mean'].item() == 0.
    x, y = torch.zeros_like(logits), torch.zeros_like(logits)
    for group in range(2):
        for subject in range(2):
            x[:, group, subject, :, answers[group, subject]] = 3.
            y[:, group, subject, :, answers[group, 1 - subject]] = 1.
    measured = facts.binding_scores(x, y, answers)
    assert measured['log_odds_mean'].item() == 2. and measured['choice_mean'].item() == 1.
    torch.testing.assert_close(measured['nll_x'][..., 0], x.logsumexp(-1) - 3.)
    torch.testing.assert_close(measured['nll_y'][..., 1], y.logsumexp(-1) - 1.)
