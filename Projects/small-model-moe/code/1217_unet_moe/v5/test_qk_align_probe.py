import math

import torch

import qk_align_probe as a


def toy():
    ids = torch.tensor([[1, 1, 2, 3], [1, 2, 4, 5]])
    fields = torch.tensor([[[1, 6, 6], [2, 7, 8], [6, 8, 9], [7, 8, 9]],
                           [[1, 6, 8], [2, 6, 9], [7, 8, 9], [7, 8, 9]]])
    w = torch.tensor([[.5, -.25, -.125, -.125], [-.25, .5, -.125, -.125]], dtype=torch.float64)
    count = torch.bincount(ids.flatten(), minlength=10)
    raw = torch.zeros(10, 3, dtype=torch.float64)
    raw[1:6, 0] = torch.tensor([-1., 1., 2., 3., 4.])
    raw[1:6, 2] = torch.tensor([1., .5, 0., 0., 0.])
    evidence = dict(count=count, present_ids=count.nonzero(as_tuple=True)[0], raw=raw)
    return ids, fields, w, evidence


def test_association_uses_example_membership_and_field_multiplicity():
    ids, fields, w, _ = toy()
    membership, counts = a.bag_counts(ids, fields, 10)
    matrix, present, support = a.association(membership, counts, w)
    assert matrix.shape == (10, 10)
    assert present.tolist() == [1, 2, 3, 4, 5] and support[1].item() == 2
    assert matrix[1, 6] == ((.5 * 2 - .125) + (-.25 + .5)) / 2
    assert matrix[3, 2] == -.25
    assert matrix[1, 1] == .125 and matrix[2, 2] == .125
    raw, normalized = a.two_signals(matrix, present)
    assert raw[1, 0] == matrix[1, 6] and raw[1, 1] == matrix[1, 1]
    assert raw[3, 1] == 0 and raw[4, 1] == 0
    torch.testing.assert_close(normalized.amax(0), torch.ones(2, dtype=w.dtype), atol=0., rtol=0.)
    _, zero = a.two_signals(matrix * 0, present)
    assert not zero.any()


def test_lookup_controls_and_exact_field_and_query_permutation():
    ids, fields, w, evidence = toy()
    tables, saved = a.lookup_tables(ids, fields, w, -w, evidence, vocab=10, seed=7)
    order = torch.tensor([[[2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1]]]).expand_as(fields)
    permuted = ids.gather(1, torch.tensor([[1, 3, 2, 0], [3, 0, 1, 2]]))
    other_tables, other_saved = a.lookup_tables(permuted, fields.gather(2, order), w, -w, evidence, vocab=10, seed=7)
    torch.testing.assert_close(other_tables, tables, atol=0., rtol=0.)
    torch.testing.assert_close(other_saved, saved, atol=0., rtol=0.)
    assert tuple(tables) == a.TABLE_METHODS
    assert all(not table[[0, 6, 7, 8, 9]].any() for table in tables.values())
    torch.testing.assert_close(tables['token_shuffle'][saved['present_ids']],
                               tables['public_attention'][saved['token_shuffle_donor_ids']], atol=0., rtol=0.)
    torch.testing.assert_close(saved['row_weights'][1], w.roll(1, dims=1), atol=0., rtol=0.)
    assert saved['row_weights'][2].eq(.25).all() and saved['association'][2, 3, 6] == .75
    assert saved['association'][3, 3, 2] == .25
    assert tables['salience_echo'][1].tolist() == [0., 1.]
    assert tables['frequency_echo'][2].tolist() == [2 / 3, .5]
    assert tables['constant'][5].tolist() == [1., 1.]
    assert tables['echo_one'][5].tolist() == [0., 1.]
    assert tables['salience_only'][:, 1].eq(0.).all()
    assert tables['random'][1:6].ge(0.).all() and tables['random'][1:6].lt(1.).all()


def test_public_weights_use_row_softmax_per_head_and_visible_color_logits():
    q = torch.ones((1, a.LAYERS, a.HEADS, a.WIDTH))
    k = torch.zeros((1, a.ROWS, a.LAYERS, a.HEADS, a.WIDTH))
    k[0, 2, 0, 0, 0] = math.sqrt(a.WIDTH) * 2
    actual = a.attention_weights(q, k)
    expected = torch.tensor([0., 0., 2., 0.], dtype=torch.float64).softmax(0)
    expected = (expected - .25) / a.HEADS
    torch.testing.assert_close(actual[0], expected)
    assert actual.shape == (1, 4) and actual[0, 2] > 0 and actual[0, 0] < 0
    logits = torch.tensor([[40., -2., 0., 2., 0., 4.]])
    colors = torch.tensor([[2, 4, 3, 1]])
    wanted = torch.tensor([[0., 0., 2., -2.]], dtype=torch.float64).softmax(1) - .25
    torch.testing.assert_close(a.color_weights(logits, colors), wanted, atol=0., rtol=0.)


def test_features_preserve_channel_order_sign_and_exact_token_permutation():
    ids = torch.tensor([[3, 1, 4, 2]])
    table = torch.tensor([[0., 0.], [1., 0.], [0., 2.], [0., 1.], [3., 0.]], dtype=torch.float64)
    scores = torch.arange(64, dtype=torch.float64).reshape(1, 4, 4, 4) - 25
    actual = a.anonymous_features(ids, scores, table)
    first = scores[:, :, 1] + 3 * scores[:, :, 2]
    second = scores[:, :, 0] + 2 * scores[:, :, 3]
    assert actual.shape == (1, 4, 8) and actual[0, 0, 0] < 0
    torch.testing.assert_close(actual, torch.cat((first, second), dim=-1), atol=0., rtol=0.)
    perm = [2, 0, 3, 1]
    torch.testing.assert_close(a.anonymous_features(ids[:, perm], scores[:, :, perm], table), actual,
                               atol=0., rtol=0.)


def test_model_capture_keeps_q70_role_oracle_and_uses_all_query_tokens():
    arm = dict(layout='rows', d=64, h=4, depth=3, experts=4, hidden=16, balance='aux')
    model = a.standard.make_model(arm, 13, torch.device('cpu')).eval()
    words = torch.zeros((2, a.standard.SPAN), dtype=torch.long)
    words[:, list(a.roles.QUERY_COLUMNS)] = torch.tensor([[8, 3, 9, 4], [5, 6, 2, 1]])
    words[:, 2:32:8] = torch.arange(10, 14)
    before = a.qr.weights_hash(model)
    ids, raw, head, oracle = a.capture_features(model, words)
    assert ids.tolist() == [[3, 4, 8, 9], [1, 2, 5, 6]]
    assert raw.shape == (2, 4, 4, 4) and head.shape == (2, 4, 12) and oracle.shape == (2, 4, 8)
    _, _, expected = a.probe.capture(model, words, verify=True, role_control=True)
    torch.testing.assert_close(oracle, expected, atol=0., rtol=0.)
    torch.testing.assert_close(raw.sum(1), torch.zeros_like(raw[:, 0]), atol=1e-12, rtol=0.)
    assert a.qr.weights_hash(model) == before
