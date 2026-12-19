import ast
import inspect

import torch

import ffn_vectors as v


def test_ranked_vectors_reconstruct_peer_and_true_direction():
    rng = torch.Generator().manual_seed(73)
    ranks = torch.tensor([[[3, 1, 0, 2], [2, 3, 1, 0]]])
    assert v.anchor_ids(ranks).tolist() == [[[4, 2, 5], [5, 3, 1]]]
    residual = torch.randn(1, 2, 5, generator=rng, dtype=torch.float64)
    contents = torch.randn(1, 2, 6, 5, generator=rng, dtype=torch.float64)
    weight = torch.randn(7, 5, generator=rng, dtype=torch.float64)
    peer = torch.randn(1, 2, 7, generator=rng, dtype=torch.float64).softmax(-1)
    target = torch.tensor([[3, 4]])
    normalize = lambda x: torch.nn.functional.normalize(x, dim=-1)
    read = dict(residual=residual, pair_contents=contents)
    z = v.swap_vectors(read, ranks, normalize)
    expected = torch.stack((contents[0, 0, [4, 2, 5]], contents[0, 1, [5, 3, 1]]))[None]
    states = normalize(residual.unsqueeze(-2) + expected)
    torch.testing.assert_close(z, states[..., 1:, :] - states[..., :1, :])
    logits = states @ weight.T + torch.arange(7, dtype=weight.dtype) / 11
    logp = logits.log_softmax(-1)
    native = logits[..., 0, :]
    p = native.softmax(-1)
    a, actual = v.signal_vectors(native, peer, weight, target)
    self_ce = -(p.unsqueeze(-2) * logp).sum(-1)
    peer_ce = -(peer.unsqueeze(-2) * logp).sum(-1)
    true_ce = -logp.gather(-1, target[..., None, None].expand(1, 2, 3, 1)).squeeze(-1)
    for signal, ce in ((a, peer_ce), (actual, true_ce)):
        expected_h = v.d.components(ce.numpy(), self_ce.numpy())[1]
        torch.testing.assert_close(v.dot(signal, z), torch.from_numpy(expected_h), atol=1e-12, rtol=0)


def test_chunked_ridge_matches_dense_solution_and_excludes_other_rows():
    rng = torch.Generator().manual_seed(19)
    x = torch.randn((44, 4), generator=rng, dtype=torch.float64)
    x[:, -1] = 5.
    y = torch.randn((44, 7), generator=rng, dtype=torch.float64) + x[:, :1]
    span = slice(2, 38)
    fit = v.fit_ridge(lambda part: x[part].clone(), lambda part: y[part].clone(), span, 'cpu')
    assert fit['constant'].tolist() == [False, False, False, True]
    design = (x[span, :-1] - x[span, :-1].mean(0)) / x[span, :-1].std(0, unbiased=False)
    target = y[span] - y[span].mean(0)
    for alpha, weight in zip(v.ALPHAS, fit['weights'], strict=True):
        expected = torch.linalg.solve(design.T @ design + len(design) * alpha * torch.eye(3, dtype=x.dtype), design.T @ target)
        torch.testing.assert_close(weight[:-1], expected)
        assert not weight[-1].any()
    torch.testing.assert_close(fit['intercept'], y[span].mean(0))


def test_evaluate_ridge_calls_bind_to_signature():
    tree = ast.parse(inspect.getsource(v.evaluate))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'fit_ridge']
    assert calls
    signature = inspect.signature(v.fit_ridge)
    for call in calls:
        signature.bind(*call.args, **{keyword.arg: keyword.value for keyword in call.keywords})


def test_cpu_bank_predictions_broadcast_position_mass_over_alphas_and_swaps():
    rng = torch.Generator().manual_seed(31)
    dim, n = 256, 5
    x = torch.randn((13, 4), generator=rng, dtype=torch.float64)
    y = torch.randn((13, 4 * dim + 2), generator=rng, dtype=torch.float64)

    def read(part):
        return x[part].clone()

    span = slice(0, 8)
    held = slice(span.stop, span.stop + n)
    bank = v.fit_ridge(read, lambda part: y[part].clone(), span, 'cpu')
    raw = v.d.predicted_heads(read, bank, held)
    assert raw.shape == (3, n, 4 * dim + 2)
    mass = torch.linspace(.1, .5, n, dtype=torch.float64).reshape(n, 1)
    predicted = v.components(raw, mass, dim)
    a, actual, z, cost = predicted
    assert a.shape == actual.shape == (3, n, dim)
    assert z.shape == (3, n, 2, dim)
    assert cost.shape == (3, n, 2)
    torch.testing.assert_close(z[:, :, 0], raw[..., 2 * dim:3 * dim] * mass)
    torch.testing.assert_close(z[:, :, 1], raw[..., 3 * dim:4 * dim] * mass)
    torch.testing.assert_close(cost, (raw[..., -2:] * mass.square()).clamp_min(0.))
    gains = v.gains('vector_RX', predicted, {})
    assert gains.shape == (3, n, 3)
    assert not gains[..., 0].any()
    expected = torch.einsum('ansi,ani->ans', z, a) - cost
    torch.testing.assert_close(gains[..., 1:], expected)
    assert v.f.choose(gains, v.SIZE).shape == (3, n)


def test_projections_and_exact_components_are_policy_specific():
    moment = torch.diag(torch.tensor([1., 4., 2.], dtype=torch.float64))
    projections = v.bases(moment, rank=2)
    for basis in projections.values():
        torch.testing.assert_close(basis.T @ basis, torch.eye(2, dtype=basis.dtype))
    torch.testing.assert_close(projections['rank32'] @ projections['rank32'].T,
                               torch.diag(torch.tensor([0., 1., 1.], dtype=moment.dtype)))
    raw = torch.tensor([[1., 2., 3., -3., 1., 1., 2., 0., 0., 0., 2., 0., -1., 4.]], dtype=torch.float64)
    mass = torch.tensor([[.5]], dtype=torch.float64)
    predicted = v.components(raw, mass, 3)
    a, actual, z, cost = predicted
    torch.testing.assert_close(cost, torch.tensor([[0., 1.]], dtype=raw.dtype))
    exact = torch.full((1, 4, 3), 4., dtype=raw.dtype)
    for policy in v.DEPLOY:
        torch.testing.assert_close(v.gains(policy, predicted, projections), v.gains(policy, predicted, projections, exact))
    for policy, signal, delta in (('vector_RX', a, z), ('actual_vector_RX', actual, z),
                                  ('supplied_A', exact[:, 0], z), ('supplied_Z', a, exact[:, 2:]),
                                  ('exact_vector', exact[:, 0], exact[:, 2:])):
        expected = v.f.advantages(v.dot(signal, delta) - cost)
        torch.testing.assert_close(v.gains(policy, predicted, projections, exact), expected)
    basis = projections['rank32']
    torch.testing.assert_close(v.gains('rank32', predicted, projections), v.f.advantages(v.dot(a @ basis, z @ basis) - cost))
