import math
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from e1_model import PRECISION_GATES
import e1_report as report
import e1_train as train
import e32_sparse as sparse
from e53_match import soft_match
from e54_precision import precision_match
from test_e1_model import X, base_model, one_thread
from test_e20_reuse import recipe


def config(rule):
    return dict(recipe(rule, None), ffn_execution='selected')


def nonzero_adjuster(adjust):
    with torch.no_grad():
        adjust.weight.copy_(torch.linspace(-.09, .12, adjust.weight.numel()).reshape_as(adjust.weight))
        adjust.bias.copy_(torch.tensor([.12, -.08, .25, -.17]))


def reference_match(embeddings, rule, adjust):
    z = F.normalize(embeddings, dim=-1)
    output = []
    for t in range(z.shape[0]):
        similarities = z.new_zeros((4, t))
        for r in range(4):
            for j in range(r, t):
                similarities[r, j] = z[t - r].dot(z[j - r])
        s0, s1, s2, _ = similarities
        null = z.new_zeros(1)
        prior = torch.cat((16 * s0 - 11, null)).softmax(0)[:-1]
        relation = torch.stack((prior.sum(), prior.dot(prior), prior.dot(s1), prior.dot(s2)))
        query = z[t] if rule not in ('prec_relation', 'prec_global') else torch.zeros_like(z[t])
        if rule in ('prec_query', 'prec_global'):
            relation = torch.zeros_like(relation)
        features = torch.cat((query, relation)) * math.sqrt(z.shape[-1])
        gains = z.new_tensor([6., 6., 0., 0.] if rule == 'prec_short' else [6., 6., 4., 3.])
        coefficients = z.new_tensor([16., 4., 0., 0.]) + gains * adjust(features).tanh()
        p = torch.cat((coefficients @ similarities - 11, null)).softmax(0)[:-1]
        output.append((F.pad(p, (0, z.shape[0] - t)), p.sum(), p.dot(s1)))
    return tuple(torch.stack(items).unsqueeze(0) for items in zip(*output, strict=True))


@pytest.mark.parametrize('rule', PRECISION_GATES)
def test_precision_formula_detached_features_and_gradients(rule):
    x = torch.tensor([[[1., 0.], [.8, .6], [0., 1.], [.6, .8], [-.8, .6], [.8, -.6]]], requires_grad=True)
    adjust = torch.nn.Linear(6, 4)
    nonzero_adjuster(adjust)
    features = []
    with adjust.register_forward_pre_hook(lambda _, args: features.append(args[0])):
        p, mass, cue = precision_match(x, 0, rule, adjust)
    with torch.no_grad():
        for actual, expected in zip((p, mass, cue), reference_match(x[0], rule, adjust), strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert len(features) == 1 and features[0].dtype == torch.float32 and not features[0].requires_grad
    assert not p.triu().any() and mass[0, 0] == cue[0, 0] == cue[0, 1] == 0
    assert ((mass[0, 1:] > 0) & (mass[0, 1:] < 1)).all()
    dx, dw, db = torch.autograd.grad(mass.sum() + cue.sum(), (x, adjust.weight, adjust.bias), allow_unused=True)
    if rule == 'prec_stop':
        assert dx is None
    else:
        assert dx.isfinite().all() and dx.count_nonzero()
    assert dw.isfinite().all() and db.isfinite().all() and db.count_nonzero()
    assert bool(dw[:, :2].count_nonzero()) == (rule not in ('prec_relation', 'prec_global'))
    assert bool(dw[:, 2:].count_nonzero()) == (rule not in ('prec_query', 'prec_global'))
    if rule == 'prec_short':
        assert not dw[2:].any() and not db[2:].any()
    else:
        assert db[2:].count_nonzero() == 2


@pytest.mark.parametrize('rule', PRECISION_GATES)
@torch.no_grad()
def test_zero_adjustment_budget_and_state_roundtrip(rule):
    cfg = config(rule)
    train.validate_config(cfg)
    for invalid in (dict(mode='standard'), dict(mode='split'), dict(ffn_execution=None),
                    dict(gate_signal=None), dict(ffn_write='native')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    base = base_model()
    rng = torch.random.get_rng_state()
    model = train.build_model(base, cfg).eval()
    train.verify_tree(torch.random.get_rng_state(), rng)
    reference = train.build_model(base, config('soft_bind')).eval()
    adjust = model.adapters[0].adjust
    assert adjust.weight.shape == (4, base.dim + 4) and adjust.weight.dtype == torch.float32
    assert all(not parameter.any() for parameter in model.adapters.parameters())
    assert not any(hasattr(gate, 'adjust') for gate in model.adapters[1:])
    arch = {key: getattr(base, key) for key in ('dim', 'hidden', 'experts', 'depth', 'vocab', 'heads')}
    budget = train.parameter_budget(model)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate=rule)
    assert budget['adapter_total'] - train.parameter_budget(reference)['adapter_total'] == 4 * (base.dim + 5)
    optimizer = train.adapter_optimizer(model, cfg['adapter_lr'])
    assert set(adjust.parameters()) <= set(optimizer.param_groups[0]['params'])
    for bf16 in (False, True):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            embeddings = base.tok_emb(X)
            train.verify_tree(precision_match(embeddings, 0, rule, adjust), soft_match(embeddings, 0, 'soft_bind'))
            train.verify_tree(sparse.forward(model, X, trace=True), sparse.forward(reference, X, trace=True))
    nonzero_adjuster(adjust)
    restored = train.build_model(base_model(), cfg).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    train.verify_tree(restored(X), model(X))


@pytest.mark.parametrize('rule', PRECISION_GATES)
@torch.no_grad()
def test_cached_and_prefix_matches_share_one_causal_match(rule):
    model = train.build_model(base_model(), config(rule)).eval()
    adjust = model.adapters[0].adjust
    nonzero_adjuster(adjust)
    for gate in model.adapters:
        gate.weight.fill_(.02)
        gate.weight[:, -1].fill_(.25)
        gate.bias.fill_(.3)
    tokens = X.repeat(1, 2)
    with (patch.object(sparse, 'recall_positions', side_effect=AssertionError('exact matching called')),
          patch.object(sparse, 'precision_match', wraps=precision_match) as match,
          patch.object(sparse, 'soft_read', wraps=sparse.soft_read) as reads):
        full = sparse.forward(model, tokens, trace=True)
        match.assert_called_once()
        assert reads.call_count == model.base.depth
        shared = reads.call_args.args[5]
        assert all(call.args[5] is shared for call in reads.call_args_list)
        for prefix in (1, 2, 3, 8):
            pieces = [sparse.forward(model, tokens[:, :prefix], cache=(), trace=True)]
            for t in range(prefix, tokens.shape[1]):
                pieces.append(sparse.forward(model, tokens[:, t:t + 1], cache=pieces[-1]['cache'], trace=True))
            train.verify_tree(pieces[-1]['cache'].tokens, tokens)
            for key, axis in (('logits', 1), ('routes', 2), ('weights', 2)):
                torch.testing.assert_close(torch.cat([part[key] for part in pieces], dim=axis), full[key],
                                           atol=2e-6, rtol=2e-5)
        changed = tokens.clone()
        changed[:, 4:] = (changed[:, 4:] + 3) % model.base.vocab
        future = model(changed)
    torch.testing.assert_close(future['logits'][:, :4], full['logits'][:, :4], atol=2e-6, rtol=2e-5)
    counts = full['dispatch_counts']
    assert counts.shape == (model.base.depth, 1, model.base.experts)
    assert counts.sum(-1).eq(2 * tokens.numel()).all()
    embeddings = model.base.tok_emb(tokens)
    p, mass, cue = precision_match(embeddings, 0, rule, adjust)
    for t in range(tokens.shape[1]):
        with patch.object(torch, 'bmm', wraps=torch.bmm) as product:
            actual = precision_match(embeddings[:, :t + 1], t, rule, adjust)
        product.assert_called_once()
        assert product.call_args.args[0].shape[1] == min(4, t + 1)
        expected = p[:, t:t + 1, :t + 1], mass[:, t:t + 1], cue[:, t:t + 1]
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('rule', PRECISION_GATES)
def test_model_backward_reaches_shared_adjuster(rule):
    cfg = config(rule)
    model = train.build_model(base_model(), cfg)
    with torch.no_grad():
        for gate in model.adapters:
            gate.bias.fill_(.3)
            gate.weight[:, -1].fill_(.2)
    loss = F.cross_entropy(model(X)['logits'].flatten(0, 1), X.roll(-1, 1).flatten())
    loss.backward()
    assert model.base.tok_emb.weight.grad.count_nonzero()
    assert all(gate.bias.grad.count_nonzero() for gate in model.adapters)
    adjust = model.adapters[0].adjust
    assert adjust.bias.grad.isfinite().all() and adjust.bias.grad.count_nonzero()
    assert adjust.weight.grad.isfinite().all()
    assert bool(adjust.weight.grad.count_nonzero()) == (rule != 'prec_global')
