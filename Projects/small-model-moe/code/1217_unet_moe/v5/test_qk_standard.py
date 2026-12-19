from copy import deepcopy
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import qk_run as qr
import qk_standard as standard
from qk_report import ENTROPY
from per_layer import PerLayer

ARM = dict(label='fixture', balance='aux', d=8, h=2, depth=2, hidden=12,
           experts=4, warm=.003, main=.001, q=.5, v=2.)


def tokens():
    return torch.randint(95, (2, 45), generator=torch.Generator().manual_seed(6))


def test_native_forward_and_only_visible_tokens_reach_the_model():
    model = standard.make_model(ARM, 13, 'cpu')
    assert type(model) is PerLayer
    x = tokens()
    y = torch.tensor([0, 15])
    calls = []

    def record(_model, args, kwargs):
        calls.append((args, kwargs))

    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        loss, aux, total, loads = standard.objective(model, x, y, False)
        changed = standard.objective(model, x, y.flip(0), False)
    finally:
        hook.remove()
    assert len(calls) == 2
    for args, kwargs in calls:
        assert len(args) == 1 and args[0] is x and kwargs == {'last': True}
    native = model(x, last=True)
    torch.testing.assert_close(loss, F.cross_entropy(native['logits'][:, 55:71], y))
    torch.testing.assert_close(total, loss + .01 * native['aux'])
    torch.testing.assert_close((aux, loads), (native['aux'], native['loads']))
    torch.testing.assert_close(changed[1], aux, rtol=0, atol=0)
    torch.testing.assert_close(changed[3], loads, rtol=0, atol=0)
    with pytest.raises(AssertionError):
        standard.evaluate(model, x, torch.zeros(len(x), dtype=torch.long))


def test_default_and_explicit_raw_match_the_original_per_layer():
    config = dict(data='v5q1r', worlds=[1], seed_offset=0, graph=False, bf16=False,
                  arms=[ARM, dict(ARM, label='explicit_raw', layout='raw')])
    standard.validate_config(config)
    native_options = dict(vocab=95, span=45, dim=8, heads=2, depth=2, experts=4, hidden=12,
                          balance='aux', topk=2, lexical=False, rotary=False, first_window=None,
                          match='gg', route='flat')
    torch.manual_seed(13)
    native = PerLayer(**native_options)
    x = tokens()
    for arm in config['arms']:
        model = standard.make_model(arm, 13, 'cpu')
        assert type(model) is PerLayer and model.layout == 'raw'
        assert standard.warm_cache_key(arm) == standard.warm_cache_key(ARM)
        standard.assert_state_equal(model.state_dict(), native.state_dict())
        torch.testing.assert_close(model(x, last=True, trace=True), native(x, last=True, trace=True),
                                   atol=0, rtol=0)
        assert standard.budget(model)['transformer_positions_per_example'] == 45


def test_attention_diagnostic_uses_full_absolute_prefix_without_renormalizing():
    model = standard.make_model(ARM, 16, 'cpu').eval()
    x = tokens()
    with torch.no_grad():
        trace = model(x, last=True, trace=True)
        layer = model.layers[-1]
        q = layer.attn.q_proj(layer.norm1(trace['q_input']))
        k = layer.attn.k_proj(layer.norm1(trace['k_input']))
        logits, candidate = standard.evaluate(model, x)
    torch.testing.assert_close(logits, trace['logits'][:, 55:71], rtol=0, atol=0)
    reference = torch.empty_like(candidate)
    for i in range(len(x)):
        per_head = []
        for h in range(model.heads):
            dimensions = slice(h * model.head_dim, (h + 1) * model.head_dim)
            scores = (q[i, -1, dimensions] * k[i, :, dimensions]).sum(-1) / math.sqrt(model.head_dim)
            per_head.append(scores.softmax(0)[[7, 15, 23, 31]])
        reference[i] = torch.stack(per_head).mean(0)
    torch.testing.assert_close(candidate, reference)
    assert candidate.shape == (2, 4) and (candidate.sum(1) < 1.).all()


def test_score_group_reads_standard_cpu_model_without_group_metadata():
    model = standard.make_model(ARM, 17, 'cpu').eval()
    assert type(model) is PerLayer and model.mode == 'standard'
    x = tokens()
    clean = np.array([0, 15], dtype=np.uint8)
    pos = np.array([1, 3], dtype=np.uint8)
    metrics, raw = qr.score_group(model, x, clean, pos, None, None, evaluate_fn=standard.evaluate)

    logits, weights = standard.evaluate(model, x)
    pred = logits.argmax(1).numpy()
    attn_pred = weights.argmax(1).numpy()
    hit = attn_pred == pos
    mass = weights.double().numpy()[np.arange(len(x)), pos]
    logp = logits.double().log_softmax(1).numpy()
    nll = -.9 * logp[np.arange(len(x)), clean] - .1 * logp.mean(1)
    np.testing.assert_array_equal(raw['pred'], pred)
    np.testing.assert_array_equal(raw['attn_pred'], attn_pred)
    np.testing.assert_array_equal(raw['attn_hit'], hit)
    np.testing.assert_allclose(raw['attn_mass'], mass, rtol=0, atol=0)
    np.testing.assert_allclose(raw['nll'], nll, rtol=0, atol=1e-12)
    assert metrics == pytest.approx(dict(n=len(x), accuracy=(pred == clean).mean(),
                                         attn_acc=hit.mean(), attn_mass=mass.mean(),
                                         nll=nll.mean(), risk=nll.mean() - ENTROPY))

    def evaluate_without_group(actual, prefix, group):
        assert actual is model and prefix is x and group is None
        return standard.evaluate(actual, prefix, group)

    with_metadata, raw_with_metadata = qr.score_group(
        model, x, clean, pos, torch.tensor([1, 2]), torch.tensor([3, 1]),
        evaluate_fn=evaluate_without_group,
    )
    assert with_metadata == metrics
    for key, values in raw.items():
        np.testing.assert_array_equal(raw_with_metadata[key], values)


def test_all_three_schedule_boundaries_and_budget():
    assert standard.learning_rate(1, ARM) == pytest.approx(.003 / 24)
    assert standard.learning_rate(24, ARM) == pytest.approx(.003)
    assert standard.learning_rate(25, ARM) < standard.learning_rate(24, ARM)
    assert standard.learning_rate(384, ARM) == pytest.approx(.35 * .003)
    assert all(standard.learning_rate(step, ARM) == .001 for step in (385, 768, 769, 896))
    model = standard.make_model(ARM, 7, 'cpu')
    cost = standard.budget(model)
    assert cost['supervised_targets_per_example'] == 1
    assert cost['output_projection_mac'] == 95 * ARM['d']
    assert cost['effective_parameters'] == sum(p.numel() for p in model.parameters())
    assert cost['attention_causal_mac'] == ARM['depth'] * ARM['d'] * 45 * 46
    assert cost['dense_full_attention_mac_per_example'] > cost['forward_mac_per_example']
    assert cost['forward_mac_per_example'] > cost['theoretical_top2_mac_per_example']
    assert cost['experts_executed_per_position'] == 4 and cost['experts_selected_per_position'] == 2


def test_exact_optimizer_state_comparison_after_cpu_reload(tmp_path):
    model = standard.make_model(ARM, 23, 'cpu')
    optimizer = standard.make_optimizer(model, ARM, warm=False)
    standard.iteration(model, optimizer, tokens(), torch.tensor([1, 2]), torch.tensor(.001), False)
    original = optimizer.state_dict()
    path = tmp_path / 'adamw.pt'
    torch.save(original, path)
    restored = standard.make_optimizer(standard.make_model(ARM, 23, 'cpu'), ARM, warm=False)
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    standard.assert_state_equal(restored.state_dict(), original, 'optimizer')

    for key, replacement in [('name', 'changed'), ('capturable', 0), ('betas', [.9, .95]),
                             ('eps', 1e-7), ('foreach', False)]:
        changed = deepcopy(original)
        changed['param_groups'][0][key] = replacement
        with pytest.raises(AssertionError, match=key):
            standard.assert_state_equal(changed, original, 'optimizer')

    for change in (lambda tensor: tensor + 1, lambda tensor: tensor.double(),
                   lambda tensor: tensor.unsqueeze(0), lambda tensor: tensor.to('meta')):
        changed = deepcopy(original)
        moment = next(iter(changed['state'].values()))
        moment['exp_avg'] = change(moment['exp_avg'])
        with pytest.raises(AssertionError, match='exp_avg'):
            standard.assert_state_equal(changed, original, 'optimizer')

    changed = deepcopy(original)
    del changed['param_groups'][0]['name']
    with pytest.raises(AssertionError, match='dictionary keys differ'):
        standard.assert_state_equal(changed, original, 'optimizer')
    changed = deepcopy(original)
    changed['param_groups'].pop()
    with pytest.raises(AssertionError, match='param_groups'):
        standard.assert_state_equal(changed, original, 'optimizer')


@pytest.mark.parametrize('balance', ['raw', 'aux', 'bal'])
def test_parameter_groups_reset_and_balance_policy(balance):
    arm = dict(ARM, balance=balance)
    model = standard.make_model(arm, 23, 'cpu')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(standard, 'BALANCE_COEF', standard.BALANCE_COEF.copy())
        optimizer = standard.make_optimizer(model, arm, warm=True)
        x, y = tokens(), torch.tensor([1, 2])
        diagnostic = standard.iteration(model, optimizer, x, y, torch.tensor(.003), False)
    ce, aux, total = diagnostic[:3]
    torch.testing.assert_close(total, ce + (.01 if balance == 'aux' else 0.) * aux)
    for group in optimizer.param_groups:
        assert group['scale'] == 1.
    if balance == 'bal':
        loads = diagnostic[4:].reshape(model.depth, model.experts)
        shift = .001 * torch.sign(1. / model.experts - loads)
        torch.testing.assert_close(model.balance_bias, shift - shift.mean(-1, keepdim=True))
    else:
        assert 'balance_bias' not in model.state_dict()
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    replacement = standard.make_optimizer(model, arm, warm=False)
    assert optimizer.state and not replacement.state
    torch.testing.assert_close(model.state_dict(), state, atol=0, rtol=0)
    owner = {id(p): name for name, members in model.groups().items() for p in members}
    for group in replacement.param_groups:
        assert group['scale'] == {'qk': arm['q'], 'vo': arm['v']}.get(group['name'], 1.)
        for parameter in group['params']:
            assert group['name'] == owner[id(parameter)]
            assert group['weight_decay'] == (.01 if parameter.ndim >= 2 else 0.)
