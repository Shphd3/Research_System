from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
import e76_focus as focus
from per_layer import PerLayer


TOKENS = torch.tensor([[1, 2, 1, 2, 1, 3], [4, 1, 4, 1, 4, 2]])


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def config(gate='learn'):
    return dict(lm='e70a2', corpus='dclm_e2e', train_start=train.E2E_RANGES['e2e_train'][0],
                test_start=train.E2E_RANGES['e2e_dev'][0], test_rows=1, batch=16, mix=1, review=1,
                eval_steps=[0, 1, 2], mode='continuous', seed=76, lr=.003, adapter_lr=.003,
                spread=.25, offset=-.25, public=.55, cut=.95, stride=4, reuse_gate='soft_detach',
                ffn_execution='selected', v_scale=.5, focus=dict(layer=4, head=3, gate=gate, scale=.125))


def pair(cfg):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(76)
        base = PerLayer(vocab=13, dim=8, heads=4, span=8, experts=4, hidden=12,
                        depth=6, balance='aux', rotary=True)
    baseline_cfg = {key: value for key, value in cfg.items() if key != 'focus'}
    baseline = train.build_model(deepcopy(base), baseline_cfg)
    rng = torch.get_rng_state().clone()
    model = train.build_model(base, cfg)
    assert torch.equal(torch.get_rng_state(), rng)
    return baseline, model


def test_focus_config_scope():
    cfg = config()
    for lm in train.E70_SEEDS:
        train.validate_config(dict(cfg, lm=lm))
    train.validate_config({key: value for key, value in cfg.items() if key != 'focus'})
    for patch in (dict(layer=True), dict(layer=6), dict(head=-1), dict(head=4), dict(head=1.),
                  dict(gate=None), dict(gate='other'), dict(scale=True), dict(scale=0.), dict(scale=1.1),
                  dict(scale=float('nan')), dict(scale=float('inf')), dict(extra=1)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, focus=dict(cfg['focus'], **patch)))
    for patch in (dict(lm='legacy'), dict(mode='split'), dict(reuse_gate='soft_plain'),
                  dict(ffn_execution=None), dict(v_scale=1.), dict(qk_scale=.5),
                  dict(head_write={}), dict(ffn_velocity='fresh'), dict(gate_signal='constant'),
                  dict(mix_credit='first_tail', mix_extra=1.), dict(batch=8), dict(eval_steps=[0, 2])):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **patch))
    with pytest.raises(AssertionError):
        train.validate_config({key: value for key, value in cfg.items() if key != 'v_scale'})


@pytest.mark.parametrize('rule, names, extra_gate', [
    ('shared', (), 0), ('random', (), 0), ('fixed', (), 0),
    ('learn_z', ('w', 'b'), 9), ('learn', ('w', 'u', 'v', 'b'), 11),
])
def test_gate_rules_initial_parity_and_budget(rule, names, extra_gate):
    cfg = config(rule)
    train.validate_config(cfg)
    baseline, model = pair(cfg)
    adapter = model.adapters[4].focus
    native = baseline.state_dict()
    actual = model.state_dict()
    train.verify_tree({key: actual[key] for key in native}, dict(native))
    assert {name for name, _ in adapter.named_parameters()} == {'projection.weight', *names}
    assert dict(adapter.named_buffers()).keys() == {'w', 'u', 'v', 'b'} - set(names)
    z = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8) / 8.
    mass = torch.tensor([[0., .2, .8]])
    cue = torch.tensor([[.1, .3, .4]])
    rng = torch.Generator(device='cpu').manual_seed(71219)
    w0 = torch.randn(8, generator=rng) / (8 ** .5)
    z_score = z @ w0
    match_score = 2. * (2. * mass - 1.)
    expected = {'shared': torch.zeros_like(mass), 'random': z_score, 'fixed': match_score,
                'learn_z': z_score, 'learn': z_score + match_score}[rule].sigmoid()
    torch.testing.assert_close(focus.gate_probability(z, mass, cue, adapter.w, adapter.u, adapter.v, adapter.b), expected)
    for bf16 in (False, True):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(model(TOKENS), baseline(TOKENS))
    baseline_budget = train.parameter_budget(baseline)
    budget = train.parameter_budget(model)
    arch = dict(dim=8, hidden=12, experts=4, depth=6, vocab=13, heads=4)
    assert budget == report.parameter_counts(arch, 'continuous', reuse_gate='soft_detach', focus=cfg['focus'])
    assert budget['base_total'] == baseline_budget['base_total']
    for key in budget.keys() - {'base_total'}:
        assert budget[key] - baseline_budget[key] == 64 + extra_gate
    settings = train.focus_settings(cfg, dim=8, heads=4)
    assert settings['trainable_parameters'] == settings['active_parameters'] == 64 + extra_gate
    assert settings['parameters_per_branch'] == 32 and settings['fixed_coefficient_elements'] == 11 - extra_gate
    assert settings['trainable_coefficients'] == list(names) and settings['optimizer_steps'] == 2
    assert settings['fixed_coefficients'] == {name: value.tolist() for name, value in adapter.named_buffers()}


@pytest.mark.parametrize('rule', ('learn_z', 'learn'))
def test_two_optimizer_updates_and_roundtrip(rule, tmp_path):
    cfg = config(rule)
    _, model = pair(cfg)
    base_opt = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'], foreach=False)
    adapter_opt = train.adapter_optimizer(model, cfg['adapter_lr'])
    adapter = model.adapters[4].focus
    coeffs = [param for name, param in adapter.named_parameters() if name != 'projection.weight']
    steps = [0] * model.base.depth
    y = TOKENS.roll(-1, 1)
    keep = torch.ones_like(TOKENS, dtype=torch.bool)
    for step in (1, 2):
        before = adapter.projection.weight.detach().clone()
        gate_before = [param.detach().clone() for param in coeffs]
        train.update(model, base_opt, adapter_opt, TOKENS, y, keep, step, cfg, steps)
        for delta in (adapter.projection.weight - before).chunk(4):
            assert torch.count_nonzero(delta)
        for param, previous in zip(coeffs, gate_before, strict=True):
            assert param.grad is not None
            assert bool(torch.count_nonzero(param.grad)) == (step == 2)
            assert torch.equal(previous, param) == (step == 1)
        assert steps == [step] * model.base.depth
        assert torch.count_nonzero(model.adapters[4].weight.grad)
        assert torch.count_nonzero(model.base.layers[4].router.weight.grad)
        train.clock(adapter_opt, model.adapter_parameters(4), step)
    path = tmp_path / 'focus.pt'
    torch.save(dict(model=model.state_dict(), adapter=adapter_opt.state_dict()), path)
    saved = torch.load(path, weights_only=True)
    _, restored = pair(cfg)
    restored.load_state_dict(saved['model'], strict=True)
    restored_opt = train.adapter_optimizer(restored, cfg['adapter_lr'])
    restored_opt.load_state_dict(saved['adapter'])
    train.verify_tree(restored_opt.state_dict(), adapter_opt.state_dict())
    train.clock(restored_opt, restored.adapter_parameters(4), 2)
    with torch.no_grad():
        train.verify_tree(restored(TOKENS), model(TOKENS))


def test_nonzero_correction_changes_only_selected_sdpa_head():
    cfg = config()
    baseline, model = pair(cfg)
    with torch.no_grad():
        weight = model.adapters[4].focus.projection.weight
        weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .02)

    def capture(active):
        calls = []
        sdpa = F.scaled_dot_product_attention

        def record(q, k, v, **kwargs):
            calls.append((q, k, v))
            return sdpa(q, k, v, **kwargs)

        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16), patch.object(
            sparse.F, 'scaled_dot_product_attention', side_effect=record
        ):
            active(TOKENS)
        assert len(calls) == active.base.depth
        return calls

    before, after = capture(baseline), capture(model)
    target = cfg['focus']['layer']
    head = cfg['focus']['head']
    train.verify_tree(after[:target], before[:target])
    train.verify_tree(after[target][2], before[target][2])
    for actual, expected in zip(after[target][:2], before[target][:2], strict=True):
        assert actual.dtype == expected.dtype == torch.bfloat16
        train.verify_tree(actual[:, :head], expected[:, :head])
        train.verify_tree(actual[:, head + 1:], expected[:, head + 1:])
        assert torch.count_nonzero(actual[:, head] - expected[:, head])


@torch.no_grad()
def test_nonzero_correction_is_prefix_causal_and_cache_equivalent():
    _, model = pair(config())
    model.eval()
    weight = model.adapters[4].focus.projection.weight
    weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .04)
    full = sparse.forward(model, TOKENS, cache=())
    changed = TOKENS.clone()
    changed[:, 3:] = (changed[:, 3:] + 2) % model.base.vocab
    future = sparse.forward(model, changed)
    torch.testing.assert_close(full['logits'][:, :3], future['logits'][:, :3])
    part = sparse.forward(model, TOKENS[:, :2], cache=())
    outputs = [part['logits']]
    for position in range(2, TOKENS.shape[1]):
        old = part['cache']
        part = sparse.forward(model, TOKENS[:, position:position + 1], cache=old)
        outputs.append(part['logits'])
        assert type(part['cache']) is type(old) is sparse.HistoryCache
        for (key, value), (old_key, old_value) in zip(part['cache'].layers, old.layers, strict=True):
            train.verify_tree((key[..., :-1, :], value[..., :-1, :]), (old_key, old_value))
    torch.testing.assert_close(torch.cat(outputs, dim=1), full['logits'], atol=2e-6, rtol=2e-5)
    for cached, expected in zip(part['cache'].layers, full['cache'].layers, strict=True):
        for actual, reference in zip(cached, expected, strict=True):
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
