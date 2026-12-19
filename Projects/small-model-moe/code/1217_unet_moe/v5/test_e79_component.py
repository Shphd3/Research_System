from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e32_sparse as sparse
from test_e76_focus import TOKENS, config, one_thread, pair


def component_config(part, gate):
    cfg = config(gate)
    cfg['focus']['part'] = part
    return cfg


def test_only_fixed_and_shared_single_components_are_valid():
    for part in ('q', 'k', 'v'):
        for gate in ('fixed', 'shared'):
            train.validate_config(component_config(part, gate))
        for gate in ('learn', 'learn_z', 'random', 'query'):
            cfg = component_config(part, gate)
            if gate == 'query':
                cfg['focus'].update(teacher='ce', gain=1)
            with pytest.raises(AssertionError):
                train.validate_config(cfg)
    for part in ('qk', '', None, True):
        with pytest.raises(AssertionError):
            train.validate_config(component_config(part, 'fixed'))
    for extra in (dict(gain=1), dict(teacher='ce'), dict(extra=1)):
        cfg = component_config('q', 'fixed')
        cfg['focus'].update(extra)
        with pytest.raises(AssertionError):
            train.validate_config(cfg)


@pytest.mark.parametrize('part', ('q', 'k', 'v'))
@pytest.mark.parametrize('gate', ('shared', 'fixed'))
def test_initial_parity_budget_and_optimizer(part, gate):
    cfg = component_config(part, gate)
    baseline, model = pair(cfg)
    focus = model.adapters[4].focus
    weight = focus.projection.weight
    assert dict(focus.named_parameters()).keys() == {'projection.weight'}
    assert set(focus.state_dict()) == {'projection.weight', 'w', 'u', 'v', 'b'}
    assert not torch.count_nonzero(weight)
    for bf16 in (False, True):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            train.verify_tree(model(TOKENS), baseline(TOKENS))
    arch = dict(dim=8, heads=4, hidden=12, depth=6, vocab=13, experts=4)
    budget = train.parameter_budget(model)
    base_budget = train.parameter_budget(baseline)
    assert budget == report.parameter_counts(arch, cfg['mode'], reuse_gate='soft_detach', focus=cfg['focus'])
    assert budget['base_total'] == base_budget['base_total']
    assert all(budget[key] - base_budget[key] == 32 for key in budget.keys() - {'base_total'})
    settings = train.focus_settings(cfg, dim=8, heads=4)
    assert settings['part'] == part and settings['output_rows'] == [6, 8]
    assert settings['projection_out_features'] == 4 and settings['parameters_per_branch'] == 16
    assert settings['active_parameters'] == settings['trainable_parameters'] == 32
    assert settings['fixed_coefficients'] == {name: value.tolist() for name, value in focus.named_buffers()}
    assert settings['optimizer_steps'] == 2 and settings['adapter_lr'] == cfg['adapter_lr']
    assert 'D-to-2*head_dim' in train.selected_ffn_budget(cfg)
    base_opt = torch.optim.AdamW([dict(params=list(model.base.parameters()), lr=torch.tensor(cfg['lr']))],
                                 foreach=False)
    train.set_projection_rates(model.base, base_opt, cfg)
    adapter_opt = train.adapter_optimizer(model, cfg['adapter_lr'])
    owners = [group for group in adapter_opt.param_groups if any(p is weight for p in group['params'])]
    owner, = owners
    assert owner['layer'] == 4 and owner['lr'] == cfg['adapter_lr']
    assert all(p is not weight for group in base_opt.param_groups for p in group['params'])
    clocks = [0] * model.base.depth
    keep = torch.ones_like(TOKENS, dtype=torch.bool)
    y = TOKENS.roll(-1, 1)
    for step in (1, 2):
        previous = weight.detach().clone()
        train.update(model, base_opt, adapter_opt, TOKENS, y, keep, step, cfg, clocks)
        grads = weight.grad.chunk(2)
        assert all(torch.count_nonzero(grad) for grad in grads)
        assert all(torch.count_nonzero(delta) for delta in (weight.detach() - previous).chunk(2))
        assert torch.equal(*grads) == (gate == 'shared')
        assert torch.equal(*weight.detach().chunk(2)) == (gate == 'shared')
        assert clocks == [step] * model.base.depth
        train.clock(adapter_opt, owner['params'], step)


@torch.no_grad()
@pytest.mark.parametrize('part', ('q', 'k', 'v'))
@pytest.mark.parametrize('gate', ('shared', 'fixed'))
@pytest.mark.parametrize('bf16', (False, True))
def test_nonzero_correction_matches_selected_head_algebra(part, gate, bf16):
    baseline, model = pair(component_config(part, gate))
    layer = model.base.layers[4]
    weight = model.adapters[4].focus.projection.weight
    weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .05)
    sdpa, soft_read = F.scaled_dot_product_attention, sparse.soft_read

    def capture(active):
        inputs, reads = [], []

        def record(q, k, v, **kwargs):
            inputs.append((q, k, v))
            return sdpa(q, k, v, **kwargs)

        def read(attention, values, *args, **kwargs):
            reads.append(values)
            return soft_read(attention, values, *args, **kwargs)

        with (patch.object(sparse.F, 'scaled_dot_product_attention', record),
              patch.object(sparse, 'soft_read', read)):
            active(TOKENS)
        assert len(inputs) == len(reads) == active.base.depth
        assert all(v is used for (_, _, v), used in zip(inputs, reads, strict=True))
        return inputs

    normalized = []
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        before = capture(baseline)
        with layer.norm1.register_forward_hook(lambda _m, _x, output: normalized.append(output)):
            after = capture(model)
        z, = normalized
        _, mass, _ = sparse.soft_match(model.base.tok_emb(TOKENS), 0, 'soft_detach')
        g = ((2. * (2. * mass - 1.)).sigmoid() if gate == 'fixed' else torch.full_like(mass, .5))
        g = g.unsqueeze(-1)
        first, second = F.linear(z, weight).chunk(2, dim=-1)
        raw = getattr(layer.attn, f'{part}_proj')(z)
        delta = .125 * ((1. - g) * first + g * second)
        expected = raw.clone()
        expected[..., 6:8] = (raw[..., 6:8] + delta).to(raw.dtype)
        expected = sparse.heads(layer, expected)
        if part != 'v':
            expected = sparse._apply_rotary(expected, model.base._rope_cos[:TOKENS.shape[1]],
                                            model.base._rope_sin[:TOKENS.shape[1]])
    train.verify_tree(after[:4], before[:4])
    slot = 'qkv'.index(part)
    for i, (actual, native) in enumerate(zip(after[4], before[4], strict=True)):
        assert actual.dtype == native.dtype == (torch.bfloat16 if bf16 else torch.float32)
        if i == slot:
            train.verify_tree(actual, expected)
            train.verify_tree(actual[:, :3], native[:, :3])
            assert torch.count_nonzero(actual[:, 3] - native[:, 3])
        else:
            train.verify_tree(actual, native)


@torch.no_grad()
@pytest.mark.parametrize('part', ('q', 'k', 'v'))
@pytest.mark.parametrize('gate', ('shared', 'fixed'))
def test_nonzero_correction_is_causal_and_cache_equivalent(part, gate):
    _, model = pair(component_config(part, gate))
    model.eval()
    weight = model.adapters[4].focus.projection.weight
    weight.copy_(torch.arange(weight.numel()).reshape_as(weight) * .04)
    full = sparse.forward(model, TOKENS, cache=())
    changed = TOKENS.clone()
    changed[:, 3:] = (changed[:, 3:] + 2) % model.base.vocab
    torch.testing.assert_close(sparse.forward(model, changed)['logits'][:, :3], full['logits'][:, :3])
    part_out = sparse.forward(model, TOKENS[:, :2], cache=())
    outputs = [part_out['logits']]
    for i in range(2, TOKENS.shape[1]):
        old = part_out['cache']
        previous = tuple(tuple(value.clone() for value in layer) for layer in old.layers)
        part_out = sparse.forward(model, TOKENS[:, i:i + 1], cache=old)
        outputs.append(part_out['logits'])
        assert type(old) is type(part_out['cache']) is sparse.HistoryCache
        train.verify_tree(old.layers, previous)
        for layer, saved in zip(part_out['cache'].layers, previous, strict=True):
            train.verify_tree(tuple(value[..., :-1, :] for value in layer), saved)
    torch.testing.assert_close(torch.cat(outputs, dim=1), full['logits'], atol=2e-6, rtol=2e-5)
    for actual, expected in zip(part_out['cache'].layers, full['cache'].layers, strict=True):
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference, atol=2e-6, rtol=2e-5)
