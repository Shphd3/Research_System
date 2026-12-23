from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import e164_evidence as ev
from per_layer import _MoELayer
from test_e145_stage import CFG as PARENT_CFG, RATE, X, Y, exact, make_model, prime_parent


ARCH = dict(PARENT_CFG['arch'], dim=64, heads=4)
CFG = dict(PARENT_CFG, arch=ARCH)
read, base, e99, engine, u = ev.read, ev.base, ev.e99, ev.engine, ev.u


def evaluate(model, bf16):
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        out = model(X, trace=True)
        loss = F.cross_entropy(out['logits'].float().flatten(0, 1), Y.flatten()) + .01 * out['aux']
    loss.backward()
    return out


@pytest.mark.parametrize('mode', ev.MODES)
def test_initial_bf16_identity_and_gradient_layout(mode):
    torch.manual_seed(164)
    model, opt = make_model(CFG)
    reference, ref_opt = deepcopy((model, opt))
    ref_gates = read.attach(reference, ref_opt, read.options(mode='output'))
    gates = ev.attach(model, opt, ev.options(mode=mode))
    assert len(gates) == 6
    assert list(map(id, gates)) == list(map(id, opt.param_groups[-1]['params']))
    assert list(map(id, gates)) == list(map(id, model.groups()['router'][-6:]))
    for i, gate in enumerate(gates):
        wider = i in (4, 5)
        assert (model.layers[i].forward.__func__ is _MoELayer.forward) == (not wider)
        assert gate.shape == (4, 65 + (16 * ARCH['hidden'] // (4 if mode == 'shared' else 1) if wider else 0))
        exact(gate, torch.zeros_like(gate))
    e99.exact_tree(evaluate(model, True), evaluate(reference, True))
    for name, param in model.named_parameters():
        if not name.endswith('e149_gate'):
            exact(param.grad, reference.get_parameter(name).grad)
    for i, (gate, ref_gate) in enumerate(zip(gates, ref_gates, strict=True)):
        exact(gate.grad[:, :65], ref_gate.grad)
        if i >= 4:
            assert bool(gate.grad[:, 65:].count_nonzero()) == (mode != 'zero')
    if mode == 'zero':
        with torch.no_grad():
            for gate in gates[4:]:
                gate[:, 65:].fill_(.3)
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        e99.exact_tree(evaluate(model, True), evaluate(reference, True))
        for name, param in model.named_parameters():
            if not name.endswith('e149_gate'):
                exact(param.grad, reference.get_parameter(name).grad)
        for gate, ref_gate in zip(gates[4:], ref_gates[4:], strict=True):
            exact(gate.grad[:, :65], ref_gate.grad)
            assert not gate.grad[:, 65:].count_nonzero()


def test_production_compression_keeps_contiguous_channels_within_heads():
    markers = torch.zeros(1, 2, 256, dtype=torch.float64)
    markers[0, 0, [0, 15, 16, 64, 255]] = markers.new_tensor([4., 8., 16., 20., 28.])
    markers[0, 1, 128] = 24.
    expected = torch.zeros(1, 2, 16, dtype=markers.dtype)
    expected[0, 0, [0, 1, 4, 15]] = markers.new_tensor([3., 4., 5., 7.])
    expected[0, 1, 8] = 6.
    exact(ev.compress(markers), expected)


def test_production_compression_and_residual_sources():
    z = torch.arange(512, dtype=torch.float64).reshape(1, 2, 256) / 50
    v = z.flip(-1) / 3
    exact(ev.compress(z), z.unfold(-1, 16, 16).sum(dim=-1) / 4)
    for mode, source in [('residual', z - v), ('local', v), ('read', z), ('shared', z - v), ('zero', z - v)]:
        normalized = source / (source.square().mean(-1, keepdim=True) + 1.e-5).sqrt()
        expected = normalized.unfold(-1, 16, 16).sum(dim=-1) / 4
        torch.testing.assert_close(ev.evidence_features(z, z, v, mode), expected, atol=1.e-14, rtol=1.e-14)


def test_shared_matches_equal_private_blocks_and_detach_preserves_block_gradient():
    rng = torch.Generator().manual_seed(1641)
    z, v = (torch.randn(2, 3, 64, generator=rng, dtype=torch.float64, requires_grad=True) for _ in range(2))
    pre = torch.randn(4, 6, 8, generator=rng, dtype=torch.float64)
    shared = torch.randn(1, 16, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    blocks = shared.detach().repeat(4, 1, 1).requires_grad_()
    features = ev.evidence_features(z, z, v, 'residual')
    frozen = ev.evidence_features(z, z, v, 'detached')
    private = ev.add_evidence(pre, features, blocks, 'residual')
    common = ev.add_evidence(pre, features, shared, 'shared')
    detached = ev.add_evidence(pre, frozen, blocks, 'detached')
    torch.testing.assert_close(common, private, atol=1.e-13, rtol=1.e-13)
    exact(detached, private)
    dz, dv, db = torch.autograd.grad(private.square().sum(), (z, v, blocks))
    detached_grads = torch.autograd.grad(detached.square().sum(), (z, v, blocks), allow_unused=True)
    assert dz.count_nonzero() and dv.count_nonzero()
    assert detached_grads[:2] == (None, None)
    exact(detached_grads[2], db)
    ds, = torch.autograd.grad(common.square().sum(), shared)
    torch.testing.assert_close(ds, db.sum(0, keepdim=True), atol=2.e-12, rtol=1.e-13)


def test_merged_folds_into_w1_in_the_actual_layer():
    torch.manual_seed(1642)
    model, opt = make_model(CFG)
    model.double()
    reference, ref_opt = deepcopy((model, opt))
    gates = ev.attach(model, opt, ev.options(mode='merged'))
    ref_gates = read.attach(reference, ref_opt, read.options(mode='output'))
    layer, ref = model.layers[4], reference.layers[4]
    with torch.no_grad():
        gates[4].normal_(std=.03)
        ref_gates[4].copy_(gates[4][:, :65])
        blocks = gates[4][:, 65:].reshape(4, 16, ARCH['hidden'])
        compressor = torch.eye(16, dtype=torch.float64).repeat_interleave(4, dim=0) / 2
        ref.expert_w1.add_(compressor @ blocks)
        h = model.tok_emb(X)
        phase = (model._rope_cos[:X.shape[1]], model._rope_sin[:X.shape[1]])
        actual = layer(h, 2, rotary=phase)
        expected = ref(h, 2, None, rotary=phase)
    torch.testing.assert_close(actual[0], expected[0], atol=2.e-14, rtol=1.e-13)
    e99.exact_tree(actual[1:], expected[1:])


def test_residual_uses_gate_input_and_local_v_once_and_stays_causal(monkeypatch):
    torch.manual_seed(1643)
    model, opt = make_model(CFG)
    model.double()
    gates = ev.attach(model, opt, ev.options(part='early'))
    layer = model.layers[0]
    sdpa = F.scaled_dot_product_attention
    attention_calls, features, gate_calls, inputs_o, local_v = [], [], [], [], []
    original_features, original_gate = ev.evidence_features, read.read_correction

    def attention(q, k, v, **kwargs):
        assert kwargs['is_causal']
        result = sdpa(q, k, v, **kwargs)
        attention_calls.append(result.transpose(1, 2).flatten(-2))
        return result

    def feature(x, z, v, mode):
        features.append((z, v, mode))
        return original_features(x, z, v, mode)

    def gate(x, v, z, weight, **kwargs):
        value = original_gate(x, v, z, weight, **kwargs)
        gate_calls.append((z, value))
        return value

    monkeypatch.setattr(F, 'scaled_dot_product_attention', attention)
    monkeypatch.setattr(ev, 'evidence_features', feature)
    monkeypatch.setattr(read, 'read_correction', gate)
    changed = X.clone()
    changed[:, 2:] = 12
    with torch.no_grad(), ExitStack() as scope:
        for gate_params in gates[:2]:
            gate_params.normal_(std=.1)
        scope.callback(layer.attn.o_proj.register_forward_pre_hook(lambda _m, args: inputs_o.append(args[0])).remove)
        scope.callback(layer.attn.v_proj.register_forward_hook(lambda _m, _args, output: local_v.append(output)).remove)
        factual = model(X)['logits']
        alternate = model(changed)['logits']
    assert len(attention_calls) == 12 and len(features) == 4
    z, v, mode = features[0]
    assert mode == 'residual' and z is gate_calls[0][0] and v is local_v[0]
    exact(z, attention_calls[0])
    exact(inputs_o[0], gate_calls[0][1])
    assert not torch.equal(inputs_o[0], z)
    torch.testing.assert_close(factual[:, :2], alternate[:, :2], atol=1.e-13, rtol=1.e-13)


@pytest.mark.parametrize('mode,part', [('zero', 'late'), ('shared', 'early'), ('residual', 'all')])
def test_preflight_seal_and_strict_cpu_checkpoint(tmp_path, monkeypatch, mode, part):
    model, opt = make_model(CFG)
    group_ids = list(map(id, opt.param_groups))
    rng = engine.store_rng
    monkeypatch.setattr(engine, 'store_rng', lambda _device: rng('cpu'))
    monkeypatch.setattr(engine, 'snapshot', lambda state: state)
    monkeypatch.setattr(engine, 'make_model', make_model)
    monkeypatch.setattr(base, 'snapshot_code', lambda out: (out / 'src').mkdir() or {})
    policy = ev.options(mode=mode, part=part)
    path = tmp_path / 'final.pt'
    cfg = dict(CFG, e149_balance='aux')
    with ev.continuation_scope(policy, True):
        fork = base.options('e70a2', 430000, RATE, 'native', 1., 0, 'identity', 0., 'all', True)
        receipt = e99.fork_copy(model, opt, fork, X, None, None)
        assert receipt['exact_logits'] and receipt['exact_rng']
        assert receipt['gate_layers'] == list(range(6)) and receipt['evidence_layers'] == list(ev.PARTS[part])
        assert list(map(id, opt.param_groups[:-1])) == group_ids
        expected = len(ev.PARTS[part]) * 16 * ARCH['hidden'] * (1 if mode == 'shared' else 4)
        assert receipt['output_gate_parameters'] == 6 * 4 * 65
        assert receipt['evidence_parameters'] == expected
        active = {'zero': 0, 'shared': expected, 'residual': expected // 2}[mode]
        assert receipt['effective_evidence_parameters'] == active
        assert receipt['evidence_matmul_parameters'] == expected
        assert receipt['gate_parameters'] == receipt['output_gate_parameters'] + expected
        assert receipt['effective_gate_parameters'] == receipt['output_gate_parameters'] + active
        assert receipt['total_parameters'] == sum(p.numel() for p in model.parameters())
        # Populate synthetic Adam slots and clocks without running a continuation.
        prime_parent(model, opt)
        stop = base.schedule(base.START, True)[0]
        new = set(opt.param_groups[-1]['params'])
        for p, slot in opt.state.items():
            slot['step'].fill_(stop - base.START if p in new else stop)
        with base.training_scope(fork['e129']):
            e99.save_checkpoint(path, model, opt, cfg, fork, stop, None)
            audit = e99.audit_reload(path, u.sha(path), model, opt, X, None, fork, None, stop)
            assert audit['exact'] and audit['gate_optimizer_step'] == 8
        code = base.snapshot_code(tmp_path)
        u.seal(tmp_path, dict(kind='v5_e129_continue_pilot', settings=dict(fork=fork), code=code))
    manifest = u.read(tmp_path / 'manifest.json')
    assert manifest['kind'] == ev.KIND + '_pilot' and manifest['settings']['fork']['e145'] == policy
    assert {'e164_evidence.py', 'test_e164_evidence.py'} <= {Path(name).name for name in code}
    u.check_files(tmp_path, manifest['files'])
    restored, restored_opt, saved = ev.load_checkpoint(path, sha256=manifest['files']['final.pt'])
    e99.exact_tree(restored(X, trace=True), model(X, trace=True))
    e99.exact_tree(restored_opt.state_dict(), opt.state_dict())
    assert [i for i, layer in enumerate(restored.layers) if layer.forward.__func__ is not _MoELayer.forward] == list(ev.PARTS[part])
    key = saved['optimizer']['param_groups'][-1]['params'][-1]
    for field, value in [('step', torch.tensor(7.)), ('exp_avg', torch.zeros(1))]:
        bad = deepcopy(saved)
        bad['optimizer']['state'][key][field] = value
        damaged = tmp_path / 'damaged.pt'
        torch.save(bad, damaged)
        with pytest.raises(AssertionError):
            ev.load_checkpoint(damaged, sha256=u.sha(damaged))


def test_architecture_and_cli():
    with pytest.raises(ValueError, match='four heads'):
        ev.attach(*make_model(PARENT_CFG), ev.options())
    for mode in ev.MODES:
        args = ev.parse_args(['trial', '--mode', mode, '--part', 'all', '--pilot'])
        assert vars(args) == dict(tag='trial', mode=mode, part='all', parent='e70a2', stream_start=430000,
                                  lr=RATE, pilot=True)
    assert ev.parse_args(['trial']).part == 'late'
