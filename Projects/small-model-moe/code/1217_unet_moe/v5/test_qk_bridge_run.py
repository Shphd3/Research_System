from copy import deepcopy

import pytest
import torch

import qk_bridge_run as runner
import qk_data as data
import qk_prior as prior
import qk_standard as standard
from test_qk_bridge import fixture


ARM = dict(label='bridge', mode='route', site='query', channels='role', train_base=True,
           train_tables=False, prior='causal', rates=dict(base=.001, adapter=.01, gate=.002))
CONFIG = dict(worlds=[82402, 82404], warm_run='q4d', warm_label='rows08', prior_run='q6c', arms=[ARM])


@pytest.mark.parametrize('patch', [dict(mode='hard'), dict(site='last'), dict(prior='shuffle'),
                                   dict(train_base=1), dict(train_tables=True), dict(rates={'adapter': .01}),
                                   dict(rates=dict(ARM['rates'], gate=float('nan')))])
def test_config_rejects_invalid_arm(patch):
    runner.validate_config(CONFIG)
    with pytest.raises(AssertionError):
        runner.validate_config(dict(CONFIG, arms=[dict(ARM, **patch)]))


def test_direct_config_has_no_gate():
    arm = dict(ARM, mode='direct', train_base=False, rates={'adapter': .01})
    runner.validate_config(dict(CONFIG, arms=[arm]))
    with pytest.raises(AssertionError):
        runner.validate_config(dict(CONFIG, arms=[dict(arm, rates={'adapter': .01, 'gate': .001})]))


@pytest.mark.parametrize('mode', ['scalar', 'bilinear', 'groups2', 'groups4', 'random2', 'random4'])
def test_anonymous_recipe_and_optimizer_agree_on_gate_rates(mode):
    native, A, B, _ = fixture()
    learned = mode in ('groups2', 'groups4')
    rates = {'adapter': .01, 'tables': .001}
    if learned:
        rates['gate'] = .002
    arm = dict(ARM, mode=mode, channels='anonymous', train_base=False, train_tables=True, rates=rates)
    runner.validate_config(dict(CONFIG, arms=[arm]))
    model = runner.make_bridge(native, (A, B), arm, 19)
    optimizer = runner.make_optimizer(model, rates)
    assert {group['name'] for group in optimizer.param_groups} == rates.keys()
    assert {id(p) for group in optimizer.param_groups for p in group['params']} == {
        id(p) for p in model.parameters() if p.requires_grad}
    changed = dict(rates)
    if learned:
        del changed['gate']
    else:
        changed['gate'] = .002
    with pytest.raises(AssertionError):
        runner.validate_config(dict(CONFIG, arms=[dict(arm, rates=changed)]))
    with pytest.raises(AssertionError):
        runner.validate_config(dict(CONFIG, arms=[dict(arm, channels='role')]))


@pytest.mark.parametrize('mode', ['route', 'direct'])
def test_legacy_modes_reject_anonymous_channels(mode):
    with pytest.raises(AssertionError):
        runner.validate_config(dict(CONFIG, arms=[dict(ARM, mode=mode, channels='anonymous')]))


def test_find_prior_considers_only_sealed_world_and_width_candidates():
    class Archive:
        def __init__(self, files):
            self.files = files
            self.manifest = dict(files=files)

        def read(self, name):
            return dict(prior=dict(kind=self.files[name]))

    prefix = 'prior/w82402_d32_c32_'
    chosen = prefix + 'b'
    files = {prefix + 'a/config.json': 'random', chosen + '/config.json': 'causal',
             prefix + 'c/config.json': 'isomorphic', 'prior/w82401_d32_c32_a/config.json': 'causal',
             'prior/w82402_d64_c32_a/config.json': 'causal'}
    assert runner.find_prior(Archive(files), 82402) == (chosen, dict(prior=dict(kind='causal')))
    with pytest.raises(AssertionError):
        runner.find_prior(Archive(dict(files, **{prefix + 'd/config.json': 'causal'})), 82402)
    with pytest.raises(AssertionError):
        runner.find_prior(Archive(files), 82403)


def test_prior_coordinates_and_hashes_then_independent_row_permutations():
    _, A, B, _ = fixture()
    spec = dict(kind='causal', rate=.002, temperature=.2, coef=.8)
    cfg = dict(prior=spec, world=82402, seed=82404, d=32, c=32, version=1,
               prompt_sha256='prompts', stream_sha256='stream')
    hashes = dict(initial_sha256=prior.condition_hash(A, B), trained_sha256=prior.condition_hash(A + 1, B),
                  condition_init_sha256=prior.condition_hash(A, B - 1))
    saved = dict(config=cfg, model=dict(A=A + 1, B=B), condition=dict(A=A, B=B - 1),
                 step=data.WARM, targets=data.WARM * data.BATCH, **hashes)
    metrics = dict(prior=spec, version=1, step=data.WARM, auxiliary_targets=saved['targets'],
                   file_sha256='file', **hashes)
    args = dict(world=82402, seed=82404, stream='stream', prompt_sha='prompts', file_sha='file')
    tables = runner.verify_prior(saved, cfg, metrics, **args)
    torch.testing.assert_close(tables, (A, B - 1), atol=0, rtol=0)
    for key, value in (('seed', 3), ('stream', 'wrong'), ('prompt_sha', 'wrong'), ('file_sha', 'wrong')):
        with pytest.raises(AssertionError):
            runner.verify_prior(saved, cfg, metrics, **dict(args, **{key: value}))
    damaged = deepcopy(saved)
    damaged['condition']['A'][0, 0] += 1
    with pytest.raises(AssertionError):
        runner.verify_prior(damaged, cfg, metrics, **args)
    unchanged, no_permutation = runner.select_tables(tables, 'causal', args['seed'])
    assert unchanged is tables and no_permutation is None
    state = torch.random.get_rng_state().clone()
    shuffled, indices = runner.select_tables(tables, 'permuted', args['seed'])
    assert torch.equal(state, torch.random.get_rng_state())
    repeated, again = runner.select_tables(tables, 'permuted', args['seed'])
    assert indices == again and indices[0] != indices[1]
    torch.testing.assert_close(shuffled, repeated, atol=0, rtol=0)
    for original, changed, index in zip(tables, shuffled, indices, strict=True):
        assert sorted(index) == list(range(12))
        torch.testing.assert_close(changed, original[index], atol=0, rtol=0)
        torch.testing.assert_close(changed[torch.tensor(index).argsort()], original, atol=0, rtol=0)
    assert prior.condition_hash(*tables) == hashes['condition_init_sha256']


def test_postwarm_schedule_and_adamw_parameter_subsets():
    native, A, B, _ = fixture()
    model = runner.make_bridge(native, (A, B), ARM, 19)
    optimizer = runner.make_optimizer(model, ARM['rates'])
    assert (model.depth, model.experts) == (3, 4) and not optimizer.state
    assert optimizer.defaults['betas'] == (.9, .95) and optimizer.defaults['eps'] == 1e-8
    assert not optimizer.defaults['capturable'] and not optimizer.defaults['fused']
    seen = []
    for group in optimizer.param_groups:
        name = group['name']
        assert group['scale'] == ARM['rates'][name]
        assert group['lr'].item() == pytest.approx(ARM['rates'][name])
        for p in group['params']:
            seen.append(id(p))
            assert any(p is q for q in model.optimizer_groups()[name])
            assert group['weight_decay'] == (.1 if name == 'base' and p.ndim >= 2 else 0.)
    assert len(seen) == len(set(seen))
    assert set(seen) == {id(p) for p in model.parameters() if p.requires_grad}
    assert id(model.A) not in seen and id(model.B) not in seen
    x = torch.arange(data.STEPS)
    main_x, main_y, rates = runner.main_segment(x, x + 1000)
    torch.testing.assert_close(main_x, torch.arange(384, 896), atol=0, rtol=0)
    torch.testing.assert_close(main_y, main_x + 1000, atol=0, rtol=0)
    assert rates == [1.] * 512


@pytest.mark.parametrize('bf16', [False, True])
def test_evaluation_parity_with_native_through_multiple_chunks(bf16):
    native, A, B, x = fixture()
    arm = dict(ARM, train_base=False)
    model = runner.make_bridge(native.eval(), (A, B), arm, 19).eval()
    x = x.repeat(65, 1)
    expected = standard.evaluate(native, x, bf16=bf16)
    got = runner.evaluate(model, x, bf16=bf16)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    logits, attention = runner.predictions(model, x, bf16=bf16)
    assert logits.shape == (195, data.VOCAB) and attention.shape == (195, 4)
    assert (attention.sum(-1) < 1).all()


@pytest.mark.parametrize('mode', list(runner.evidence.FEATURES))
def test_evidence_config_and_optimizer(mode):
    native, A, B, _ = fixture()
    rates = dict(adapter=.01, tables=.001)
    if mode in runner.evidence.GATES:
        rates['gate'] = .002
    arm = dict(ARM, mode=mode, channels='anonymous', train_base=False, train_tables=True, rates=rates)
    runner.validate_config(dict(CONFIG, arms=[arm]))
    features = torch.ones(native.vocab, 3)
    model = runner.make_bridge(native, (A, B), arm, 19, role_features=features)
    optimizer = runner.make_optimizer(model, rates)
    assert {group['name'] for group in optimizer.param_groups} == rates.keys()
    assert torch.equal(features, model.role_features)
    assert features.data_ptr() != model.role_features.data_ptr()
    for changes in (dict(channels='role'), dict(site='input'), dict(site='first'),
                    dict(train_base=True, rates=dict(rates, base=.001))):
        with pytest.raises(AssertionError):
            runner.validate_config(dict(CONFIG, arms=[dict(arm, **changes)]))
