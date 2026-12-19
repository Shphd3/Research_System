from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

import e99_fork as fork
from per_layer import PerLayer


X = torch.tensor([[2, 2, 3, 2, 3, 2, 4], [1, 3, 1, 2, 5, 4, 2]])
TAIL = torch.tensor([False, False, True, True, True, True, True, True, True])
LAYER = 4


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(99)
        model = PerLayer(vocab=9, dim=8, hidden=12, heads=2, experts=4, span=8,
                         depth=6, balance='aux', rotary=True)
    opt = torch.optim.AdamW([{'params': model.groups()['qk'], 'lr': .002},
                             {'params': [p for name, group in model.groups().items() if name != 'qk' for p in group],
                              'lr': .003}], weight_decay=.1, amsgrad=True, foreach=False)
    return model, opt


def exact(a, b):
    torch.testing.assert_close(a, b, atol=0., rtol=0.)


def objective(out):
    y = X.roll(-1, 1)
    return F.cross_entropy(out['logits'].float().flatten(0, 1), y.flatten()) + .01 * out['aux']


@pytest.mark.parametrize('part', fork.PARTS)
@pytest.mark.parametrize('warm', (False, True))
def test_attach_state_order_groups_storage_and_initial_native_identity(part, warm):
    model, opt = fixture()
    if warm:
        objective(model(X)).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    native = model(X)
    original_keys = tuple(model.state_dict())
    original_group_lengths = [len(group['params']) for group in opt.param_groups]
    rng = torch.get_rng_state()
    copies = fork.attach(model, opt, LAYER, part)
    exact(torch.get_rng_state(), rng)
    assert tuple(model.state_dict()) == (*original_keys, *(f'fork_qk.{name}' for name in part))
    assert len(opt.param_groups[1]['params']) == original_group_lengths[1]
    assert len(opt.param_groups[0]['params']) == original_group_lengths[0] + len(part)
    assert all(a is b for a, b in zip(opt.param_groups[0]['params'][-len(part):], copies.values(), strict=True))
    for name, copied in copies.items():
        original = getattr(model.layers[LAYER].attn, f'{name}_proj').weight
        exact(original, copied)
        assert original.data_ptr() != copied.data_ptr()
        assert (copied in opt.state) == warm
        if warm:
            assert opt.state[original].keys() == opt.state[copied].keys()
            for key, value in opt.state[original].items():
                exact(value, opt.state[copied][key])
                assert value.data_ptr() != opt.state[copied][key].data_ptr()
    for key in native:
        exact(model(X)[key], native[key])
    perm = fork.make_perm(TAIL)
    for rule in fork.RULES:
        expected = fork.fork_forward(model, X, LAYER, TAIL, rule, perm, details=True)
        for key in native:
            exact(expected[key], native[key])
        exact(objective(expected), objective(native))
        exact(expected['left_logits'], expected['right_logits'])
        assert expected['work'] == dict(shared_layer_positions=4 * X.numel(),
                                        forked_layer_positions=4 * X.numel(), lm_head_positions=2 * X.numel())


def test_candidate_masks_permutation_and_overlapping_repeated_transitions():
    a, c = fork.causal_masks(X, TAIL)
    for doc, tokens in enumerate(X.tolist()):
        for i, current in enumerate(tokens):
            successors = {tokens[j + 1] for j in range(i) if tokens[j] == current}
            for v, is_tail in enumerate(TAIL.tolist()):
                assert a[doc, i, v].item() == (is_tail and v not in tokens[:i + 1])
                assert c[doc, i, v].item() == (is_tail and v in successors)
    assert c[0, 1, 2] and c[0, 5, 3] and not c[0, 0].any()
    for got, expected in zip(fork.causal_masks(X, TAIL, last=True), (a[:, -1], c[:, -1]), strict=True):
        exact(got, expected)
    rng = torch.get_rng_state()
    perm = fork.make_perm(TAIL)
    exact(rng, torch.get_rng_state())
    exact(perm, fork.make_perm(TAIL))
    ids = torch.arange(len(TAIL))
    exact(perm.sort().values, ids)
    exact(perm[~TAIL], ids[~TAIL])
    assert (perm[TAIL] != ids[TAIL]).all()
    left = torch.full(a.shape, -2.)
    right = torch.full_like(left, 4.)
    factual = torch.where(a, -2., torch.where(c, 4., 1.))
    for rule, expected in (('abc', factual), ('swap', 2. - factual), ('permute', factual[..., perm])):
        exact(fork.merge_logits(left, right, X, TAIL, rule, perm), expected)
    single = X[:, :1]
    assert not fork.causal_masks(single, TAIL)[1].any()


def test_paired_clip_scales_only_the_copy_pair_before_the_shared_clip():
    model, opt = fixture()
    copies = fork.attach(model, opt, LAYER, 'q')
    original = model.layers[LAYER].attn.q_proj.weight
    shared = model.layers[LAYER].attn.k_proj.weight
    for p, value in ((original, 2.), (copies['q'], 3.), (shared, 4.)):
        p.grad = torch.full_like(p, value)
    expected = shared.new_tensor(shared.numel() * (4. ** 2 + .5 * (4. ** 2 + 6. ** 2))).sqrt()
    actual = fork.clip_fork(model, LAYER)
    torch.testing.assert_close(actual, expected)
    for p, value in ((original, 4.), (copies['q'], 6.), (shared, 4.)):
        torch.testing.assert_close(p.grad, torch.full_like(p, value) / (expected + 1e-6))


def test_mean_multistep_matches_native_adamw():
    native, opt = fixture()
    model, fork_opt = deepcopy((native, opt))
    fork.attach(model, fork_opt, LAYER)
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        fork_opt.zero_grad(set_to_none=True)
        objective(native(X)).backward()
        objective(fork.fork_forward(model, X, LAYER, TAIL, 'mean')).backward()
        normal = torch.nn.utils.clip_grad_norm_(tuple(native.parameters()), .05, foreach=True)
        paired = fork.clip_fork(model, LAYER, .05)
        torch.testing.assert_close(paired, normal, atol=1e-7, rtol=1e-6)
        opt.step()
        fork_opt.step()
        params = dict(model.named_parameters())
        for name, p in native.named_parameters():
            q = params[name]
            torch.testing.assert_close(q.grad, p.grad, atol=2e-7, rtol=1e-5)
            torch.testing.assert_close(q, p, atol=2e-6, rtol=1e-5)
            for key, state in opt.state[p].items():
                torch.testing.assert_close(fork_opt.state[q][key], state, atol=2e-7, rtol=1e-5)
        for name, right in model.fork_qk.items():
            exact(right, params[f'layers.{LAYER}.attn.{name}_proj.weight'])


def test_fork_diverges_and_reloads_without_losing_causality(tmp_path):
    model, opt = fixture()
    fork.attach(model, opt, LAYER)
    native = model(X)
    out = fork.fork_forward(model, X, LAYER, TAIL, 'abc')
    exact(out['logits'], native['logits'])
    objective(out).backward()
    fork.clip_fork(model, LAYER)
    for name, right in model.fork_qk.items():
        left = getattr(model.layers[LAYER].attn, f'{name}_proj').weight
        assert not torch.equal(left.grad, right.grad)
    opt.step()
    path = tmp_path / 'synthetic.pt'
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), layer=LAYER, part='qk'), path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    restored, restored_opt = fixture()
    fork.attach(restored, restored_opt, checkpoint['layer'], checkpoint['part'])
    restored.load_state_dict(checkpoint['model'], strict=True)
    restored_opt.load_state_dict(checkpoint['opt'])
    assert restored_opt.state_dict()['param_groups'] == opt.state_dict()['param_groups']
    for old, new in zip(opt.state_dict()['state'].values(), restored_opt.state_dict()['state'].values(), strict=True):
        for key in old:
            exact(old[key], new[key])

    with torch.no_grad():
        full = fork.fork_forward(model, X, LAYER, TAIL, 'abc', details=True)
        assert not torch.equal(full['left_logits'], full['right_logits'])
        recovered = fork.fork_forward(restored, X, LAYER, TAIL, 'abc')
        for key in recovered:
            exact(recovered[key], full[key])
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % len(TAIL)
        future = fork.fork_forward(restored, changed, LAYER, TAIL, 'abc')
        exact(future['logits'][:, :4], full['logits'][:, :4])
        last = fork.fork_forward(restored, X, LAYER, TAIL, 'abc', last=True, details=True)
        torch.testing.assert_close(last['logits'], full['logits'][:, -1], atol=1e-6, rtol=1e-6)
        exact(last['aux'], full['aux'])
        exact(last['loads'], full['loads'])
        assert last['work']['lm_head_positions'] == 2 * X.shape[0]
        exact(last['logits'], fork.merge_logits(last['left_logits'], last['right_logits'], X, TAIL, 'abc', last=True))
