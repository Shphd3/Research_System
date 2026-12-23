"""Pool AdamW scales along shared residual coordinates in E129 continuations."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

import e129_continue as base


SITES = ('head', 'w1', 'w2', 'o', 'v', 'q', 'k', 'router')
POOL_RULES = ('aligned', 'roll', 'flat', 'factor', 'factor_pool', 'allrow', 'row')
RULES = ('native', 'beta', *POOL_RULES)
LAYERS = {'all': range(6), 'early': range(3), 'late': range(3, 6)}
BETA = base.BETAS[1]
EPS = base.EPS


def options(site, rule, mix, delay, layers):
    assert site in SITES and rule in RULES and layers in LAYERS and delay >= 0
    if site == 'head':
        assert layers == 'all' and rule in ('native', 'beta')
    else:
        assert rule != 'beta'
    if rule == 'beta':
        assert BETA <= mix < 1.
    else:
        assert 0. <= mix <= 1.
    return dict(site=site, rule=rule, mix=mix, delay=delay, layers=layers)


def coordinates(tensor, site, count):
    if site == 'w1':
        return tensor.transpose(1, 2)
    if site == 'w2':
        return tensor
    if site == 'o':
        tensor = tensor.T
    return tensor.reshape(count, -1, tensor.shape[-1])


def restore_layout(tensor, site, shape):
    if site == 'w1':
        return tensor.transpose(1, 2)
    if site == 'o':
        return tensor.flatten(0, 1).T
    return tensor.reshape(shape)


def selected_weights(model, site, layers):
    if site == 'head':
        return ((model.lm_head.weight, 1),)
    result = []
    for index in LAYERS[layers]:
        layer = model.layers[index]
        if site == 'w1':
            weight, count = layer.expert_w1, layer.experts
        elif site == 'w2':
            weight, count = layer.expert_w2, layer.experts
        elif site == 'router':
            weight, count = layer.router.weight, layer.experts
        else:
            weight, count = getattr(layer.attn, f'{site}_proj').weight, layer.heads
        hidden = 1 if site == 'router' else layer.expert_w1.shape[-1] if site in ('w1', 'w2') else layer.head_dim
        assert coordinates(weight, site, count).shape == (count, hidden, layer.dim)
        result.append((weight, count))
    return tuple(result)


def candidate_variance(v, rule):
    if rule == 'row':
        return v.mean(dim=2, keepdim=True)
    s = v.mean(dim=1, keepdim=True)
    if rule == 'allrow':
        return s
    z = s.mean(dim=2, keepdim=True)
    q = torch.where(z == 0, 1., s / z.clamp_min(1e-30))
    if rule == 'factor':
        return v.mean(dim=2, keepdim=True) * q
    p = q.mean(dim=0, keepdim=True)
    if rule == 'factor_pool':
        return v.mean(dim=2, keepdim=True) * p
    if rule == 'roll':
        p = p.roll(97, dims=2)
    elif rule == 'flat':
        p = torch.ones_like(p)
    return v * ((p + EPS) / (q + EPS))


def pooled_delta(m, v, lr, rule, mix):
    native = m / (v.sqrt() + EPS)
    mixed = (1. - mix) * v + mix * candidate_variance(v, rule)
    direction = m / (mixed.sqrt() + EPS)
    dims = (1, 2)
    target = torch.linalg.vector_norm(native, dim=dims, keepdim=True)
    norm = torch.linalg.vector_norm(direction, dim=dims, keepdim=True)
    matched = direction * (target / torch.where(norm == 0, 1., norm))
    return -lr * (matched - native)


@torch.no_grad()
def apply_pool(weight, state, lr, site, count, rule, mix, threshold):
    m = coordinates(state['exp_avg'], site, count)
    v = coordinates(state['exp_avg_sq'], site, count)
    delta = restore_layout(pooled_delta(m, v, lr, rule, mix), site, weight.shape)
    weight.add_(torch.where(state['step'] > threshold, delta, 0.))


@torch.no_grad()
def apply_beta(weight, state, previous, lr, beta, threshold):
    # At the continuation clock the native FP32 bias corrections are both one.
    variance = state['exp_avg_sq']
    updated = beta * previous + (1. - beta) * weight.grad.square()
    numerator = -lr * state['exp_avg']
    delta = numerator / (updated.sqrt() + EPS) - numerator / (variance.sqrt() + EPS)
    active = state['step'] > threshold
    weight.add_(torch.where(active, delta, 0.))
    variance.copy_(torch.where(active, updated, variance))


def corrected_iteration(native, *, site, rule, mix, delay, layers):
    if rule == 'native' or mix == (BETA if rule == 'beta' else 0.):
        return native
    threshold = base.START + delay
    entries = None

    def iteration(cfg, model, opt, x, y, lr, guard=None):
        nonlocal entries
        if entries is None:
            groups = {id(weight): group for group in opt.param_groups for weight in group['params']}
            entries = []
            for weight, count in selected_weights(model, site, layers):
                group = groups[id(weight)]
                assert (group['betas'], group['eps']) == (base.BETAS, EPS)
                assert weight.dtype == torch.float32
                entries.append((weight, count, group['lr']))
        if rule == 'beta':
            (weight, _, rate), = entries
            state = opt.state[weight]
            previous = state['exp_avg_sq'].clone()
        stats = native(cfg, model, opt, x, y, lr, guard)
        if rule == 'beta':
            apply_beta(weight, state, previous, rate, mix, threshold)
        else:
            for weight, count, rate in entries:
                apply_pool(weight, opt.state[weight], rate, site, count, rule, mix, threshold)
        return stats

    return iteration


@contextmanager
def continuation_scope(policy, pilot):
    native_options, native_snapshot, native_seal = base.options, base.snapshot_code, base.u.seal
    suffix = '_pilot' if pilot else ''

    def continuation_options(*args, **kwargs):
        return dict(native_options(*args, **kwargs), e131=policy)

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e131_pool.py')):
            code[str(path)] = base.u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal(out, metadata):
        if metadata['kind'] == 'v5_e129_continue' + suffix:
            assert metadata['settings']['fork']['e131'] == policy
            metadata = dict(metadata, kind='v5_e131_pool' + suffix)
        return native_seal(out, metadata)

    def wrap(native, mode, gain, delay):
        assert (mode, gain, delay) == ('native', 1., 0)
        return corrected_iteration(native, **policy)

    with patch.object(base, 'options', continuation_options), \
            patch.object(base, 'snapshot_code', snapshot), patch.object(base.u, 'seal', seal), \
            patch.object(base, 'corrected_iteration', wrap):
        yield


def run(tag, *, parent, stream_start, lr, site, rule, mix, delay, layers, pilot):
    policy = options(site, rule, mix, delay, layers)
    with continuation_scope(policy, pilot):
        return base.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='native',
                        gain=1., delay=0, gate='identity', pilot=pilot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=base.e99.PARENTS, required=True)
    parser.add_argument('--stream-start', type=int, required=True)
    parser.add_argument('--lr', type=float, default=.0002)
    parser.add_argument('--site', choices=SITES, required=True)
    parser.add_argument('--rule', choices=RULES, required=True)
    parser.add_argument('--mix', type=float, required=True)
    parser.add_argument('--delay', type=int, default=0)
    parser.add_argument('--layers', choices=LAYERS, default='all')
    parser.add_argument('--pilot', action='store_true')
    args = vars(parser.parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
