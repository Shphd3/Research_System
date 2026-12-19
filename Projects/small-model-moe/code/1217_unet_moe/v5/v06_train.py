"""Train v06 on the T4 document stream and seal document-level scores."""
import argparse
from copy import deepcopy
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_credit
import ffn_residual
import nat_report as nr
import nat_train as nt
import sae_collect
import v06
import v07
import v08
import v09
import v10


METRICS = ('top1', 'mix', 'public', 'oracle', 'uniform')
ARM_FIELDS = {'label', 'mode', 'view', 'lr', 'center', 'jitter', 'p0', 'cut', 'gate_std'}
V07_FIELDS = ARM_FIELDS | {'site', 'credit', 'family'}
V08_FIELDS = V07_FIELDS | {'side', 'aggregation'}
V09_FIELDS = V07_FIELDS | {'tying'}
V10_FIELDS = V07_FIELDS | {'link', 'offset', 'coefficient'}
V13_FIELDS = V10_FIELDS | {'combine', 'admission'}
V14_FIELDS = V10_FIELDS | {'binding'}
V15_FIELDS = V10_FIELDS | {'compatibility', 'query_power'}
V16_FIELDS = V15_FIELDS | {'partition'}
V17_FIELDS = V15_FIELDS | {'contrast'}
V18_FIELDS = V15_FIELDS | {'pair_route'}
V09_TYINGS = ('role', 'parity', 'cross', 'head', 'full')
FFN_FIELDS = {'label', 'mode', 'view', 'family', 'credit', 'lr', 'cut'}
FFN_RESIDUAL_FIELDS = FFN_FIELDS | {'adjust', 'gains'}
V07_VIEWS = {*nt.VIEWS, 'match', 'prediction'}
DICTIONARY_VIEWS = {'sae', 'random'}
GROUPS = dict(shared=('shared',), linear=('gain',), uniform=('gain',),
              **{mode: ('gain', 'gate') for mode in ('fused', 'prior', 'learned', 'protect')})


def validate_config(cfg):
    t4_arms = []
    for arm in cfg['arms']:
        if arm['mode'] == 'ffn':
            assert arm['family'].isidentifier() and arm['cut'] == .95
            if arm.keys() == FFN_RESIDUAL_FIELDS:
                adjust, gains, credit = (arm[key] for key in ('adjust', 'gains', 'credit'))
                assert adjust in ffn_residual.ADJUSTMENTS and gains in ffn_residual.GAINS
                assert adjust != 'fixed' or gains != 'none'
                assert credit in ffn_residual.CREDITS
                assert credit == 'native' or (adjust, gains) == ('native', 'none')
                view = ffn_residual.FEATURE_VIEW if adjust in ffn_residual.FEATURE_ADJUSTMENTS else 'none'
                assert arm['view'] == view
                assert arm['lr'].keys() == set(ffn_residual.group_names(adjust, gains))
                assert all(math.isfinite(rate) and rate > 0 for rate in arm['lr'].values())
            else:
                assert arm.keys() == FFN_FIELDS and arm['view'] == 'none'
                assert arm['credit'] in ffn_credit.CREDITS and arm['lr'].keys() == {'gate'}
            # The static placeholder checks the shared T4 configuration fields.
            t4_arms.append(dict(label=arm['label'], mode='static', view='none', routes=4,
                                lr={'gain': next(iter(arm['lr'].values()))}))
            continue
        sided = arm.keys() == V08_FIELDS
        split = arm.keys() == V09_FIELDS
        public_fallback = arm.keys() == V13_FIELDS
        pair_binding = arm.keys() == V14_FIELDS
        partitioned = arm.keys() == V16_FIELDS
        contrasted = arm.keys() == V17_FIELDS
        pair_routed = arm.keys() == V18_FIELDS
        token_compatibility = partitioned or contrasted or pair_routed or arm.keys() == V15_FIELDS
        linked = public_fallback or pair_binding or token_compatibility or arm.keys() == V10_FIELDS
        extended = sided or split or linked or arm.keys() == V07_FIELDS
        assert extended or arm.keys() == ARM_FIELDS
        mode, view = arm['mode'], arm['view']
        if public_fallback:
            assert arm['combine'] in v10.COMBINES and arm['admission'] in v10.ADMISSIONS
        if linked:
            assert (mode, arm['site'], arm['credit']) == ('fused', 'projected', 'native')
            assert (arm['center'], arm['jitter']) == (1., 0.)
            assert view in (v10.V13_VIEWS if public_fallback else v10.VIEWS)
            assert arm['link'] in v10.LINKS and arm['coefficient'] in v10.COEFFICIENTS
            assert type(arm['offset']) is int and arm['offset'] in v10.OFFSETS
        if pair_binding or token_compatibility:
            assert (arm['link'], arm['offset'], arm['coefficient']) == ('context', 1, 'gate')
        if pair_binding:
            assert arm['binding'] in v10.BINDINGS
        if token_compatibility:
            assert arm['compatibility'] in v10.COMPATIBILITIES
            assert type(arm['query_power']) is int and arm['query_power'] in v10.QUERY_POWERS
        if partitioned:
            assert arm['partition'] in v10.PARTITIONS
        if contrasted:
            assert (arm['compatibility'], arm['query_power']) == ('relative', 2)
            assert arm['contrast'] in v10.V17.CONTRASTS
        if pair_routed:
            assert (arm['compatibility'], arm['query_power']) == ('relative', 2)
            assert arm['pair_route'] in v10.PAIR_ROUTES + v10.PAIR_SELECTIONS
        if split:
            assert arm['tying'] in V09_TYINGS
            assert (mode, arm['site'], arm['credit']) == ('fused', 'projected', 'native')
            assert (arm['center'], arm['jitter']) == (1., 0.)
        if sided:
            assert arm['side'] in v08.SIDES and (mode != 'shared' or arm['side'] == 'both')
            assert arm['aggregation'] in v08.AGGREGATIONS
            assert arm['aggregation'] == 'native' or (mode == 'fused' and arm['site'] == 'projected')
        groups = GROUPS[mode]
        assert set(groups) == arm['lr'].keys()
        assert all(math.isfinite(arm[k]) for k in ('center', 'jitter', 'p0', 'cut', 'gate_std'))
        assert arm['jitter'] >= 0 and arm['gate_std'] >= 0 and 0 < arm['p0'] < 1 and 0 < arm['cut'] <= 1
        if 'gate' not in groups:
            assert arm['gate_std'] == 0
        if extended:
            assert arm['site'] in v07.SITES
            assert arm['credit'] in v07.CREDITS and (arm['credit'] == 'native' or mode == 'learned')
            assert arm['family'].isidentifier()
        t4_view = view
        if mode in ('shared', 'uniform'):
            assert view == 'none'
        elif extended:
            pieces = view.split('+')
            assert len(pieces) == len(set(pieces)) and set(pieces) <= V07_VIEWS
            assert len(DICTIONARY_VIEWS.intersection(pieces)) <= 1
            # The placeholder is used only for T4's common config checks.
            if view not in nt.VIEWS:
                t4_view = 'prefix'
        else:
            assert view in nt.VIEWS
        t4_mode = {'shared': 'shared', 'linear': 'linear', 'uniform': 'static'}.get(mode, 'route')
        t4_arms.append(dict(label=arm['label'], mode=t4_mode, view=t4_view, routes=4, lr=arm['lr']))
    t4_cfg = {key: value for key, value in cfg.items() if key != 'corpus'}
    nt.validate_config(dict(t4_cfg, arms=t4_arms))
    sae_collect.validate_corpus(cfg)
    assert cfg['mix'] in cfg['eval_steps']
    assert all(0 <= step <= cfg['mix'] + cfg['review'] for step in cfg['eval_steps'])


def build_arm(base, arm_cfg, statistics, seed):
    if arm_cfg['mode'] == 'ffn':
        if arm_cfg.keys() == FFN_RESIDUAL_FIELDS:
            view = arm_cfg['view']
            width = 0 if view == 'none' else statistics[view][0].numel()
            model = ffn_residual.FFNResidual(base, width, adjust=arm_cfg['adjust'], gains=arm_cfg['gains'],
                                             credit=arm_cfg['credit'], seed=seed)
        else:
            model = ffn_credit.FFNCredit(base, arm_cfg['credit'], seed=seed)
    else:
        model = build_attention_arm(base, arm_cfg, statistics, seed)
    groups = model.optimizer_groups()
    assert {group['name'] for group in groups} == arm_cfg['lr'].keys()
    for group in groups:
        group['lr'] = arm_cfg['lr'][group['name']]
    optimizer = torch.optim.AdamW(groups, betas=(.9, .95), eps=1e-8, weight_decay=0., foreach=False)
    return model, optimizer


def build_attention_arm(base, arm_cfg, statistics, seed):
    view = arm_cfg['view']
    width = 0 if view == 'none' else statistics[view][0].numel()
    if arm_cfg.keys() == V09_FIELDS:
        return v09.V09(base, width, seed=seed, p0=arm_cfg['p0'], gate_std=arm_cfg['gate_std'],
                       tying=arm_cfg['tying'])
    options = {key: arm_cfg[key] for key in ('center', 'jitter', 'p0')}
    if arm_cfg.keys() == V08_FIELDS:
        model = v08.V08(base, arm_cfg['mode'], feature_dim=width, seed=seed,
                        site=arm_cfg['site'], credit=arm_cfg['credit'], side=arm_cfg['side'],
                        aggregation=arm_cfg['aggregation'], **options)
    elif arm_cfg.keys() == V16_FIELDS:
        model = v10.V16(base, width, seed=seed, p0=arm_cfg['p0'], compatibility=arm_cfg['compatibility'],
                        query_power=arm_cfg['query_power'], partition=arm_cfg['partition'])
    elif arm_cfg.keys() == V17_FIELDS:
        model = v10.V17(base, width, seed=seed, p0=arm_cfg['p0'], compatibility=arm_cfg['compatibility'],
                        query_power=arm_cfg['query_power'], contrast=arm_cfg['contrast'])
    elif arm_cfg.keys() == V18_FIELDS:
        model = v10.V18(base, width, seed=seed, p0=arm_cfg['p0'], compatibility=arm_cfg['compatibility'],
                        query_power=arm_cfg['query_power'], pair_route=arm_cfg['pair_route'])
    elif arm_cfg.keys() == V15_FIELDS:
        model = v10.V15(base, width, seed=seed, p0=arm_cfg['p0'], compatibility=arm_cfg['compatibility'],
                        query_power=arm_cfg['query_power'])
    elif arm_cfg.keys() == V14_FIELDS:
        model = v10.V14(base, width, seed=seed, p0=arm_cfg['p0'], binding=arm_cfg['binding'])
    elif arm_cfg.keys() == V13_FIELDS:
        model = v10.V13(base, width, seed=seed, p0=arm_cfg['p0'], link=arm_cfg['link'],
                        offset=arm_cfg['offset'], coefficient=arm_cfg['coefficient'],
                        combine=arm_cfg['combine'], admission=arm_cfg['admission'])
    elif arm_cfg.keys() == V10_FIELDS:
        model = v10.V10(base, width, seed=seed, p0=arm_cfg['p0'], link=arm_cfg['link'],
                        offset=arm_cfg['offset'], coefficient=arm_cfg['coefficient'])
    elif 'site' in arm_cfg:
        model = v07.V07(base, arm_cfg['mode'], feature_dim=width, seed=seed,
                        site=arm_cfg['site'], credit=arm_cfg['credit'], **options)
    else:
        model = v06.V06(base, arm_cfg['mode'], feature_dim=width, seed=seed, **options)
    if arm_cfg['gate_std'] > 0:
        rng = torch.Generator(device='cpu').manual_seed(seed)
        with torch.no_grad():
            weight = torch.randn(model.gate.weight.shape, generator=rng, device='cpu', dtype=torch.float32)
            model.gate.weight.copy_(weight * (arm_cfg['gate_std'] / math.sqrt(width)))
    return model


def raw_view(arm, ctx, view, basis, encoders):
    if view in nt.VIEWS:
        return nt.raw_view(ctx, view, basis, encoders)
    return v07.features(arm, ctx, basis, encoders, view)


def view_normalization(value, columns, view):
    if '+' not in view:
        return nt.normalization(value)
    widths = [sum(column.startswith(piece + '/') for column in columns) for piece in view.split('+')]
    means, scales = [], []
    for block in value.split(widths, dim=-1):
        mean, scale = nt.normalization(block)
        means.append(mean)
        scales.append(scale.expand_as(mean))
    return torch.cat(means), torch.cat(scales)


@torch.no_grad()
def calibrate_features(base, rows, batch, names, encoders, out, device, *, seed):
    if set(names) <= set(nt.VIEWS):
        return nt.calibrate_features(base, rows, batch, names, encoders, out, device)
    assert rows.shape == (nt.data.CALIBRATION_ROWS, nt.data.SPAN) and rows.dtype == np.uint16
    calibration = v07.V07(base, 'uniform', seed=seed)
    contexts = [calibration.encode(part) for part in nt.ids(rows, device).split(batch)]
    basis = nt.pca16(torch.cat([context.G for context in contexts]))
    statistics = {}
    saved = dict(pca_center=basis[0].cpu().numpy(), pca_vectors=basis[1].cpu().numpy(),
                 calibration_line=np.arange(nt.data.CALIBRATION_ROWS))
    for name in names:
        pieces = [raw_view(calibration, ctx, name, basis, encoders) for ctx in contexts]
        columns = pieces[0][1]
        mean, scale = view_normalization(torch.cat([value for value, _ in pieces]), columns, name)
        statistics[name] = mean, scale
        saved.update({name + '_mean': mean.cpu().numpy(), name + '_scale': scale.cpu().numpy(),
                      name + '_names': np.asarray(columns)})
    np.savez(out / 'features.npz', **saved)
    return basis, statistics


def make_features(arm, x, view, basis, statistics, encoders):
    ctx = arm.encode(x)
    if view == 'none':
        return ctx, None
    value, _ = raw_view(arm, ctx, view, basis, encoders)
    mean, scale = statistics[view]
    return ctx, (value - mean) / scale


def predict(arm, x, view, basis, statistics, encoders):
    return arm.predict(*make_features(arm, x, view, basis, statistics, encoders))


def train_step(model, optimizer, forward, x, y, valid, cut, *, frozen_router_weight=None):
    optimizer.zero_grad(set_to_none=True)
    diagnostics = {}
    if model.mode == 'ffn':
        backbone = model.model
        router = backbone.layers[-1].router

        @torch.no_grad()
        def capture_frozen_top2(_, inputs, scores):
            nonlocal frozen
            # Compare both routers at the same final-layer input before the update.
            frozen_scores = torch.nn.functional.linear(inputs[0], frozen_router_weight)
            frozen = frozen_scores.topk(backbone.topk, dim=-1, sorted=False).indices

        frozen = None
        with router.register_forward_hook(capture_frozen_top2):
            pred = forward(x)
        with torch.no_grad():
            chosen = pred['chosen']
            selected = valid.unsqueeze(-1)
            diagnostics['ffn_top2_load'] = torch.stack([
                ((chosen == expert) & selected).sum() for expert in range(backbone.experts)
            ])
            changed = (chosen.sort(-1).values != frozen.sort(-1).values).any(-1)
            diagnostics['ffn_top2_switches'] = (changed & valid).sum()
    else:
        pred = forward(x)
    if isinstance(model, v07.V07):
        loss, stats = model.objective(pred, y, valid, cut)
    else:
        loss, stats = v06.objective(pred, y, valid, model.mode, cut)
    with torch.no_grad():
        independent = model.mode in v06.INDEPENDENT
        if independent:
            route = v06._route_indices(pred['log_gate'])
            top1 = -stats['log_y'].gather(-1, route[..., None]).squeeze(-1)
            prior = stats['prior']
            resp = stats['resp']
        else:
            route = torch.zeros_like(y)
            top1 = stats['nll']
            prior = resp = torch.ones_like(top1)[..., None]
        loads = torch.stack([((route == i) & valid).sum() for i in range(v06.ROUTES)])
        prior_mass = prior.masked_fill(~valid[..., None], 0).sum((0, 1))
        resp_mass = resp.masked_fill(~valid[..., None], 0).sum((0, 1))
        top1 = top1.masked_fill(~valid, 0).sum(dtype=torch.float64)
        if isinstance(model, v09.V09):
            probability = pred['controller_probs'].masked_fill(~valid[..., None, None], 0)
            diagnostics['controller_prob_mean'] = probability.sum((0, 1)) / stats['admitted']
    del pred
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(list(nt.trainables(model).values()), 1., foreach=False,
                                         error_if_nonfinite=True)
    skip_gain = model.mode == 'protect' and not bool(stats['has_admitted'])
    if skip_gain:
        for group in optimizer.param_groups:
            if group['name'] == 'gain':
                for param in group['params']:
                    param.grad = None
    optimizer.step()
    return dict(loss=loss.detach(), norm=norm.detach(), admitted=stats['admitted'], skip_gain=skip_gain,
                top1_sum=top1, loads=loads, prior_mass=prior_mass, resp_mass=resp_mass, **diagnostics)


def trace_row(step, mix, exposure, totals, update, seconds, wall):
    n = exposure['answers']
    norm = float(update['norm'])
    loads = update['loads'].tolist()
    assert sum(loads) == n
    row = dict(step=step, phase='mix' if step <= mix else 'review', **exposure,
               **{k + '_total': value for k, value in totals.items()}, ce=float(update['loss']),
               top1_nll_sum=float(update['top1_sum']), top1_nll=float(update['top1_sum']) / n,
               grad_norm=norm, clip=min(1., 1. / (norm + 1e-6)), clipped=norm + 1e-6 > 1.,
               admitted=int(update['admitted']), gain_skipped=update['skip_gain'],
               step_seconds=seconds, step_wall_seconds=wall)
    for i, count in enumerate(loads):
        row[f'top1_load_{i}'] = count
        for key in ('prior_mass', 'resp_mass'):
            mass = update[key]
            row[f'{key}_{i}'] = float(mass[i]) if i < len(mass) else None
    if 'ffn_top2_load' in update:
        ffn_loads = update['ffn_top2_load'].tolist()
        switches = int(update['ffn_top2_switches'])
        assert sum(ffn_loads) == 2 * n and all(0 <= count <= n for count in ffn_loads)
        assert 0 <= switches <= n
        row.update({f'ffn_top2_load_{i}': count for i, count in enumerate(ffn_loads)})
        row['ffn_top2_switches'] = switches
    if 'controller_prob_mean' in update:
        for controller, means in enumerate(update['controller_prob_mean'].tolist()):
            for route, mean in enumerate(means):
                row[f'controller_prob_mean_{controller}_{route}'] = mean
    assert math.isfinite(row['ce']) and math.isfinite(row['top1_nll'])
    return row


@torch.no_grad()
def score_batch(pred, y):
    values = v06.scores(pred, y)
    if pred['logits'].shape[-2] == 1:
        route_ce = values['top1'][..., None]
        prior = posterior = torch.ones_like(route_ce)
    else:
        log_y = v06._answer_log_probs(pred['logits'], y)
        route_ce = -log_y
        prior = pred['log_gate'].exp()
        posterior = (pred['log_gate'] + log_y).softmax(-1)
    return dict(**values, route_ce=route_ce, prior=prior, posterior=posterior)


@torch.no_grad()
def evaluate(forward, held, batch):
    chunks = []
    for rows in held.split(batch):
        pred = forward(rows[:, :-1])
        assert pred['logits'].dtype == torch.float32
        chunks.append({name: value.cpu().numpy() for name, value in score_batch(pred, rows[:, 1:]).items()})
        del pred
    return {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}


def bucket_summary(label, step, values, masks, counts, elapsed, optimizer_seconds, native):
    sums = {name: nr.document_sums(values[name][None], masks)[0] for name in METRICS}
    routes = values['route_ce'].shape[-1]
    rows = []
    for column, bucket in enumerate(nr.BUCKETS):
        mask = masks[bucket]
        n = int(counts[:, column].sum())
        row = dict(arm=label, step=step, bucket=bucket, n=n,
                   documents=int(np.count_nonzero(counts[:, column])), wall_seconds=elapsed,
                   optimizer_seconds=optimizer_seconds)
        for name, table in sums.items():
            total = float(table[:, column].sum())
            assert math.isfinite(total)
            row[f'{name}_nll_sum'] = total
            row[f'{name}_nll'] = total / n if n else None
        row['top1_minus_native_nll'] = (row['top1_nll'] - float(native[:, column].sum()) / n) if n else None
        chosen, best = values['route'][mask], values['best'][mask]
        row['gate_agreement'] = float(np.mean(chosen == best)) if n else None
        for i in range(v06.ROUTES):
            row[f'route_available_{i}'] = i < routes
            row[f'route_count_{i}'] = int(np.count_nonzero(chosen == i))
            row[f'best_count_{i}'] = int(np.count_nonzero(best == i))
            for key in ('prior', 'posterior', 'route_ce'):
                row[f'{key}_mean_{i}'] = float(values[key][..., i][mask].mean(dtype=np.float64)) if n and i < routes else None
        rows.append(row)
    return sums, rows


def write_document_sums(path, steps, items, counts, line, index, routes):
    np.savez_compressed(path, steps=steps, buckets=nr.BUCKETS, counts=counts, line=line, index=index,
                        route_available=np.arange(v06.ROUTES) < routes,
                        **{key: np.stack([item[key] for item in items]) for key in METRICS})


def group_clocks(optimizer, expected):
    for group in optimizer.param_groups:
        count = expected[group['name']]
        for param in group['params']:
            if count:
                assert int(optimizer.state[param]['step'].item()) == count
            else:
                assert param not in optimizer.state


def checkpoint_state(model, optimizer):
    return dict(weights=nt.trainables(model), optimizer=optimizer.state_dict())


@torch.no_grad()
def restore_checkpoint(model, optimizer, saved):
    params = nt.trainables(model)
    assert params.keys() == saved['weights'].keys()
    assert optimizer.state_dict()['param_groups'] == saved['optimizer']['param_groups']
    for name, param in params.items():
        value = saved['weights'][name]
        assert param.shape == value.shape and param.dtype == value.dtype
        param.copy_(value)
    optimizer.load_state_dict(deepcopy(saved['optimizer']))


def assert_checkpoint_equal(actual, expected):
    torch.testing.assert_close(actual['weights'], expected['weights'], atol=0, rtol=0)
    torch.testing.assert_close(actual['optimizer']['state'], expected['optimizer']['state'], atol=0, rtol=0)
    assert actual['optimizer']['param_groups'] == expected['optimizer']['param_groups']


@torch.no_grad()
def top1_check(model, context_for, first):
    x, y = first[:, :-1], first[:, 1:]
    context = context_for(model, x)
    pred = model.predict(*context)
    gathered = v06.scores(pred, y)['top1']
    del pred
    actual = nt.per_position_ce(model.top1(*context), y)
    error = (actual - gathered).abs()
    assert torch.isfinite(error).all()
    return dict(n=y.numel(), mean_abs=float(error.mean()), max_abs=float(error.max())), actual


@torch.no_grad()
def time_top1(model, context_for, x):
    def selected():
        return model.top1(*context_for(model, x))

    for _ in range(2):
        selected()
    torch.cuda.synchronize(x.device)
    times = []
    for _ in range(5):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        selected()
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end) / 1000)
    return dict(batch=len(x), positions=x.numel(), seconds=times, mean_seconds=float(np.mean(times)))


def budget(arm, length, encoder, *, view='none'):
    m = arm.model
    d, h, e, v = m.dim, m.hidden, m.experts, m.vocab
    routes = v06.ROUTES if arm.mode in v06.INDEPENDENT else 1
    total = sum(p.numel() for p in arm.parameters())
    trainable = sum(p.numel() for p in arm.parameters() if p.requires_grad)
    dictionary = 0 if encoder is None else sum(p.numel() for p in (encoder.encoder, encoder.b_dec, encoder.b_enc))
    inactive_ffn = m.depth * (e - m.topk) * 2 * d * h
    active = total + dictionary - inactive_ffn
    w = min(length, m.first_window)
    local_pairs = length * w - w * (w - 1) // 2
    causal_pairs = length * (length + 1) // 2
    layer_ffn = 2 * e * d * h + e * d
    early = 2 * (4 * d * d + layer_ffn) * length
    path = 3 * d * d + layer_ffn + d * v
    adapter = 0 if arm.linear is None else arm.linear.weight.numel()
    adapter += 0 if arm.gate is None else arm.gate.weight.numel()
    adapter += 2 * d * v06.ROUTES if arm.mode == 'fused' else 0
    paths = (d * d + routes * path + adapter) * length
    full = early + paths + 2 * d * (2 + routes) * length**2
    causal = early + paths + 2 * d * (local_pairs + (1 + routes) * causal_pairs)
    selected = (d * d + path + (routes - 1) * d * d + adapter) * length
    selected_full = early + selected + 6 * d * length**2
    selected_causal = early + selected + 2 * d * (local_pairs + 2 * causal_pairs)
    scope = ('Includes both shared early layers and vocabulary head. Excludes feature extraction, scalar operations and backward. '
             'Full uses square attention accounting. Selected costs use the maximum K cache and the causal figure is a triangle convention.')
    if isinstance(arm, v07.V07):
        pieces = view.split('+')
        match = 2 * length * d * d + d * length**2 if 'match' in pieces else 0
        prediction = length * (4 * d * d + layer_ffn + d * v) if 'prediction' in pieces else 0
        prediction_full = prediction + 2 * d * length**2 if 'prediction' in pieces else 0
        prediction_causal = prediction + 2 * d * causal_pairs if 'prediction' in pieces else 0
        dictionary_mac = length * encoder.encoder.numel() if encoder is not None else 0
        pca_mac = length * d * min(d, 16) if 'pca' in pieces else 0
        extra = match + dictionary_mac + pca_mac
        k_saved = (routes - 1) * length * d * d if arm.site == 'projected' else 0
        full += extra + prediction_full
        causal += extra + prediction_causal
        selected_full += extra + prediction_full - k_saved
        selected_causal += extra + prediction_causal - k_saved
        scope = ('Includes both shared early layers and vocabulary head. Excludes scalar operations and backward. '
                 'Full uses square attention accounting. The causal figure uses a triangle convention except for explicit match QK. '
                 f'Feature MACs per document without reuse: match={match}, '
                 f'prediction extra public read (full/causal)={prediction_full}/{prediction_causal}, '
                 f'dense dictionary encoding={dictionary_mac}, PCA={pca_mac}. '
                 f'Selected costs use the maximum K cache and save {k_saved} K projection MACs at this site.')
    private_q = private_k = d if arm.delta is not None else 0
    key_banks = routes
    if isinstance(arm, v08.V08) and (arm.side != 'both' or arm.aggregation != 'native'):
        if arm.side == 'q':
            private_k = 0
        elif arm.side == 'k':
            private_q = 0
        extra_scope = ''
        if routes > 1:
            # V07 training projects Q and K for each route. V08 shares the
            # fixed side at input and both projections at the projected site.
            projection_cost = (routes - 1) * length * d**2
            all_saved = projection_cost * (2 if arm.site == 'projected' else 1)
            selected_saved = projection_cost if arm.side == 'q' and arm.site == 'input' else 0
            full -= all_saved
            causal -= all_saved
            selected_full -= selected_saved
            selected_causal -= selected_saved
            key_banks = 1 if arm.side == 'q' else routes
            extra_scope = (f' V08 uses at most {key_banks} K banks at Top1 and saves a further '
                           f'{all_saved} all-route and {selected_saved} Top1 projection MACs per document.')
        elif arm.mode == 'fused':
            r = v06.ROUTES
            square = length**2
            score_mix = arm.aggregation == 'score_read' and arm.side != 'q'
            content_mix = arm.aggregation == 'content_read'
            # Replace the legacy gain blend. The one-sided channel blend
            # (including the Q-only score shortcut) uses only private gains.
            gain_blend = 0 if score_mix or content_mix else (r - 1) * d
            blend_delta = length * (gain_blend - 2 * d * r)
            full_delta = causal_delta = blend_delta
            if score_mix:
                full_delta += (r - 1) * d * square
                # This implementation materializes square scores and uses a
                # dense AV product after masking and normalizing the scores.
                causal_delta += (r + 1) * d * square - 2 * d * causal_pairs
                extra_scope = (f' Score aggregation counts {r} full QK products and one full AV product '
                               f'in both conventions. Excluded gate-mix multiplications per document: '
                               f'{(r - 1) * m.heads * square}.')
            elif content_mix:
                full_delta += 2 * (r - 1) * d * square
                causal_delta += 2 * (r - 1) * d * causal_pairs
                extra_scope = (f' Content aggregation counts {r} QK and {r} AV products. '
                               f'Excluded gate-mix multiplications per document: {(r - 1) * length * d}.')
            if score_mix or content_mix:
                key_banks = 1 if arm.side == 'q' else r
                extra_scope += f' Counts {key_banks} logical K banks, with route banks produced in sequence.'
            full += full_delta
            causal += causal_delta
            selected_full += full_delta
            selected_causal += causal_delta
        scope += extra_scope
    if isinstance(arm, v10.V10):
        square = length**2
        pair_binding = isinstance(arm, v10.V14)
        beta_rows = square if pair_binding else length
        beta_mac = beta_rows * arm.B.numel() if arm.coefficient == 'gate' else 0
        relation_width = {'token': 0, 'context': d, 'local': d, 'score': e, 'learned': v06.ROUTES}[arm.link]
        relation_mac = square * relation_width
        token_comparisons = square if arm.link == 'token' else 0
        extra = beta_mac + relation_mac
        # Bound the masked SDPA by a dense QK and AV product in both conventions.
        causal_extra = extra + 2 * d * (square - causal_pairs)
        full += extra
        causal += causal_extra
        selected_full += extra
        selected_causal += causal_extra
        version = f'V14 ({arm.binding})' if pair_binding else 'V10'
        scope += (f' {version} adds {beta_mac} coefficient MACs and {relation_mac} dense relation MACs per document. '
                  'The explicit additive mask uses a full-square QK and AV bound in both conventions for the final read. '
                  f'Excluded token equality comparisons per document: {token_comparisons}. '
                  'Offset padding, vector centering and normalization, scalar bias and masking, and softmax are excluded.')
    if isinstance(arm, v10.V15):
        compatibility_mac = d * length**2 if arm.compatibility in v10.ENERGY_COMPATIBILITIES else 0
        coefficient_mac = length * arm.D.numel() if arm.D is not None else 0
        extra = compatibility_mac + coefficient_mac
        full += extra
        causal += extra
        selected_full += extra
        selected_causal += extra
        scope += (f' V15 ({arm.compatibility}, query power {arm.query_power}) adds {compatibility_mac} dense token '
                  f'compatibility MACs and {coefficient_mac} second coefficient MACs per document in both conventions. '
                  'Token indexing and permutation, final normalization and cosine normalization, predecessor subtraction, '
                  'query rescaling and scalar relation and bias operations are excluded. '
                  'The compatibility path adds no attention read, FFN or vocabulary-wide projection.')
    if isinstance(arm, v10.V18):
        # The V10 and V15 blocks above already charge the two query projections.
        coefficient_params = arm.B.numel() + arm.D.numel()
        pair_mac = length**2 * coefficient_params
        admission_mac = length * v06.ROUTES if arm.pair_route in v10.PAIR_ADMISSIONS else 0
        selection = arm.pair_route in v10.PAIR_SELECTIONS
        extra = pair_mac if selection else pair_mac - length * coefficient_params + admission_mac
        full += extra
        causal += extra
        selected_full += extra
        selected_causal += extra
        if selection:
            scope += (f' V18 ({arm.pair_route}) retains both query coefficient products and adds {pair_mac} dense pair '
                      'coefficient MACs per document in both conventions. One QK, one AV and one output path. '
                      'Both causal row normalizations, pair route softmax, ownership, shifts, conditional normalization '
                      'and other scalar redistribution operations are excluded.')
        else:
            scope += (f' V18 ({arm.pair_route}) replaces both query coefficient products with {pair_mac} dense pair '
                      f'coefficient MACs per document and adds {admission_mac} query admission MACs in both conventions. '
                      'Route softmax, token comparisons, shifts, tanh, and other scalar weighting operations are excluded.')
    if isinstance(arm, v10.V17):
        contrast_mac = 0 if arm.contrast == 'constant' else length * arm.C.numel()
        wrong_energy_mac = d * length**2 if arm.contrast == 'wrong' else 0
        extra = contrast_mac + wrong_energy_mac
        full += extra
        causal += extra
        selected_full += extra
        selected_causal += extra
        scope += (f' V17 ({arm.contrast}) adds {contrast_mac} contrast coefficient MACs and '
                  f'{wrong_energy_mac} extra dense token energy MACs per document in both conventions. '
                  'Elementwise contrast and bias operations, the constant coefficient mean, and energy normalization are excluded.')
    if isinstance(arm, v10.V16):
        public_qk = d * length**2
        group_mac = 0 if arm.partition == 'flat' else 4 * m.heads * length**2 * e
        extra = public_qk + group_mac
        full += extra
        causal += extra
        selected_full += extra
        selected_causal += extra
        key_banks = 2
        scope += (f' V16 ({arm.partition}) adds {public_qk} dense public QK MACs and {group_mac} grouped matrix MACs '
                  'per document in both conventions. Group products include both marginals, redistribution and underflow fallback. '
                  'The paths share Q/K projections and count as two logical K banks. There is one attention-by-V product, '
                  'one FFN and one vocabulary projection in the final read. Scalar partition and shrink operations are excluded.')
    if isinstance(arm, v10.V13):
        public_qk = d * length**2
        admission_mac = length * arm.admission_gate.weight.numel() if arm.admission_gate is not None else 0
        extra = public_qk + admission_mac
        full += extra
        causal += extra
        selected_full += extra
        selected_causal += extra
        key_banks = 2
        scope += (f' V13 adds one dense public QK product ({public_qk} MACs) and {admission_mac} admission affine MACs '
                  'per document in both conventions. Public and fused keys share their projection and count as two logical banks. '
                  'Both paths use one dense attention-by-V product and one output path. Admission sigmoid and attention interpolation are excluded.')
    if arm.mode == 'ffn':
        residual = isinstance(arm, ffn_residual.FFNResidual)
        pair_training = arm.credit == 'exact' or (residual and arm.credit != 'native')
        extra_heads = len(ffn_credit.PAIRS) if pair_training else 0
        if residual:
            correction_mac = length * arm.correction.numel() if arm.adjust in ffn_residual.FEATURE_ADJUSTMENTS else 0
            full += correction_mac
            causal += correction_mac
            selected_full += correction_mac
            selected_causal += correction_mac
            if arm.gains == 'private':
                active -= (e - m.topk) * d
            multiplies = length * e * d if arm.gains != 'none' else 0
            scope += (f' FFN router correction adds {correction_mac} MACs per document to each path. '
                      f'Excluded post-w2 channel multiplications per document: {multiplies}.')
        extra_mac = extra_heads * d * v * length
        full += extra_mac
        causal += extra_mac
        scope += (f' FFN Top1 is the native Top-2 prediction with one vocabulary projection. '
                  f'Training all-route MACs include {extra_heads} extra vocabulary projections per position. '
                  'Credit vector operations, normalization, loss reductions and trace diagnostics '
                  'including the frozen router comparison are excluded.')
    private_gain = private_q + private_k
    return dict(total=total, trainable=trainable, dictionary_encoder=dictionary, nominal_active_all=active,
                nominal_active_top1_private=active - (routes - 2) * private_gain if routes > 1 else active,
                nominal_active_top1_public=active - (routes - 1) * private_gain,
                private_gain_q_parameters_per_route=private_q,
                private_gain_k_parameters_per_route=private_k,
                top1_k_cache_elements_per_document=key_banks * length * d,
                scope=scope,
                all_full_mac_per_document=full, all_causal_mac_per_document=causal,
                all_full_mac_per_query=full / length, all_causal_mac_per_query=causal / length,
                top1_full_mac_per_document=selected_full, top1_causal_mac_per_document=selected_causal,
                top1_full_mac_per_query=selected_full / length, top1_causal_mac_per_query=selected_causal / length)


def train_arm(dest, base, arm_cfg, cfg, stream, held, masks, counts, line, index, native, calibration,
              refs, u, engine, telemetry, emit):
    from torch.utils.tensorboard import SummaryWriter

    basis, statistics, encoders = calibration
    dest.mkdir()
    started = perf_counter()
    model, optimizer = build_arm(base, arm_cfg, statistics, cfg['seed'])
    label, view = arm_cfg['label'], arm_cfg['view']
    mix, end_step = cfg['mix'], cfg['mix'] + cfg['review']
    routes = v06.ROUTES if model.mode in v06.INDEPENDENT else 1
    frozen_router_weight = base.layers[-1].router.weight if model.mode == 'ffn' else None
    context_for = lambda arm, x: make_features(arm, x, view, basis, statistics, encoders)
    forward = lambda x: model.predict(*context_for(model, x))
    first = held[:cfg['batch']]
    dictionary_view = next((piece for piece in view.split('+') if piece in DICTIONARY_VIEWS), None)
    encoder = None if dictionary_view is None else encoders[dictionary_view]
    u.save(dest / 'budget.json', budget(model, first.shape[1] - 1, encoder, view=view))
    marks = set(cfg['eval_steps'])
    totals = dict.fromkeys(nt.EXPOSURES, 0)
    clocks = {g['name']: 0 for g in optimizer.param_groups}
    trace, table, documents, positions = [], [], [], {}
    optimizer_seconds, peak, reserved = 0., 0, 0
    checks, checkpoints = {}, {}
    model.train()
    with SummaryWriter(str(dest / 'tensorboard')) as writer:
        def assess(step):
            model.eval()
            values = evaluate(forward, held, cfg['batch'])
            sums, rows = bucket_summary(label, step, values, masks, counts, perf_counter() - started,
                                        optimizer_seconds, native)
            documents.append(sums)
            table.extend(rows)
            if cfg['test_rows'] >= 1024 and step in (mix, end_step):
                positions[step] = values['top1']
            if step in (0, end_step):
                checks[str(step)], actual = top1_check(model, context_for, first)
                error = np.abs(actual.cpu().numpy() - values['top1'][:len(first)])
                checks[str(step)]['held_gather_max_abs'] = float(error.max())
            if step == 0:
                emit('initial', arm=label, top1_minus_native_nll=rows[0]['top1_minus_native_nll'],
                     sparse_vs_gather=checks['0'])
            for row in rows:
                if row['n']:
                    for name in METRICS:
                        writer.add_scalar(f'eval/{row["bucket"]}/{name}', row[f'{name}_nll'], step)
            emit('eval', arm=label, step=step, **totals)
            writer.flush()
            model.train()

        assess(0)
        for step, x, y, keep, exposure in stream:
            assert step == len(trace) + 1
            begin, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.reset_peak_memory_stats(held.device)
            wall_start = perf_counter()
            begin.record()
            update = train_step(model, optimizer, forward, nt.ids(x, held.device), nt.ids(y, held.device),
                                torch.as_tensor(keep, device=held.device), arm_cfg['cut'],
                                frozen_router_weight=frozen_router_weight)
            finish.record()
            finish.synchronize()
            seconds = begin.elapsed_time(finish) / 1000
            wall = perf_counter() - wall_start
            peak = max(peak, torch.cuda.max_memory_allocated(held.device))
            reserved = max(reserved, torch.cuda.max_memory_reserved(held.device))
            for key, value in exposure.items():
                totals[key] += value
            for name in clocks:
                if name != 'gain' or not update['skip_gain']:
                    clocks[name] += 1
            optimizer_seconds += seconds
            row = trace_row(step, mix, exposure, totals, update, seconds, wall)
            trace.append(row)
            for name in ('ce', 'top1_nll', 'grad_norm', 'clip', 'admitted'):
                writer.add_scalar('train/' + name, row[name], step)
            writer.add_scalar('tokens/train_ce', row['ce'], totals['inputs'])
            if step in marks:
                assess(step)
            if step in (mix, end_step):
                group_clocks(optimizer, clocks)
                progress = dict(step=step, **totals, optimizer_seconds=optimizer_seconds, group_steps=dict(clocks))
                filename = 'mix.pt' if step == mix else 'final.pt'
                path = dest / filename
                payload = dict(**checkpoint_state(model, optimizer), config=cfg, arm=arm_cfg, progress=progress,
                               references=refs, rng=telemetry.store_rng('cuda'))
                torch.save(engine.snapshot(payload), path)
                checkpoints[filename] = u.sha(path)
                del payload
    assert len(trace) == end_step and len(documents) == len(cfg['eval_steps'])
    original = dict(base.named_parameters())
    assert all(torch.equal(p, original[name]) for name, p in model.model.named_parameters() if not p.requires_grad)
    model.eval()
    inference = time_top1(model, context_for, first[:, :-1])
    _, live = top1_check(model, context_for, first)
    saved = torch.load(dest / 'final.pt', map_location='cpu', weights_only=False)
    assert (saved['config'], saved['arm'], saved['references'], saved['progress']) == (cfg, arm_cfg, refs, progress)
    expected = engine.snapshot(checkpoint_state(model, optimizer))
    assert_checkpoint_equal(saved, expected)
    del model, optimizer, forward
    restored, restored_opt = build_arm(base, arm_cfg, statistics, cfg['seed'])
    restore_checkpoint(restored, restored_opt, saved)
    group_clocks(restored_opt, clocks)
    assert_checkpoint_equal(engine.snapshot(checkpoint_state(restored, restored_opt)), expected)
    restored.eval()
    checks['reload'], current = top1_check(restored, context_for, first)
    torch.testing.assert_close(current, live, atol=1e-5, rtol=1e-5)
    nt.write_csv(dest / 'trace.csv', trace)
    nt.write_csv(dest / 'summary.csv', table)
    write_document_sums(dest / 'document_sums.npz', cfg['eval_steps'], documents, counts, line, index, routes)
    if positions:
        np.savez_compressed(dest / 'top1_positions.npz', steps=list(positions), top1=np.stack(list(positions.values())))
    u.save(dest / 'finish.json', dict(checkpoints=checkpoints, progress=progress, reload_matches=True,
           sparse_top1=checks, inference=inference, peak_training_allocated_bytes=peak, peak_training_reserved_bytes=reserved,
           clip_fraction=sum(row['clipped'] for row in trace) / len(trace), wall_seconds=perf_counter() - started))
    emit('arm_done', arm=label, step=end_step, checkpoints=checkpoints)
    return table, totals


def run(tag, config_path):
    import universal as u
    import engine
    import probe_capture
    import telemetry

    cfg = u.read(config_path)
    validate_config(cfg)
    assert tag.isidentifier() and tag != 'native' and all(a['label'] != 'native' for a in cfg['arms'])
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, out / 'config.json')
    assert u.read(out / 'config.json') == cfg
    assets = (sae_collect.corpus_path(cfg), *nt.ASSETS[1:])
    flags = [arg for path in assets for arg in ('--asset', u.registry_id(path))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    dclm, sae_dir, model_spec, inputs = sae_collect.assets(u, cfg, out)
    names = ('v06', 'v07', 'v08', 'v09', 'v10', 'ffn_credit', 'ffn_residual', 'v06_signals', 'nat_train', 'nat_data', 'nat_gain',
             'nat_report', 'universal', 'util', 'sae_collect',
             'sae_step', 'per_layer', 'pyramid', 'phase_layout', 'joint_query', 'engine', 'probe_capture',
             'pair_response', 'text_verify', 'topk_sae', 'telemetry')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in names)]
    sources = {str(path): u.sha(path) for path in paths}
    src = out / 'src'
    src.mkdir()
    for path in paths:
        shutil.copyfile(path, src / path.name)
    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
           torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda, device=str(device),
           gpu=torch.cuda.get_device_name(device), total_memory=torch.cuda.get_device_properties(device).total_memory,
           dtype='float32', tf32=False, deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    base = probe_capture.load_model(model_spec)
    fingerprint = engine.fingerprint(base)
    data = nt.data
    assert base.dim == base.hidden == base.span == data.SPAN
    train, index, groups = (np.load(dclm / name, mmap_mode='r', allow_pickle=False)
                            for name in ('train.npy', 'train_index.npy', 'groups.npy'))
    assert train.shape[1] == data.SPAN + 1 and groups.shape == (base.vocab,)
    reserved_end = sae_collect.corpus_reserved_end(cfg, data.RESERVED_END)
    pools, spans, audit = data.select_documents(train, index, cfg, reserved_end=reserved_end)
    train_rows, _ = pools['train']
    held_rows, held_index = pools['test']
    line = np.arange(*spans['test'])
    stream = list(data.updates(train_rows, groups, cfg))
    expected = {key: sum(row[-1][key] for row in stream) for key in nt.EXPOSURES}
    masks = data.test_masks(held_rows, groups, batch=cfg['batch'])
    counts = np.stack([masks[key].sum(1) for key in nr.BUCKETS], axis=-1)
    np.savez_compressed(out / 'test_masks.npz', **masks, line=line, index=held_index)
    stream_identity = {name: dict(span=spans[name], sha256=u.digest(*parts)) for name, parts in pools.items()}
    stream_identity.update(deduplication=audit, reserved_span=[0, reserved_end],
                           calibration_sha256=u.digest(train[:data.CALIBRATION_ROWS], index[:data.CALIBRATION_ROWS]))
    u.save(out / 'stream.json', stream_identity)
    views = sorted({arm['view'] for arm in cfg['arms']} - {'none'})
    pieces = {piece for view in views for piece in view.split('+')}
    encoders = nt.load_encoders(sae_dir, model_spec, cfg, device, u) if DICTIONARY_VIEWS & pieces else {}
    basis, statistics = calibrate_features(base, train[:data.CALIBRATION_ROWS, :-1], cfg['batch'],
                                           views, encoders, out, device, seed=cfg['seed'])
    refs = dict(model=model_spec, base_fingerprint=fingerprint, inputs=inputs,
                features_sha256=u.sha(out / 'features.npz'), stream_sha256=u.sha(out / 'stream.json'),
                test_masks_sha256=u.sha(out / 'test_masks.npz'))
    u.save(out / 'references.json', refs)
    held = nt.ids(held_rows, device)
    native = evaluate(lambda x: dict(logits=base(x)['logits'].unsqueeze(-2), log_gate=None), held, cfg['batch'])
    native_sums = nr.document_sums(native['top1'][None], masks)[0]
    archive, rows = bucket_summary('native', 0, native, masks, counts, 0., 0., native_sums)
    write_document_sums(out / 'native_document_sums.npz', [0], [archive], counts, line, held_index, 1)
    del native
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **fields):
            message = json.dumps(dict(event=event, **fields), allow_nan=False)
            progress.write(message + '\n')
            print(message, flush=True)

        for arm in cfg['arms']:
            table, totals = train_arm(out / arm['label'], base, arm, cfg, stream, held, masks, counts,
                                      line, held_index, native_sums, (basis, statistics, encoders), refs,
                                      u, engine, telemetry, emit)
            assert totals == expected and engine.fingerprint(base) == fingerprint
            rows.extend(table)
        nt.write_csv(out / 'summary.csv', rows)
    for location, identity in inputs.items():
        directory = Path(location)
        assert u.sha(directory / 'manifest.json') == identity['manifest_sha256']
        u.check_files(directory, identity['files'])
    assert all(u.sha(path) == u.sha(src / path.name) == sources[str(path)] for path in paths)
    schema = dict(document_sums='Each metric is float64 [step, document, bucket]. Counts are integer [document, bucket]. Line and index preserve held document order.',
                  top1_positions='FP32 [step, document, position], mix and final only, for test_rows >= 1024.',
                  evaluation='Main Top1 CE gathers the prior-selected route from all predictions. The sparse path is timed and checked separately on the first batch. Oracle picks the lowest answer CE. Gate agreement is prior-selected route equal to best answer route.',
                  start='Initial Top1 NLL minus native is reported for every arm, including fused, uniform and nonzero gate jitter arms.',
                  route_fields='Only independent modes have four answer distributions. Single modes report their sole route as route 0. Undefined route means and empty-bucket NLLs are blank.',
                  trace='One row per completed training update. Top1 counts, prior and responsibility masses, and Top1 NLL use valid training targets. Clipping is measured before suppressing an unadmitted gain update.',
                  checkpoint='Trainable weights, AdamW, references, RNG, and group clocks. A protected gain clock advances only when admitted.')
    if any(arm['mode'] == 'ffn' for arm in cfg['arms']):
        schema['ffn'] = ('FFN Top1 is deployed native Top-2 CE with one answer distribution. '
                         'FFN trace loads count both expert slots at valid training positions before each update. '
                         'Switches count valid positions whose unordered expert pair differs from the '
                         'original frozen router on the same input.')
    if any(arm.keys() == V09_FIELDS for arm in cfg['arms']):
        schema['v09'] = ('V09 trace fields controller_prob_mean_<controller>_<route> average pre-update probabilities '
                         'over valid training target positions. Route 0 is the public identity gain.')
    u.save(out / 'schema.json', schema)
    u.seal(out, dict(kind='v5_v06_natural_continuation', config=cfg, references=refs, sources=sources, schema=schema))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(args.tag, args.config)
