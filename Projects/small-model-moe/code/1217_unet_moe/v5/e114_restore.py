"""Measure E114 endpoint interventions on a single native work model."""
import argparse
from math import sqrt
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e112_train as train


guard, start, u = train.guard, train.start, train.u
review, engine, e99 = train.review, train.engine, train.e99
WORLDS = train.lock.WORLDS
STOP, LOCK, GROUP = 2048, 32, 'VO_FFN'
POST_GROUPS = dict(post=GROUP, post_vo='VO', post_ffn='FFN', post_v='V', post_o='O')
LOCAL = ('native', 'guard', 'post', 'direct', 'post_vo', 'post_ffn', 'post_v', 'post_o', 'projection', 'residual')
ORACLES = ('oracle_signed', 'oracle_mean')


def _settings(root):
    meta, binding = review.swap.open_complete(root)
    assert meta['kind'] == 'v5_e112_train'
    settings, finish = (u.read(root / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    assert not settings['pilot'] and settings['mode'] == 'mixed' and settings['group'] == GROUP
    assert (settings['start_local'], settings['end_local']) == (LOCK, STOP)
    assert settings['parent'].isidentifier()
    assert settings['jobs'] == [dict(arm=arm, policy=settings['policy'], group=GROUP) for arm in WORLDS]
    assert set(finish['arms']) == set(WORLDS)
    return meta, binding


def open_inputs(native, protected):
    endpoints = {name: _settings(root) for name, root in (('native', native), ('guard', protected))}
    settings = {name: meta['settings'] for name, (meta, _) in endpoints.items()}
    assert (settings['native']['policy'], settings['guard']['policy']) == ('native', 'protect')
    assert settings['native']['parent'] == settings['guard']['parent']
    context = guard.open_lock(native.parent / settings['native']['parent'])
    assert protected.parent == native.parent
    cfg, at = context['cfg'], context['at']
    assert context['k'] == LOCK and not context['pilot']
    first, initial = start.coordinate(at, LOCK)
    step, tokens = start.coordinate(at, STOP)
    lock_settings = context['settings']
    for name, (meta, binding) in endpoints.items():
        source_root = Path(binding['path'])
        spec = settings[name]
        assert u.read(source_root / 'config.json') == cfg
        assert (spec['origin_step'], spec['coordinate'], spec['lr'], spec['lb']) == (
            at, start.COORDINATE, start.LR, start.LB)
        assert (spec['start_step'], spec['start_tokens'], spec['step'], spec['tokens']) == (first, initial, step, tokens)
        assert spec['target_slots'] == tokens - initial
        assert spec['stream_sha256'] == lock_settings['stream_sha256']
        assert spec['dev_sha256'] == lock_settings['dev_sha256']
        assert spec['random_seed'] == lock_settings['random_seed']
        assert spec['group_members'] == list(context['definitions'][GROUP])
        assert meta['sources'].keys() == context['bindings'].keys()
        for key, source in meta['sources'].items():
            review.review.check_reference(context['bindings'][key], source)
        for arm in WORLDS:
            record = meta['finish']['arms'][arm]
            assert record == u.read(source_root / arm / 'finish.json')
            assert (record['arm'], record['policy'], record['group']) == (arm, spec['policy'], GROUP)
            assert (record['start_local'], record['end_local'], record['step'], record['tokens']) == (LOCK, STOP, step, tokens)
            assert record['updates'] == STOP - LOCK and record['effective_reload']['exact']
            origin = context['arms'][arm]['checkpoint']
            assert record['lock_reload']['checkpoint'] == origin
            clock = start.checkpoint_clock(origin_step=at, arm=arm, review_steps=STOP, active_count=origin['active_count'])
            files = binding['files']
            assert record['checkpoint'] == dict(clock, sha256=files[f'{arm}/final.pt'])
            assert record['effective'] == dict(file=f'{arm}/effective.pt', sha256=files[f'{arm}/effective.pt'])
            for kind in ('facts', 'dev'):
                assert f'{arm}/{kind}_{STOP}.npz' in files
    return context, endpoints


def read_weights(endpoint, arm, model):
    meta, binding = endpoint
    receipt = meta['finish']['arms'][arm]['effective']
    path = Path(binding['path']) / receipt['file']
    assert u.sha(path) == receipt['sha256']
    weights = torch.load(path, map_location='cpu', weights_only=True)
    live = model.state_dict()
    params = set(dict(model.named_parameters()))
    assert weights.keys() == live.keys()
    for name, weight in weights.items():
        assert (weight.shape, weight.dtype) == (live[name].shape, live[name].dtype), name
        if name in params:
            assert weight.dtype == torch.float32 and weight.isfinite().all().item(), name
        else:
            guard._exact(weight, live[name].detach().cpu())
    return weights


def decays(groups, layout, selected, parameters, cfg, elapsed):
    """Use each lock AdamW group's fixed LR and native decoupled decay."""
    result = {}
    for group, names in zip(groups, layout, strict=True):
        lr, decay = group['lr'], group['weight_decay']
        assert group['betas'] == (.9, .95) and group['eps'] == 1e-8
        assert torch.equal(lr, lr.new_tensor(start.LR) * group['scale'])
        for name in names:
            assert decay == (cfg['decay'] if parameters[name].ndim >= 2 else 0.)
            if name in selected:
                result[name] = (1 - float(lr) * decay) ** elapsed
    assert result.keys() == set(selected)
    return result


def read_increment(context, arm, kind, native, factors):
    receipt = context['arms'][arm]['increments'][kind]
    path = Path(context['bindings']['lock']['path']) / receipt['file']
    assert u.sha(path) == receipt['sha256']
    values = torch.load(path, map_location='cpu', weights_only=True)
    assert len(values) == receipt['tensors'] and sum(t.numel() for t in values.values()) == receipt['elements']
    result = {}
    for name, factor in factors.items():
        value = values[name]
        assert value.dtype == torch.float32 and value.shape == native[name].shape, name
        assert value.isfinite().all().item(), name
        result[name] = value.double() * factor
    return result


def difference(native, protected, names):
    return {name: protected[name].double() - native[name].double() for name in names}


def projection(h, s):
    """Project each selected tensor independently in FP64."""
    projected, coefficients = {}, {}
    for name, value in s.items():
        squared = float(value.square().sum())
        alpha = float((h[name] * value).sum()) / squared if squared else 0.
        projected[name] = alpha * value
        coefficients[name] = alpha
    return projected, coefficients


def local_state(condition, native, protected, s, s0, definitions, projected):
    """Construct an intervention using only this arm's weights and residue."""
    if condition == 'native':
        return native
    if condition == 'guard':
        return protected
    result = dict(protected if condition == 'residual' else native)
    if condition in POST_GROUPS:
        change = {name: s[name] for name in definitions[POST_GROUPS[condition]]}
    elif condition == 'direct':
        change = {name: 10 * value for name, value in s0.items()}
    elif condition == 'projection':
        change = projected
    else:
        assert condition == 'residual'
        change = {name: -value for name, value in projected.items()}
    for name, delta in change.items():
        result[name] = (result[name].double() + delta).float()
    return result


def oracle_state(condition, native, own_h, opposite_h):
    """Use both worlds only for the prescribed post-hoc oracle conditions."""
    assert condition in ORACLES
    signed = -1 if condition == 'oracle_signed' else 1
    result = dict(native)
    for name, delta in own_h.items():
        result[name] = (native[name].double() + .5 * (delta + signed * opposite_h[name])).float()
    return result


def restore_native(model, weights):
    model.load_state_dict(weights, strict=True)
    for name, value in model.state_dict().items():
        guard._exact(value.detach().cpu(), weights[name])


def displacement(native, weights, names):
    squared, changed = 0., 0
    for name in names:
        delta = weights[name].double() - native[name].double()
        squared += float(delta.square().sum())
        changed += int(delta.count_nonzero())
    return dict(norm=sqrt(squared), squared_norm=squared, changed_elements=changed)


def archive_comparison(context, endpoint, arm, facts, dev):
    _, binding = endpoint
    source = dict(context, bindings={'review': binding})
    archived_facts = train.measure.read_archive(source, arm, STOP, 'facts')
    archived_dev = train.measure.read_archive(source, arm, STOP, 'dev')
    for key in review.DEV_FIELDS[1:]:
        assert dev[key].dtype == archived_dev[key].dtype
        np.testing.assert_array_equal(dev[key], archived_dev[key])
    return dict(facts=start.restore.compare_eval(facts, archived_facts),
                dev=start.restore.compare_eval(dev, archived_dev))


def assess(out, context, model, tail, arm, condition, native, weights, names, *, endpoint=None, alpha=None):
    folder = out / condition / arm
    folder.mkdir(parents=True)
    device = tail.device
    torch.cuda.synchronize(device)
    tick = perf_counter()
    model.load_state_dict(weights, strict=True)
    facts, dev, buckets = train.readouts(model, context, tail)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - tick
    train.save_readouts(folder, context, STOP, facts, dev)
    step, tokens = start.coordinate(context['at'], STOP)
    record = dict(arm=arm, condition=condition, local=STOP, step=step, tokens=tokens,
                  wall_seconds=elapsed, displacement_from_native=displacement(native, weights, names),
                  parameter_fingerprint=engine.fingerprint(model), dev_buckets=buckets)
    if endpoint is not None:
        record['archive_comparison'] = archive_comparison(context, endpoint, arm, facts, dev)
    if alpha is not None:
        record['alpha'] = alpha
    u.save(folder / 'record.json', record)
    print(out.name, condition, arm, elapsed, flush=True)
    return record


def load_work_model(context):
    """Load one lock model and verify both locks use the same optimizer groups."""
    root = Path(context['bindings']['lock']['path'])
    x, y = (context['arms'][arm] for arm in WORLDS)
    model, opt, saved = start.load_pulse(root / x['checkpoint_file'], sha256=x['checkpoint']['sha256'])
    cfg = context['cfg']
    assert saved['config'] == cfg
    assert start.check_clock(saved) == {key: value for key, value in x['checkpoint'].items() if key != 'sha256'}
    params, layout = guard.residue._layout(model, opt)
    groups = saved['optimizer']['param_groups']
    del saved
    path = root / y['checkpoint_file']
    assert u.sha(path) == y['checkpoint']['sha256']
    other = torch.load(path, map_location='cpu', weights_only=False)
    assert other['config'] == cfg
    assert start.check_clock(other) == {key: value for key, value in y['checkpoint'].items() if key != 'sha256'}
    guard._exact(other['optimizer']['param_groups'], groups)
    del other
    definitions = guard.group_definitions(model)
    assert definitions == context['definitions']
    factors = decays(groups, layout, definitions[GROUP], params, cfg, STOP - LOCK)
    del opt
    return model.eval(), definitions, factors


def snapshot_code(out):
    code = train.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e114_restore.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, native_tag, guard_tag):
    assert all(name.isidentifier() for name in (tag, native_tag, guard_tag))
    home = u.ROOT / 'analysis'
    out = home / tag
    assert not out.exists(), out
    context, endpoints = open_inputs(home / native_tag, home / guard_tag)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    model, definitions, factors = load_work_model(context)
    tail = torch.as_tensor(context['groups'] >= 2, device=device)
    cfg = context['cfg']
    sources = dict(context['bindings'], native=endpoints['native'][1], protected=endpoints['guard'][1])
    settings = dict(command=sys.orig_argv, native=native_tag, guard=guard_tag, parent=context['lock_settings']['parent'],
                    lock=sources['lock']['path'], origin_step=context['at'], group=GROUP, lock_local=LOCK,
                    local=STOP, elapsed_updates=STOP - LOCK, lr=start.LR, decay_factors=factors,
                    conditions=LOCAL + ORACLES, oracle_conditions=ORACLES, fitted_conditions=('projection', 'residual'),
                    direct_multiplier=10, source_artifact='effective.pt',
                    precision=dict(facts='FP32, TF32 disabled', dev='Native E99 BF16', arithmetic='FP64 then FP32'),
                    timing='Synchronized weight installation and readouts, excluding persistence and archive comparison.',
                    environment=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                     gpu=torch.cuda.get_device_name(device),
                                     matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32,
                                     endpoints={name: endpoint[0]['settings']['environment'] for name, endpoint in endpoints.items()}))
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    u.save(out / 'groups.json', definitions)
    records = {condition: {} for condition in LOCAL + ORACLES}
    oracle_inputs = {}
    names = definitions['all']
    for arm in WORLDS:
        w, g = (read_weights(endpoints[condition], arm, model) for condition in ('native', 'guard'))
        h = difference(w, g, names)
        s = read_increment(context, arm, 'D', w, factors)
        s0 = read_increment(context, arm, 'D0', w, factors)
        projected, alpha = projection(h, s)
        for condition in LOCAL:
            weights = local_state(condition, w, g, s, s0, definitions, projected)
            endpoint = endpoints[condition] if condition in endpoints else None
            records[condition][arm] = assess(out, context, model, tail, arm, condition, w, weights, names,
                                             endpoint=endpoint, alpha=alpha if condition in ('projection', 'residual') else None)
        restore_native(model, w)
        oracle_inputs[arm] = w, h
        del g, s, s0, projected, weights
    restored = {}
    for arm, opposite in (WORLDS, WORLDS[::-1]):
        w, h = oracle_inputs[arm]
        _, other = oracle_inputs[opposite]
        for condition in ORACLES:
            weights = oracle_state(condition, w, h, other)
            records[condition][arm] = assess(out, context, model, tail, arm, condition, w, weights, names)
        restore_native(model, w)
        restored[arm] = dict(exact=True, parameter_fingerprint=engine.fingerprint(model))
        assert restored[arm]['parameter_fingerprint'] == records['native'][arm]['parameter_fingerprint']
    for binding in sources.values():
        e99.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    finish = dict(records=records, restored=restored)
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e114_restore', settings=settings, sources=sources, code=code, finish=finish))
    manifest = u.read(out / 'manifest.json')
    u.check_files(out, manifest['files'])
    assert manifest['finish'] == u.read(out / 'finish.json')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--native', required=True)
    parser.add_argument('--guard', required=True)
    args = parser.parse_args(argv)
    return run(args.tag, args.native, args.guard)


if __name__ == '__main__':
    main()
