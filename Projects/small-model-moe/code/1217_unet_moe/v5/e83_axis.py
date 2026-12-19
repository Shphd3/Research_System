"""Split the fifth-layer E71 FFN data write into residual output directions."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

import e70_train
import e71_direct as direct
import e71_dynamics as dynamics
import e71_summary as summary
import e73_partition as partition


LAYER_GROUP = 'l4.ffn'
AXES = ('freq', 'pc', 'random', 'oracle')
ARMS = ('joint', 'w1', 'w2', *(f'{axis}_{part}' for axis in AXES for part in ('parallel', 'perp')))
RANDOM_SEED = 8301
REPLAY_ATOL = 1e-5
GEOMETRY_ATOL = 1e-12


def unit(vector):
    norm = np.linalg.norm(vector)
    assert np.isfinite(norm) and norm > 0., 'direction must have a finite positive norm'
    return vector / norm


def leading_right(matrix):
    """Take the top eigenvector of the uncentered output-coordinate Gram matrix."""
    _, vectors = np.linalg.eigh(matrix.T @ matrix)
    vector = vectors[:, -1]
    return vector * np.sign(vector[np.argmax(np.abs(vector))])


def fixed_directions(head, final_norm, counts, tail):
    rows = head * final_norm
    common_mean = np.average(rows[~tail], axis=0, weights=counts[~tail])
    tail_mean = np.average(rows[tail], axis=0, weights=counts[tail])
    return dict(freq=unit(tail_mean - common_mean), pc=leading_right(rows),
                random=unit(np.random.default_rng(RANDOM_SEED).standard_normal(rows.shape[1])))


def split_direction(delta, direction):
    """Return FP64 parallel/perpendicular components and their energy fractions."""
    np.testing.assert_allclose(direction @ direction, 1., atol=GEOMETRY_ATOL, rtol=0)
    matrix = delta.reshape(-1, delta.shape[-1])
    coefficient = matrix @ direction
    parallel = coefficient[:, None] * direction
    perpendicular = matrix - parallel
    energy = np.vdot(matrix, matrix).item()
    assert np.isfinite(energy) and energy > 0., 'W2 data write must define an oracle and energy fractions'
    norm = np.sqrt(energy)
    fractions = np.array([np.vdot(part, part).item() / energy for part in (parallel, perpendicular)])
    np.testing.assert_allclose(np.linalg.norm(parallel + perpendicular - matrix) / norm,
                               0., atol=GEOMETRY_ATOL, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(perpendicular @ direction) / norm,
                               0., atol=GEOMETRY_ATOL, rtol=0)
    np.testing.assert_allclose(np.vdot(parallel, perpendicular).item() / energy,
                               0., atol=GEOMETRY_ATOL, rtol=0)
    np.testing.assert_allclose([fractions.sum(), fractions[0]], [1., (coefficient @ coefficient) / energy],
                               atol=GEOMETRY_ATOL, rtol=0)
    return parallel.reshape(delta.shape), perpendicular.reshape(delta.shape), fractions


def make_arms(actual, zero, names, fixed):
    """Construct writes relative to the same zero-data W1 and W2 values."""
    w1, w2 = names
    zero2 = zero[w2].detach().cpu().double().numpy()
    delta1 = actual[w1].detach().cpu().double() - zero[w1].detach().cpu().double()
    delta2 = actual[w2].detach().cpu().double().numpy() - zero2
    assert np.any(delta2), 'W2 data write must define an oracle direction'
    directions = dict(fixed, oracle=leading_right(delta2.reshape(-1, delta2.shape[-1])))
    arms = dict(joint={w1: actual[w1], w2: actual[w2]},
                w1={w1: actual[w1], w2: zero[w2]}, w2={w1: zero[w1], w2: actual[w2]})
    energy, write_error = [], []
    for axis in AXES:
        parallel, perpendicular, fractions = split_direction(delta2, directions[axis])
        energy.append(fractions)
        errors = []
        for part, delta in (('parallel', parallel), ('perp', perpendicular)):
            value = zero2 + delta
            rounded = value.astype(zero[w2].detach().cpu().numpy().dtype)
            errors.append(np.linalg.norm(rounded - value))
            arms[f'{axis}_{part}'] = {w1: zero[w1], w2: torch.from_numpy(rounded).to(zero[w2].device)}
        write_error.append(errors)
    unit_vectors = np.stack([directions[name] for name in AXES])
    return arms, dict(direction=unit_vectors, cosine=unit_vectors @ unit_vectors.T,
                      delta_norm=np.array([delta1.norm().item(), np.linalg.norm(delta2)]),
                      energy_fraction=np.stack(energy), write_rounding_norm=np.asarray(write_error))


def verify_panel(panel, archived, tail, regimes):
    gold = regimes.gather(1, panel.y[:, None]).squeeze(1)
    abc = panel.kind != 3
    torch.testing.assert_close(gold[abc], panel.kind[abc], atol=0, rtol=0)
    torch.testing.assert_close(tail[panel.y], abc, atol=0, rtol=0)
    actual = gold.cpu().numpy()
    expected = (archived['ny'] > 0).astype(int) + (archived['nxy'] > 0)
    np.testing.assert_array_equal(actual, expected)
    return actual


def replay_error(measured, expected, label, target_lines):
    expected = expected.ravel()
    error = np.abs(measured - expected)
    worst = int(np.argmax(error))
    np.testing.assert_allclose(measured, expected, atol=REPLAY_ATOL, rtol=0, equal_nan=False,
                               err_msg=f'{label}: target row {worst}, line {target_lines[worst]}, '
                                       f'measured={measured[worst]}, E71={expected[worst]}, '
                                       f'absolute error={error[worst]}')
    return float(error[worst])


def score_write(model, params, values, spec, target, tail, regimes, batch):
    with partition.applied_write(params, values, spec) as norm:
        ce, raw = partition.score(model, target, tail, regimes, batch)
    return ce, raw, norm


def run(tag, e71_tag):
    import engine
    import per_layer
    import pyramid
    import universal as u
    import util

    started = time.monotonic()
    assert tag.isidentifier() and e71_tag.isidentifier() and tag != e71_tag
    analysis = u.ROOT / 'analysis'
    out = analysis / tag
    assert not out.exists(), out
    meta, rows, archived, binding = summary.open_run(u, e71_tag)
    e71_root = analysis / e71_tag
    config, environment = (u.read(e71_root / f'{name}.json') for name in ('config', 'finish'))
    batch, step, tokens = (config[key] for key in ('batch', 'step', 'tokens'))
    assert step == summary.STEPS[-1], 'E83 requires the final E71 checkpoint'
    cfg = config['checkpoint_config']
    parent = binding['inputs']['parent']
    checkpoint = Path(parent['path']) / 'train/final.pt'
    for identity in binding['inputs'].values():
        u.check_files(Path(identity['path']), identity['files'])
    corpus_root = Path(binding['inputs']['corpus']['path'])
    train, index, groups, counts = (np.load(corpus_root / f'{name}.npy', mmap_mode='r', allow_pickle=False)
                                    for name in ('train', 'train_index', 'groups', 'counts'))
    assert groups.shape == counts.shape == (cfg['arch']['vocab'],)
    for side, data in rows.items():
        np.testing.assert_array_equal(data['index'], index[data['line']], err_msg=f'{side} index')
        np.testing.assert_array_equal(data['x'], direct.masked_inputs(train, data), err_msg=f'{side} prefix')
    for module in (engine, per_layer, pyramid, direct, dynamics, e70_train):
        path = Path(module.__file__).resolve()
        assert u.sha(path) == binding['code'][path.name], path
    native_baseline = summary.read_arrays(e71_root / 'effects.npz')['baseline_nll']

    device = torch.device(environment['device'])
    torch.cuda.set_device(device)
    assert environment['gpu'] == torch.cuda.get_device_name(device)
    assert environment['torch'] == str(torch.__version__) and environment['cuda'] == torch.version.cuda
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, optimizer = engine.make_model(cfg)
    model.eval()
    assert (model.depth, model.heads, model.head_dim, model.topk) == (6, 4, 64, 2)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    e70_train.audit_payload(state, model, cfg, step, tokens)
    assert engine.load_state(cfg, checkpoint, model, optimizer) == (step, tokens)
    direct._optimizer_equal(optimizer.state_dict(), state['optimizer'])
    assert all(group['fused'] and group['capturable'] and group['lr'].device == device
               for group in optimizer.param_groups)
    assert all(slot['step'].device == device for slot in optimizer.state.values())
    assert [group['lr'].item() for group in optimizer.param_groups] == environment['lr']
    params = dict(model.named_parameters())
    assert all(param.device == device and param.dtype == torch.float32 and param.grad is None
               for param in params.values())
    fingerprint = config['checkpoint_fingerprint']
    assert engine.fingerprint(model) == fingerprint
    tail_array = groups >= 2
    saved_model = state['model']
    fixed = fixed_directions(saved_model['lm_head.weight'].double().numpy(),
                             saved_model['final_norm.weight'].double().numpy(), counts, tail_array)
    panels = {side: dynamics.Panel(*(torch.as_tensor(data[name], dtype=torch.long, device=device)
                                     for name in ('x', 'pos', 'target', 'kind')))
              for side, data in rows.items()}
    source, target = (panels[side] for side in summary.SIDES)
    target_lines = rows['target']['line']
    tail = torch.as_tensor(tail_array, device=device)
    spec = partition.write_specs(model, [LAYER_GROUP], [])[LAYER_GROUP]
    names = tuple(name for name, _ in spec)
    ce_by_arm = {arm: [] for arm in ARMS}
    norm_by_arm = {arm: [] for arm in ARMS}
    errors, geometry = {}, []
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast('cuda', enabled=False):
        verify_panel(source, rows['source'], tail, partition.prefix_regimes(source.x, source.pos, model.vocab))
        regimes = partition.prefix_regimes(target.x, target.pos, model.vocab)
        target_regime = verify_panel(target, rows['target'], tail, regimes)
        baseline, raw_baseline = partition.score(model, target, tail, regimes, batch)
        errors['baseline'] = replay_error(raw_baseline, native_baseline, 'baseline', target_lines)
        writes = dynamics.adamw_steps(model, optimizer, dynamics.class_gradients(model, source, batch))
        assert tuple(writes) == (None, *summary.KINDS)
        zero_values = writes[None].values
        zero_ce, zero_raw, zero_norm = score_write(model, params, zero_values, spec, target, tail, regimes, batch)
        errors['zero'] = replay_error(raw_baseline - zero_raw, archived[LAYER_GROUP, 'zero', -1]['gain'],
                                      'l4.ffn zero raw gain', target_lines)
        for i in summary.KINDS:
            arms, record = make_arms(writes[i].values, zero_values, names, fixed)
            geometry.append(record)
            for arm in ARMS:
                ce, raw, norm = score_write(model, params, arms[arm], spec, target, tail, regimes, batch)
                if arm == 'joint':
                    errors[f'joint/{i}'] = replay_error(raw_baseline - raw, archived[LAYER_GROUP, 'adam', i]['gain'],
                                                        f'l4.ffn joint raw gain source={i}', target_lines)
                ce_by_arm[arm].append(ce)
                norm_by_arm[arm].append(norm)
    assert engine.fingerprint(model) == fingerprint
    for name, param in params.items():
        assert param.grad is None
        torch.testing.assert_close(param.detach().cpu(), saved_model[name], atol=0, rtol=0)
    direct._optimizer_equal(optimizer.state_dict(), state['optimizer'])
    assert u.sha(Path(binding['path'])) == binding['manifest_sha256']
    for identity in binding['inputs'].values():
        assert u.sha(Path(identity['path']) / 'manifest.json') == identity['manifest_sha256']

    ce = np.stack([ce_by_arm[arm] for arm in ARMS])
    norms = np.asarray([norm_by_arm[arm] for arm in ARMS])
    assert np.isfinite(ce).all()
    metrics = [row for arm, arm_ce, arm_norm in zip(ARMS, ce, norms, strict=True)
               for row in partition.metric_rows(meta, arm, rows['target']['kind'], arm_ce, zero_ce,
                                                arm_norm, zero_norm)]
    out.mkdir(exist_ok=False)
    with (out / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    np.savez_compressed(out / 'axis.npz', group=ARMS, source=list(summary.KINDS), metric=partition.METRICS,
                        axis=AXES, component=('parallel', 'perp'), parameter=names, baseline_ce=baseline,
                        zero_ce=zero_ce, ce=ce, net_gain=partition.net_gain(ce, zero_ce),
                        adam_norm=norms, zero_norm=zero_norm, target_regime=target_regime,
                        **{key: np.stack([record[key] for record in geometry]) for key in geometry[0]},
                        **{f'{side}_{key}': data[key] for side, data in rows.items() for key in direct.COLUMNS})
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e83_axis.py'), *(Path(m.__file__).resolve() for m in
             (partition, direct, dynamics, summary, e70_train, engine, per_layer, pyramid,
              direct.lex_pairs, direct.lex_triples, u, util)))
    code = {}
    for path in paths:
        code[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == code[path.name] == u.sha(path)
    settings = dict(command=sys.orig_argv, layer_group=LAYER_GROUP, groups=list(ARMS), axes=list(AXES),
                    random_seed=RANDOM_SEED, batch=batch, parent=config['parent'], fold=config['fold'], step=step,
                    tokens=tokens, fingerprint=fingerprint, checkpoint_config=cfg,
                    frequency_weights='Sealed DCLM counts.npy. Tail is groups >= 2.',
                    direction_basis='Checkpoint LM head rows scaled coordinatewise by final RMSNorm weight.',
                    oracle='Leading right singular direction of each source W2 actual-minus-zero write.',
                    data_delta='Native AdamW source value minus the native zero-data value.',
                    metric_norms='adam_norm and zero_norm are E73 checkpoint-relative norms. '
                                 'delta_norm is the per-parameter source-minus-zero norm.')
    u.save(out / 'config.json', settings)
    u.save(out / 'finish.json', dict(seconds=time.monotonic() - started, replay_atol=REPLAY_ATOL,
                                    geometry_atol=GEOMETRY_ATOL, replay_errors=errors,
                                    max_replay_error=max(errors.values()), torch=str(torch.__version__),
                                    numpy=np.__version__, python=sys.version, cuda=torch.version.cuda,
                                    device=str(device), gpu=environment['gpu'], lr=environment['lr'],
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
    u.seal(out, dict(kind='v5_e83_axis', settings=settings, input=binding, code=code,
                     checkpoint_config_sha256=parent['files']['train/config.json'],
                     e71_config_sha256=u.read(Path(binding['path']))['files']['config.json'],
                     net_gain='FP64 zero-data W1+W2 CE minus intervention CE',
                     arrays=dict(ce=['group', 'source', 'target row', 'metric'],
                                 net_gain=['group', 'source', 'target row', 'metric'],
                                 direction=['source', 'axis', 'output coordinate'],
                                 cosine=['source', 'axis', 'axis'], delta_norm=['source', 'parameter'],
                                 energy_fraction=['source', 'axis', 'component'],
                                 write_rounding_norm=['source', 'axis', 'component'])))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_tag')
    parser.add_argument('e71_tag')
    args = parser.parse_args(argv)
    return run(args.out_tag, args.e71_tag)


if __name__ == '__main__':
    main()
