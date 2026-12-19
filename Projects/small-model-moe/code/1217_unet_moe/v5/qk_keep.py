"""Audit Q72 live endpoints with frozen gate, K and V replacements."""
import argparse
from io import BytesIO
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import meeting_evidence
import qk_aggregate as agg
import qk_certify as cert
import qk_core as core
import qk_data as data
import qk_gain as gain
import qk_latent as latent
import qk_prior as prior
import qk_report as report
import qk_run as qr


WORLDS = range(174801, 174961)
MODES = {'oldknear': 'knear', 'oldzsingle': 'zsingle', 'oldknearfree': 'knearfree'}
DESIGNS = {'knear': ('probability', 'k', 'native', 'both'),
           'zsingle': ('channels', 'k', 'native', 'guard'),
           'knearfree': ('probability', 'k', 'native', 'all')}
STEPS = {'joint': report.JOINT, 'final': report.END}
GATE = ('A', 'B', 'gate.head.weight', 'gate.head.bias')
FROZEN = ('Q', 'Q0', 'K0', 'W')
STATE = {*GATE, *FROZEN, 'K', 'V'}
RULES = range(4)
SIGNS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
NLL_ATOL = 1e-5


def exactly(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


def load_tensor_archive(raw):
    return torch.load(BytesIO(raw), map_location='cpu', weights_only=True)


def verify_endpoint(saved, config, step, digest, reader):
    assert saved['config'] == config and saved['step'] == saved['data_cursor'] == step
    assert saved['tokens'] == step * data.BATCH
    state = saved['model']
    assert state.keys() == STATE
    assert all(value.dtype == torch.float32 and torch.isfinite(value).all() for value in state.values())
    reader.load_state_dict(state, strict=True)
    assert qr.weights_hash(reader) == saved['weights_sha256'] == digest
    assert qr.weights_hash(reader, canonical=True) == saved['canonical_sha256']
    return state


def verify_frozen(reader, warm, joint, final):
    reader.load_state_dict(joint, strict=True)
    reader.verify_base(warm)
    for name in FROZEN:
        exactly(joint[name], final[name])
    for state in (joint, final):
        for name in ('Q', 'K'):
            exactly(state[name][0], torch.ones_like(state[name][0]))


def mixed_state(states, gate_step, k_step, v_step):
    result = dict(states[gate_step])
    result['K'] = states[k_step]['K']
    result['V'] = states[v_step]['V']
    return result


@torch.no_grad()
def score(reader, panel):
    """Use the archived deployed kernel and pass only visible tokens into it."""
    routes, weights = [], []

    def evaluate(model, x, group):
        assert group is None
        _, logits, attention, selected = agg._read(model, x, 'hard', 'k', 'native')
        torch.testing.assert_close(attention.sum(-1), torch.ones_like(attention[:, 0]))
        routes.append(selected.numpy())
        weights.append(attention.numpy())
        return logits, attention

    metrics, raw = qr.score_panel(reader, panel, evaluate_fn=evaluate)
    return metrics, raw['pred'] == panel['y'], np.stack(routes), np.stack(weights)


def verify_metrics(actual, archived):
    for row in actual:
        saved = archived.loc[row['e']]
        assert row['n'] == saved['n'] == data.EVAL_ROWS
        for key in ('accuracy', 'attn_acc', 'attn_mass'):
            np.testing.assert_allclose(row[key], saved[key], atol=1e-12, rtol=0., err_msg=key)
        for key in ('nll', 'risk'):
            np.testing.assert_allclose(row[key], saved[key], atol=NLL_ATOL, rtol=0., err_msg=key)


def endpoint_flags(metrics, warm):
    warm_ok = warm['accuracy'] >= report.BASE_ACC and warm['risk'] <= report.WARM_R
    e0 = metrics[0]
    protected = e0['accuracy'] >= report.BASE_ACC and e0['risk'] <= warm['risk'] + report.PROTECTION_MARGIN
    rare_pass = all(row['accuracy'] >= report.TAIL_ACC and row['risk'] <= report.TAIL_R for row in metrics[1:])
    return dict(warm_ok=bool(warm_ok), e0_warm_protected=bool(warm_ok and protected), all_3_pass=rare_pass)


def events(before, after, reference_route, route):
    assert before.shape == after.shape == reference_route.shape == route.shape
    changed = reference_route != route
    losses = before & ~after
    counts = report.transition_counts(before, after)
    assert counts['before_correct'] - counts['correct_to_wrong'] + counts['wrong_to_correct'] == after.sum()
    return dict(native_joint_correct=counts['before_correct'], correct_to_wrong=counts['correct_to_wrong'],
                wrong_to_correct=counts['wrong_to_correct'], changed_route_n=int(changed.sum()),
                lost_same_route_n=int((losses & ~changed).sum()))


def cue_layout(panels, pairs):
    """Audit rule and seen/held membership independently of model predictions."""
    data.verify_pairs(pairs)
    layout = {}
    for name, held, count in (('old_seen', False, 24), ('old_held', True, 12)):
        panel = panels[name]
        ids = data.pair_ids(panel['x'].numpy())
        assert ids.shape == (len(RULES), data.EVAL_ROWS)
        expected_e = np.broadcast_to(np.arange(len(RULES))[:, None], ids.shape)
        np.testing.assert_array_equal(panel['e'].numpy(), expected_e)
        np.testing.assert_array_equal(pairs['pair_e'].ravel()[ids], expected_e)
        np.testing.assert_array_equal(pairs['pair_held'].ravel()[ids], np.full(ids.shape, held))
        for e in RULES:
            unique, counts = np.unique(ids[e], return_counts=True)
            assert len(unique) == count
            np.testing.assert_array_equal(unique, data.pool(pairs, e, held))
            np.testing.assert_array_equal(counts, np.full(count, data.EVAL_ROWS // count))
        layout[name] = ids
    unique = np.concatenate([np.unique(ids) for ids in layout.values()])
    np.testing.assert_array_equal(np.sort(unique), np.arange(data.PAIR_WORDS**2))
    return layout


def fit_assignment(routes, seen):
    """Return rule-to-route mapping using distinct seen pairs and lexical ties."""
    counts = np.stack([np.bincount(routes[np.unique(ids)], minlength=4) for ids in seen])
    return max(((0, *private) for private in permutations((1, 2, 3))),
               key=lambda order: sum(counts[e, r] for e, r in enumerate(order)))


@torch.no_grad()
def route_grid(reader):
    z = (reader.A[:, None] * reader.B[None]).flatten(0, 1)
    log_gate = reader.gate(z).log_softmax(-1)
    assert torch.isfinite(log_gate).all()
    return log_gate.argmax(-1).numpy()


def assignment_rows(routes, layout, gains, identity):
    order = fit_assignment(routes, layout['old_seen'])
    for e, route in enumerate(order):
        seen, held = (np.unique(layout[name][e]) for name in ('old_seen', 'old_held'))
        place, item = (float(part.double().mean()) for part in gains[route].split((8, 16)))
        place_sign, item_sign = SIGNS[e]
        yield dict(**identity, e=e, route=route,
                   seen_correct=int((routes[seen] == route).sum()), seen_n=len(seen),
                   held_correct=int((routes[held] == route).sum()), held_n=len(held),
                   place_gain_mean=place, item_gain_mean=item,
                   expected_place_sign=place_sign, expected_item_sign=item_sign,
                   place_sign_correct=place_sign * place > 0, item_sign_correct=item_sign * item > 0,
                   signs_correct=place_sign * place > 0 and item_sign * item > 0)


@torch.no_grad()
def analyze(reader, states, panels, layout, pairs, archived, identity):
    panel = panels['old_seen']
    native, assignments, grids = {}, [], []
    for step, state in states.items():
        reader.load_state_dict(state, strict=True)
        measured = score(reader, panel)
        verify_metrics(measured[0], archived.loc[step])
        native[step] = measured
        routes = route_grid(reader)
        np.testing.assert_array_equal(routes[layout['old_seen']], measured[2])
        # Validate held deployment using only x. Held rules are used below for scoring the frozen map.
        for e, x in enumerate(panels['old_held']['x']):
            _, _, _, held_route = agg._read(reader, x, 'hard', 'k', 'native')
            np.testing.assert_array_equal(routes[layout['old_held'][e]], held_route.numpy())
        stamp = dict(identity, step=step)
        assignments.extend(assignment_rows(routes, layout, state['K'], stamp))
        for index, route in enumerate(routes):
            a, b = divmod(index, data.PAIR_WORDS)
            grids.append(dict(**stamp, a_token=a + 71, b_token=b + 83, route=int(route),
                              e=int(pairs['pair_e'][a, b]), held=bool(pairs['pair_held'][a, b])))

    joint = report.JOINT
    _, joint_ok, joint_route, _ = native[joint]
    warm = archived.loc[report.WARM, 0]
    measured_cross = {}
    rows = []
    for g, k, v in product(STEPS.values(), repeat=3):
        if g == k == v:
            metrics, correct, route, attention = native[g]
        else:
            reader.load_state_dict(mixed_state(states, g, k, v), strict=True)
            metrics, correct, route, attention = score(reader, panel)
        np.testing.assert_array_equal(route, native[g][2])
        measured_cross[g, k, v] = attention
        flags = endpoint_flags(metrics, warm)
        for row in metrics:
            e = row['e']
            assert row['n'] == data.EVAL_ROWS == correct[e].size
            rows.append(dict(**identity, gate_step=g, k_step=k, v_step=v, **row, acc=row['accuracy'],
                             **flags, **events(joint_ok[e], correct[e], joint_route[e], route[e])))

    # V cannot affect attention. A gate replacement cannot change attention
    # where the selected route stays the same and the K endpoint is fixed.
    last = report.END
    same_route = joint_route == native[last][2]
    for k in STEPS.values():
        for g in STEPS.values():
            np.testing.assert_array_equal(measured_cross[g, k, joint], measured_cross[g, k, last])
        np.testing.assert_array_equal(measured_cross[joint, k, joint][same_route],
                                      measured_cross[last, k, joint][same_route])
    return rows, assignments, grids


def access(out, u, origins):
    paths = (origins.source_dir, origins.data_dir)
    assets = (origins.source['id'], origins.data['id'])
    assert tuple(u.registry_id(path.as_posix()) for path in paths) == assets
    flags = [word for asset in assets for word in ('--asset', asset)]
    receipt = out / 'access.json'
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt)],
                   cwd=u.REPO, check=True)
    return u.sha(receipt)


def archive_tables(inputs, tag, parent):
    settings = parent['settings']
    cert.cohort(settings['options']['worlds'], WORLDS)
    assert settings['options']['name'] == tag
    recipe = inputs.member(tag, parent, 'src/recipe.json')
    assert inputs.hashes[-1]['sha256'] == parent['recipe_sha256'] == settings['recipe_sha256']
    assert json.loads(recipe) == settings['recipe']
    recipes = {arm['label']: arm for arm in settings['recipe']}
    assert len(recipes) == len(settings['recipe'])
    assert all(recipes[label]['mode'] == mode for label, mode in MODES.items())
    runs = cert.csv_frame(inputs.member(tag, parent, 'runs.csv'))
    curves = cert.csv_frame(inputs.member(tag, parent, 'curves.csv'))
    runs = runs.loc[runs['label'].isin(MODES)].set_index(['world', 'label'], drop=False).sort_index()
    assert set(runs.index) == set(product(WORLDS, MODES))
    mask = curves['label'].isin(MODES) & curves['policy'].eq('live') & curves['panel'].eq('old_seen')
    mask &= curves['step'].isin(report.BOUNDARIES)
    curves = curves.loc[mask].set_index(['world', 'label', 'step', 'e'], verify_integrity=True).sort_index()
    assert set(curves.index) == set(product(WORLDS, MODES, report.BOUNDARIES, RULES))
    assert curves['n'].eq(data.EVAL_ROWS).all() and curves['inference'].eq('hard').all()
    assert curves['tokens'].eq(curves.index.get_level_values('step') * data.BATCH).all()
    assert np.isfinite(curves[list(report.STAT_FIELDS)].to_numpy()).all()
    return recipes, runs, curves


def read_world(inputs, origins, world, u):
    item = origins.data_rows[world]
    name, digest = item['file'], item['sha']
    assert name == f'w{world}.npz' and digest == origins.data_binding['files'][name]
    relative = origins.data_dir / name
    raw = inputs.read(relative, 'world', digest)
    _, panels, stream = qr.read_world(inputs.root / relative, digest, u)
    with np.load(BytesIO(raw), allow_pickle=False) as saved:
        pairs = {key: saved[key] for key in ('class_a', 'class_b', 'pair_e', 'pair_held', 'pair_perm')}
    return panels, cue_layout(panels, pairs), pairs, stream


def load_arm(inputs, tag, parent, origins, world, label, recipe, runs, stream):
    prefix = f'w{world}/{label}'
    evidence = cert.check_state(inputs, tag, parent, runs, prefix)
    identity = evidence['identity']
    origins.check(identity)
    assert (identity['world'], identity['label'], identity['mode']) == (world, label, MODES[label])
    assert evidence['recipe'] == recipe and identity['stream_sha256'] == stream
    config = {key: evidence[key] for key in ('identity', 'recipe', 'source_config', 'train_read', 'parts', 'init', 'write', 'alphas')}
    expected = DESIGNS[recipe['mode']]
    assert tuple(config[key] for key in ('train_read', 'parts', 'init', 'write')) == expected
    assert config['alphas'] == parent['settings']['alphas']
    source = origins.source_rows[world, identity['source_label']]
    member = f"train/{source['dir']}/config.json"
    cfg = inputs.document(origins.source_dir / member, 'upstream_config', origins.source_binding['files'][member])
    assert config['source_config'] == cfg and (cfg['arm']['d'], cfg['arm']['c']) == (32, 32)
    for key in ('train_read', 'parts', 'init', 'write'):
        assert runs[key].eq(config[key]).all()
    warm_path, prior_path = cfg['warm_checkpoint'], cfg['prior_checkpoint']
    warm_saved = load_tensor_archive(inputs.read(origins.source_dir / warm_path, 'warm', identity['warm_file_sha256']))
    assert warm_saved['step'] == warm_saved['data_cursor'] == report.WARM
    assert warm_saved['tokens'] == report.WARM * data.BATCH
    warm = core.Head(32, 32, device='cpu', dtype=torch.float32)
    warm.load_state_dict(warm_saved['model'], strict=True)
    assert qr.weights_hash(warm) == warm_saved['weights_sha256']
    assert qr.weights_hash(warm, canonical=True) == warm_saved['canonical_sha256'] == identity['warm_sha256']
    prior_saved = load_tensor_archive(inputs.read(origins.source_dir / prior_path, 'prior', identity['prior_sha256']))
    assert prior_saved['config']['world'] == world and prior_saved['config']['stream_sha256'] == stream
    assert prior.condition_hash(prior_saved['condition']['A'], prior_saved['condition']['B']) == identity['condition_sha256']
    reader = gain.Gain(warm, agg.SPEC, cfg['seed'] + 700000, mode='gain').eval().requires_grad_(False)
    states, endpoint_files = {}, {}
    for mark, step in STEPS.items():
        stamp = evidence['endpoints'][mark]
        name = f'{prefix}/{mark}.pt'
        saved = load_tensor_archive(inputs.member(tag, parent, name))
        states[step] = verify_endpoint(saved, config, step, stamp['live_sha256'], reader)
        endpoint_files[f'{mark}_file'] = f'analysis/{tag}/{name}'
        endpoint_files[f'{mark}_file_sha256'] = stamp['live_file_sha256']
        endpoint_files[f'{mark}_weights_sha256'] = stamp['live_sha256']
    verify_frozen(reader, warm, states[report.JOINT], states[report.END])
    return reader, states, dict(identity, archive=tag, **endpoint_files)


def snapshot_sources(inputs, out, u):
    prefix = sys.modules[latent.PrefixRouter.__module__]
    script = Path(__file__).resolve()
    modules = (agg, cert, core, data, gain, latent, prior, report, qr, meeting_evidence, prefix, prefix.learn, u)
    paths = (script, script.with_name('test_qk_keep.py'), *(Path(m.__file__).resolve() for m in modules))
    source = out / 'src'
    source.mkdir()
    hashes = {}
    for path in paths:
        raw = inputs.read(path, 'source')
        with (source / path.name).open('xb') as handle:
            handle.write(raw)
        hashes[path.name] = inputs.hashes[-1]['sha256']
    u.check_files(source, hashes)
    return hashes


def run(tag, archive):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert tag.isidentifier() and archive.isidentifier() and tag != archive
    inputs = cert.AuditInputs(u.ROOT)
    parent = inputs.parent(archive)
    assert parent['kind'] == 'v5_qk_tournament'
    origins = cert.Origins(inputs, parent)
    assert origins.source['steps'] == data.STEPS and origins.source['panel_order'] == list(qr.PANELS)
    assert set(WORLDS) <= set(origins.data_rows)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = access(out, u, origins)
    for name, digest in parent['sources'].items():
        member = f'src/{Path(name).name}'
        assert parent['files'][member] == digest
        inputs.member(archive, parent, member)
    recipes, runs, curves = archive_tables(inputs, archive, parent)
    qr.cpu_setup()
    rows, assignment, routes = [], [], []
    for world in WORLDS:
        panels, layout, pairs, stream = read_world(inputs, origins, world, u)
        for label in MODES:
            reader, states, identity = load_arm(inputs, archive, parent, origins, world, label, recipes[label],
                                                 runs.loc[(world, label)], stream)
            crossed, fitted, grid = analyze(reader, states, panels, layout, pairs, curves.loc[(world, label)], identity)
            rows.extend(crossed)
            assignment.extend(fitted)
            routes.extend(grid)
    units = len(WORLDS) * len(MODES)
    assert len(rows) == units * 8 * 4 and len(assignment) == units * 2 * 4
    assert len(routes) == units * 2 * data.PAIR_WORDS**2
    for name, table in (('cross', rows), ('assignment', assignment), ('routes', routes)):
        report.write_csv(out / f'{name}.csv', table)
    sources = snapshot_sources(inputs, out, u)
    settings = dict(archive=archive, worlds=list(WORLDS), modes=MODES, endpoints=STEPS,
                    device='cpu', torch=str(torch.__version__), numpy=np.__version__, nll_atol=NLL_ATOL,
                    evaluation='Deployed hard K-only read on all old_seen examples. Loss uses the original expected noisy-label NLL; accuracy uses clean answers.',
                    swaps='Use live endpoint tensors. Gate step supplies A, B and the affine gate. Compare K and V at gate_step 768 to hold joint routing fixed.',
                    transitions='Counts compare each intervention to native joint on the same examples. Lost same route counts correct-to-wrong events with unchanged route ID.',
                    thresholds=dict(tail_acc=report.TAIL_ACC, tail_risk=report.TAIL_R, base_acc=report.BASE_ACC,
                                    warm_risk=report.WARM_R, protection_margin=report.PROTECTION_MARGIN),
                    protection='Score common protection separately at each crossed endpoint against archived warm. No inference about intermediate review checks.',
                    assignment='Fit independently at each endpoint on 96 distinct old_seen pairs. Fix route 0 and maximize correct pairs with lexicographic ties. Evaluate the frozen assignment on 48 distinct old_held pairs. Rule IDs and targets are offline only.',
                    signs='Judge the signs of the arithmetic means of K gain entries 0:8 and 8:24 for the route assigned to each rule. Zero fails either expected sign.')
    for item in inputs.hashes:
        assert u.sha(inputs.root / item['file']) == item['sha256'], item['file']
    assert u.sha(out / 'access.json') == receipt
    u.save(out / 'settings.json', settings)
    u.save(out / 'inputs.json', inputs.hashes)
    u.seal(out, dict(kind='v5_qk_keep', settings=settings, inputs=inputs.hashes, sources=sources, access_sha256=receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    print(f'{units} world-arm pairs checked across joint and final endpoints')
    print(f'{len(rows)} crossed rows, {len(assignment)} assignments, {len(routes)} cue-pair routes')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('archive')
    args = parser.parse_args(argv)
    return run(args.tag, args.archive)


if __name__ == '__main__':
    main()
