"""Q25 nested public-prompt dose study with fixed downstream exposure."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import qk_aggregate_run as ar
import qk_data as data
import qk_prior as prior
import qk_report as report
import qk_run as qr
import syn_confirm as sc
import syn_transfer as st


LABEL, ARM, INIT, WRITE = 'afree', 'qonly', 'native', 'both'
LR, GATE_LR, V_LR = .08, .036, .004
COUNTS = (0, 2, 8, 32, 64)
MODES = ('aligned', 'permuted')
SHUFFLE_SEED_OFFSET = 121825
TABLES = ('runs', 'curves', 'retention')


def validate_options(args):
    assert args.name.isidentifier() and args.source.isidentifier()
    assert args.worlds and len(set(args.worlds)) == len(args.worlds)
    assert 1 <= args.workers <= 6
    assert args.counts and len(set(args.counts)) == len(args.counts)
    assert all(0 <= count <= data.BATCH for count in args.counts)
    assert args.modes and len(set(args.modes)) == len(args.modes)
    assert set(args.modes) <= set(MODES)


def nested_orders(prompts, world):
    """Draw a keep order and an independent donor order for every batch."""
    steps, batch = prompts.shape[:2]
    rng = torch.Generator(device='cpu').manual_seed(world + SHUFFLE_SEED_OFFSET)
    keep, donors = zip(*[(torch.randperm(batch, generator=rng), torch.randperm(batch, generator=rng))
                         for _ in range(steps)], strict=True)
    return torch.stack(keep), torch.stack(donors)


def dose_prompts(prompts, keep_order, donor_order, count):
    """Map each destination B slot to an original B slot in its own batch."""
    slots = torch.arange(prompts.shape[1]).expand_as(keep_order)
    donor_rank = keep_order.argsort(dim=1).gather(1, donor_order)
    shuffled = donor_order[donor_rank >= count].reshape(keep_order[:, count:].shape)
    b_source = slots.scatter(1, keep_order[:, count:], shuffled)
    replay = torch.stack((prompts[..., 0], prompts[..., 1].gather(1, b_source)), dim=-1)
    return replay, b_source


def agreement(original, replay, graph, components):
    """Use the intact public graph for diagnostics after constructing the replay."""
    same_class = torch.zeros_like(graph)
    for a_rows, b_rows in components:
        same_class[a_rows[:, None], b_rows] = True
    a, b = replay.unbind(-1)
    targets = b.numel()
    counts = dict(exact_pair_matches=int((b == original[..., 1]).sum()),
                  class_agreement_matches=int(same_class[a - 71, b - 83].sum()),
                  public_edge_matches=int(graph[a - 71, b - 83].sum()))
    return dict(prompt_targets=targets, **counts,
                **{key.removesuffix('_matches') + '_rate': value / targets for key, value in counts.items()})


def fit_prior(directory, cfg, prompts, A, B, telemetry, u):
    """Use the causal replay recipe and return the fit and tables from its strict reload."""
    started = perf_counter()
    spec = cfg['prior']
    trained, optimizer, updates = prior.fit(prompts, A, B, spec, cfg['seed'])
    applied = prior.condition_tables(A, B, trained, spec)
    path = directory / 'prior_v1.pt'
    state = dict(config=cfg, model=trained.state_dict(), optimizer=optimizer.state_dict(),
                 condition=dict(zip(('A', 'B'), applied, strict=True)),
                 initial_sha256=prior.condition_hash(A, B), trained_sha256=prior.condition_hash(trained.A, trained.B),
                 condition_init_sha256=prior.condition_hash(*applied),
                 step=updates[-1]['step'], targets=updates[-1]['targets'])
    u.save(directory / 'config.json', cfg)
    telemetry.save_state(path, state)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['config'] == cfg and saved['initial_sha256'] == state['initial_sha256']
    assert saved['step'] == len(prompts) and saved['targets'] == prompts.shape[0] * prompts.shape[1]
    reloaded = prior.Tables(A, B)
    reloaded.load_state_dict(saved['model'], strict=True)
    restored_optimizer = prior.make_optimizer(reloaded, spec)
    restored_optimizer.load_state_dict(saved['optimizer'])
    torch.testing.assert_close(restored_optimizer.state_dict(), state['optimizer'], atol=0, rtol=0)
    assert all(int(entry['step'].item()) == saved['step'] for entry in restored_optimizer.state.values())
    assert prior.condition_hash(reloaded.A, reloaded.B) == saved['trained_sha256'] == state['trained_sha256']
    applied = saved['condition']['A'], saved['condition']['B']
    assert (prior.condition_hash(*applied) == prior.condition_hash(*prior.condition_tables(A, B, reloaded, spec))
            == saved['condition_init_sha256'] == state['condition_init_sha256'])
    np.savez_compressed(directory / 'updates.npz',
                        **{key: np.asarray([row[key] for row in updates]) for key in updates[0]})
    u.save(directory / 'events.json', prior.write_events(directory, updates, telemetry))
    forward = saved['targets'] * data.PAIR_WORDS * A.shape[1]
    metrics = dict(prior=spec, version=1, step=saved['step'], auxiliary_targets=saved['targets'],
                   trainable_parameters=A.numel() + B.numel(), auxiliary_forward_mac=forward,
                   auxiliary_train_matmul_mac=3 * forward,
                   initial_sha256=saved['initial_sha256'], trained_sha256=saved['trained_sha256'],
                   condition_init_sha256=saved['condition_init_sha256'], file_sha256=u.sha(path),
                   step_seconds=sum(row['step_seconds'] for row in updates),
                   elapsed_seconds=perf_counter() - started, first_loss=updates[0]['loss'],
                   final_loss=updates[-1]['loss'], final_accuracy=updates[-1]['accuracy'])
    u.save(directory / 'metrics.json', metrics)
    return reloaded, applied, metrics


def condition_for_mode(mode, warmed, trained, aligned, spec, original, seed):
    if mode == 'aligned':
        rows = list(range(data.PAIR_WORDS))
        return aligned, dict(p_a=rows, p_b=rows, seed=None)
    permuted_spec = dict(spec, kind='permuted')
    tables = prior.condition_tables(warmed.A, warmed.B, trained, permuted_spec, prompts=original, seed=seed)
    p_a, p_b, _, _ = prior.relabeling(original, 'permuted', seed)
    assert prior.condition_hash(*tables) == prior.condition_hash(aligned[0][p_a], aligned[1][p_b])
    return tables, dict(p_a=p_a.tolist(), p_b=p_b.tolist(), seed=seed + prior.RELABEL_SEED_OFFSET)


@torch.no_grad()
def verify_start(reference, model, panels):
    """Check every branch's computation and require public Top-1 at step 384."""
    torch.testing.assert_close(model.W, reference.W, atol=0, rtol=0)
    for name, panel in panels.items():
        x = panel['x'].flatten(0, 1)
        ref_gate, ref_logits, ref_attention, _ = ar.agg._read(reference, x, 'probability', 'q', 'native')
        gate, logits, attention, _ = ar.agg._read(model, x, 'probability', 'q', 'native')
        assert not ref_gate.argmax(-1).any() and not gate.argmax(-1).any(), (name, 'public Top-1 at fork')
        torch.testing.assert_close((logits, attention), (ref_logits, ref_attention), atol=0, rtol=0)


def open_archives(u, source_rel, dataset_rel):
    source = st.Archive(u, source_rel, 'v5_qk_run')
    dataset = st.Archive(u, dataset_rel, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(dataset.manifest[key] for key in fields) == (45, data.BATCH, data.WARM, data.MIX,
                                                             data.REVIEW, data.EVAL_ROWS, data.NOISE)
    return source, dataset


def run_world(out, options, record, item, source_cfg, source_rel, dataset_rel, source_sha, dataset_sha):
    import universal as u
    import telemetry

    source, dataset = open_archives(u, source_rel, dataset_rel)
    assert (source.sha, dataset.sha) == (source_sha, dataset_sha)
    world = record['world']
    assert record['dir'] == f'w{world}_{LABEL}' and item['world'] == world
    prefix = 'train/' + record['dir']
    cfg = u.read(source.file(f'{prefix}/config.json'))
    archived = u.read(source.file(f'{prefix}/metrics.json'))
    source_arm, = (arm for arm in source_cfg['arms'] if arm['label'] == LABEL)
    assert cfg == archived['config'] and cfg['world'] == world and cfg['arm'] == source_arm
    assert cfg['seed'] == world + source_cfg['seed_offset'] and cfg['warm'] == source_cfg['warm']
    assert cfg['data'] == source_cfg['data'] and cfg['data_manifest_sha256'] == dataset.sha
    assert cfg['warm_sha256'] == record['warm_sha256'] and archived['step'] == data.STEPS
    assert archived['tokens'] == data.STEPS * data.BATCH
    assert all(archived['checkpoints'][name] == record[name] for name in ar.ENDPOINTS.values())
    assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']] == cfg['data_file_sha256']
    training, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    assert stream == cfg['stream_sha256'] == record['stream_sha256']
    reference, _ = st.load_fork(source, cfg, training)
    assert {key: value for key, value in reference.spec.items() if key != 'write'} == ar.agg.SPEC
    with torch.random.fork_rng(devices=[]):
        warmed = st.core.Head(width=32, cond_width=32, device='cpu', dtype=torch.float32)
    warm = torch.load(source.file(cfg['warm_checkpoint']), map_location='cpu', weights_only=True)
    warmed.load_state_dict(warm['model'], strict=True)
    assert qr.weights_hash(warmed, canonical=True) == warm['canonical_sha256'] == cfg['warm_sha256']
    reference.verify_base(warmed)
    with np.load(source.file(f'{prefix}/updates.npz'), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['step'], np.arange(1, data.STEPS + 1))
        np.testing.assert_array_equal(archive['tokens'], archive['step'] * data.BATCH)
        archive_losses = archive['loss']
        warm_seconds = float(archive['step_seconds'][:data.WARM].sum(dtype=np.float64))

    spec, seed = source_arm['prior'], cfg['seed']
    assert spec['kind'] == 'causal'
    ar.validate_initialization('train', (ARM,), INIT)
    ar.validate_write('train', (ARM,), WRITE)
    assert ar.ARMS[ARM] == ('probability', 'q', 'shared', ('hard',))
    schedule = ar.update_schedule(cfg, LR, GATE_LR, V_LR)
    original = training[0][:data.WARM, :, 42:44].contiguous()
    original_sha = u.digest(original.numpy())
    graph, edge_counts, components = prior.public_graph(original)
    keep_order, donor_order = nested_orders(original, world)
    results = {table: [] for table in (*TABLES, 'exposure')}
    for count in options['counts']:
        directory = out / 'prior' / f'w{world}' / f'count{count:02d}'
        directory.mkdir(parents=True)
        prompts, b_source = dose_prompts(original, keep_order, donor_order, count)
        exposure = dict(world=world, count=count, shuffle_seed=world + SHUFFLE_SEED_OFFSET,
                        intentional_pairs=count * data.WARM, **agreement(original, prompts, graph, components))
        prompt_sha = u.digest(prompts.numpy())
        maps = directory / 'prompt_maps.npz'
        np.savez_compressed(maps, step=np.arange(1, data.WARM + 1), keep_order=keep_order.numpy(),
                            donor_order=donor_order.numpy(), b_source=b_source.numpy(), prompts=prompts.numpy(),
                            public_graph=graph.numpy(), public_edge_counts=edge_counts.numpy())
        replay_cfg = dict(**exposure, version=1, seed=seed, d=source_arm['d'], c=source_arm['c'], prior=spec,
                          warm_sha256=cfg['warm_sha256'], stream_sha256=stream, prompt_sha256=prompt_sha,
                          original_prompt_sha256=original_sha, source_prior_sha256=cfg['prior_checkpoint_sha256'],
                          prompt_source='Public warmup x[..., 42:44] with within-batch B reassignment',
                          maps_file=str(maps.relative_to(out)), maps_sha256=u.sha(maps))
        trained, aligned, fitted = fit_prior(directory, replay_cfg, prompts, warmed.A, warmed.B, telemetry, u)
        if count == data.BATCH:
            assert prompt_sha == original_sha
            assert prior.condition_hash(*aligned) == cfg['condition_init_sha256'], (world, 'full dose replay')
        meta = dict(**exposure, prompt_sha256=prompt_sha, original_prompt_sha256=original_sha,
                    maps_file=replay_cfg['maps_file'], maps_sha256=replay_cfg['maps_sha256'],
                    source_prior_sha256=cfg['prior_checkpoint_sha256'], source_condition_sha=cfg['condition_init_sha256'],
                    prior_file=str((directory / 'prior_v1.pt').relative_to(out)), prior_sha256=fitted['file_sha256'],
                    prior_trained_sha256=fitted['trained_sha256'], prior_auxiliary_targets=fitted['auxiliary_targets'],
                    prior_forward_mac=fitted['auxiliary_forward_mac'],
                    prior_train_matmul_mac=fitted['auxiliary_train_matmul_mac'],
                    prior_final_loss=fitted['final_loss'], prior_final_accuracy=fitted['final_accuracy'])
        results['exposure'].append(dict(**meta, prior_seconds=fitted['step_seconds']))
        for mode in options['modes']:
            tables, transform = condition_for_mode(mode, warmed, trained, aligned, spec, original, seed)
            condition_sha = prior.condition_hash(*tables)
            condition_path = directory / f'condition_{mode}.pt'
            torch.save(dict(mode=mode, condition_sha=condition_sha, prior_sha256=fitted['file_sha256'],
                            original_prompt_sha256=original_sha, transform=transform, A=tables[0], B=tables[1]),
                       condition_path)
            fork = deepcopy(reference)
            with torch.no_grad():
                fork.A.copy_(tables[0])
                fork.B.copy_(tables[1])
            start, _ = ar.new_arm(warmed, fork, seed + 700000, ARM, init=INIT)
            verify_start(reference, start, panels)
            arm_out = out / f'count{count:02d}' / mode
            arm_path = arm_out / f'w{world}' / ARM
            identity = dict(**meta, source=options['source'], label=LABEL, data=cfg['data'], mode=mode,
                            stream_sha256=stream, data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'],
                            condition_sha=condition_sha, condition_file=str(condition_path.relative_to(out)),
                            condition_file_sha256=u.sha(condition_path), arm_dir=str(arm_path.relative_to(out)),
                            start_public_verified=True)
            rows = ar.train_arm(arm_out, u, ARM, source, prefix, cfg, record, warmed, fork, training, panels,
                                schedule, archive_losses, warm_seconds, fitted['step_seconds'], identity,
                                init=INIT, write=WRITE)
            for key, entries in zip(TABLES, rows, strict=True):
                results[key].extend(entries)
    return results, dict(source=source.finish(), dataset=dataset.finish())


def run(args):
    validate_options(args)
    import universal as u
    import telemetry
    import util

    options = vars(args)
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    source_rel = 'v5/' + args.source
    receipts = {}
    for role in ('source', 'dataset'):
        if role == 'source':
            relative = source_rel
        else:
            relative = dataset_rel
        receipt = out / f'access_{role}.json'
        subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', u.registry_id(relative),
                        '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
        receipts[receipt.name] = u.sha(receipt)
        if role == 'source':
            source = st.Archive(u, source_rel, 'v5_qk_run')
            source_cfg = u.read(source.file('config.json'))
            assert source_cfg['data'].isidentifier()
            dataset_rel = 'inputs/' + source_cfg['data']
    checked_source, dataset = open_archives(u, source_rel, dataset_rel)
    assert checked_source.sha == source.sha
    labeled = [r for r in source.manifest['records'] if r['label'] == LABEL]
    records = {r['world']: r for r in labeled}
    items = {r['world']: r for r in dataset.manifest['records']}
    assert len(records) == len(labeled)
    assert len(items) == len(dataset.manifest['records']) and items.keys() == set(dataset.manifest['worlds'])
    assert set(args.worlds) <= records.keys() & items.keys() & set(source_cfg['worlds'])
    prefix_bank = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = sc.copy_sources(out, u, (sys.modules[__name__], ar, ar.agg, st, qr, report, data,
                                            st.core, st.gain, st.latent, prior, prefix_bank, prefix_bank.learn,
                                            sys.modules[st.TopKSAE.__module__], u, util, telemetry))
    settings = dict(options=options, command=[sys.executable, *sys.argv], torch=str(torch.__version__),
                    numpy=np.__version__, device='cpu', deterministic=True, worker_threads=1,
                    source_config=source_cfg, label=LABEL, arm=ARM, init=INIT, write=WRITE, lr=LR,
                    gate_lr=GATE_LR, v_lr=V_LR,
                    schedule='Reuse the source ramp and review freeze through qk_aggregate_run',
                    maps='Zero-based slots within each original batch. b_source maps destination to original B slot',
                    exposure='Counts and rates use all warmup slots. Exact pairs compare token values at the same slot. Class agreement includes unseen edges within intact public components',
                    permutation='The intact public prompt graph defines the relabeling input. p_a and p_b map new rows to old rows',
                    prior_cost='One physical fit per world and count. Each downstream arm is charged its fitted prior step time once')
    u.save(out / 'settings.json', settings)
    finished = {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
            initializer=qr.cpu_setup) as pool:
        futures = {pool.submit(run_world, out, options, records[world], items[world], source_cfg,
                               source_rel, dataset_rel, source.sha, dataset.sha): world for world in args.worlds}
        for future in as_completed(futures):
            world = futures[future]
            finished[world] = future.result()
            progress.write(json.dumps(dict(world=world, status='complete')) + '\n')
    tables = {name: [] for name in (*TABLES, 'exposure')}
    for world in args.worlds:
        results, inputs = finished[world]
        for name, rows in results.items():
            tables[name].extend(rows)
        for role, archive in (('source', source), ('dataset', dataset)):
            checked = inputs[role]
            assert checked['path'] == str(archive.path) and checked['sha256'] == archive.sha
            for name, digest in checked['files'].items():
                assert archive.manifest['files'][name] == digest
                archive.used[name] = digest
    for name, rows in tables.items():
        report.write_csv(out / f'{name}.csv', rows)
    inputs = dict(source=source.finish(), dataset=dataset.finish())
    u.save(out / 'inputs.json', inputs)
    sc.verify_sources(out, u, paths, hashes)
    u.check_files(out, receipts)
    u.seal(out, dict(kind='v5_qk_dose', config=options, inputs=inputs, sources=hashes,
                     access_sha256=receipts, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--counts', type=int, nargs='+', default=COUNTS)
    parser.add_argument('--modes', choices=MODES, nargs='+', default=MODES)
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
