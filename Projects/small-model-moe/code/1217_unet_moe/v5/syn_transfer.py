"""Collect T5 prompt features, independent gradients and finite transfer on CPU.

Run: python v5/syn_transfer.py TAG CONFIG. Snapshot steps count updates
since the start of mix. schema.json describes the coordinates and estimands.
"""
import argparse
from copy import deepcopy
from itertools import combinations
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

import qk_core as core
import qk_data as data
import qk_gain as gain
import qk_latent as latent
import qk_prior as prior
import qk_run as qr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '1216_causal_experts'))
from topk_sae import TopKSAE


CUES = data.PAIR_WORDS ** 2
SITES = ('qk', 'v', 'gate')
PANEL_NAMES = ('old_seen', 'old_held', 'tail_held')


def validate_config(cfg):
    assert cfg.keys() == {'source', 'label', 'worlds', 'steps', 'etas', 'sae_steps', 'seed'}
    assert cfg['source'].isidentifier() and cfg['label'].isidentifier()
    assert cfg['worlds'] and len(cfg['worlds']) == len(set(cfg['worlds']))
    assert cfg['steps'] and cfg['steps'] == sorted(set(cfg['steps']))
    assert all(type(step) is int and 0 < step <= data.MIX for step in cfg['steps'])
    assert cfg['etas'] and len(cfg['etas']) == len(set(cfg['etas']))
    assert all(math.isfinite(eta) and eta > 0 for eta in cfg['etas'])
    assert type(cfg['sae_steps']) is int and cfg['sae_steps'] > 0


def cue_counts(ids):
    return np.bincount(ids.reshape(-1), minlength=CUES)


def split_columns(seen, held, seed, attempts=500):
    """Partition aligned table columns using only visible cue coverage."""
    assert seen.shape == held.shape and seen.shape[1] % 2 == 0
    ids = np.concatenate((seen, held), axis=0)
    total = cue_counts(ids)
    assert (total >= 4).all()
    rng = np.random.default_rng(seed)
    for attempt in range(1, attempts + 1):
        first, second = np.split(rng.permutation(ids.shape[1]), 2)
        first = np.sort(first)
        count = cue_counts(ids[:, first])
        if ((count >= 2) & (total - count >= 2)).all():
            return first, np.sort(second), attempt
    raise AssertionError('no half split with two examples per cue on both sides')


def panel_rows(panel, columns):
    return panel['x'][:, columns].reshape(-1, 45), torch.as_tensor(panel['y'][:, columns].reshape(-1)).long()


def panel_keys(x):
    return data.table_keys(x.numpy()).reshape(x.shape[:-1])


def select_panels(panels, seed):
    old_seen, old_held, tail_held = (panels[name] for name in PANEL_NAMES)
    keys = [panel_keys(panel['x']) for panel in (old_seen, old_held, tail_held)]
    for key in keys:
        np.testing.assert_array_equal(key, np.broadcast_to(key[0], key.shape))
        assert len(np.unique(key[0])) == key.shape[1]
    np.testing.assert_array_equal(keys[0], keys[1])
    seen, held, target_ids = [data.pair_ids(panel['x'].numpy()) for panel in (old_seen, old_held, tail_held)]
    seen_ids, held_ids = np.unique(seen), np.unique(held)
    assert (len(seen_ids), len(held_ids)) == (96, 48)
    assert not np.intersect1d(seen_ids, held_ids).size
    np.testing.assert_array_equal(np.unique(target_ids), held_ids)
    first, second, attempt = split_columns(seen, held, seed)
    support = tuple(torch.cat(parts) for parts in zip(panel_rows(old_seen, first), panel_rows(old_held, first), strict=True))
    source = panel_rows(old_seen, second)
    tail = np.arange(tail_held['x'].shape[1])
    target = panel_rows(tail_held, tail)
    for a, b in combinations((support, source, target), 2):
        assert not np.intersect1d(panel_keys(a[0]), panel_keys(b[0])).size
    return support, source, target, seen_ids, held_ids, dict(support_columns=first, source_columns=second,
                                                              target_columns=tail, split_attempt=attempt)


class CueRows:
    """Flat examples with rows indexed by ascending visible cue ID."""

    def __init__(self, rows, cues):
        self.x, self.y = rows
        ids = data.pair_ids(self.x.numpy())
        np.testing.assert_array_equal(np.unique(ids), cues)
        self.indices = [torch.from_numpy(np.flatnonzero(ids == cue)) for cue in cues]
        self.n = torch.tensor([len(index) for index in self.indices])
        assert (self.n >= 2).all()
        positions = np.searchsorted(cues, ids)
        self.group = torch.from_numpy(positions)

    def histograms(self, prefix):
        hist = {prefix + '_n': self.n}
        for name, ids in (('answer', self.y), ('alias', self.x[:, 40] - 23), ('item', self.x[:, 37] - 39)):
            counts = torch.stack([torch.bincount(ids[index], minlength=16) for index in self.indices])
            hist[prefix + '_' + name + '_hist'] = counts.double() / self.n[:, None]
        return hist


def marginal(model, x, y):
    """Return clean per-example marginal NLL and per-route label log probabilities."""
    log_gate, logits, _ = latent.predict_all(model, x)
    index = y[:, None, None].expand(-1, latent.ROUTES, 1)
    log_y = logits.log_softmax(-1).gather(-1, index).squeeze(-1)
    return -(log_gate + log_y).logsumexp(-1), log_y


def parameter_blocks(model):
    weights = latent._weights(model)
    return dict(qk=(weights['Q'][1:], weights['K'][1:]), v=(weights['V'],),
                gate=tuple(weights[name] for name in latent.CONDITION))


def cue_gradients(model, examples):
    weights = latent._weights(model)
    means, utilities = [], []
    vectors = {site: [] for site in SITES}
    for index in examples.indices:
        loss, log_y = marginal(model, examples.x[index], examples.y[index])
        mean = loss.mean()
        grad = dict(zip(weights, torch.autograd.grad(mean, tuple(weights.values())), strict=True))
        blocks = dict(qk=(grad['Q'][1:], grad['K'][1:]), v=(grad['V'],),
                      gate=tuple(grad[name] for name in latent.CONDITION))
        for site, tensors in blocks.items():
            vectors[site].append(torch.cat([value.reshape(-1) for value in tensors]))
        means.append(mean.detach())
        utilities.append(log_y.detach().mean(0))
    return torch.stack(means), torch.stack(utilities), {site: torch.stack(rows) for site, rows in vectors.items()}


@torch.no_grad()
def target_means(model, target):
    total = torch.zeros(len(target.n), dtype=torch.float64)
    for index in torch.arange(len(target.x)).split(256):
        loss, _ = marginal(model, target.x[index], target.y[index])
        total.index_add_(0, target.group[index], loss)
    return total / target.n


@torch.no_grad()
def intervene(block, gradient, eta, evaluate):
    """Measure a normalized descent step and restore the exact original tensors."""
    norm = gradient.norm()
    assert torch.isfinite(norm)
    if norm == 0:
        return evaluate(), norm, True
    saved = tuple(value.clone() for value in block)
    parts = (gradient / norm).split([value.numel() for value in block])
    try:
        for value, part in zip(block, parts, strict=True):
            value.add_(part.reshape_as(value), alpha=-eta)
        displacement = torch.cat([(value - old).reshape(-1) for value, old in zip(block, saved, strict=True)]).norm()
        torch.testing.assert_close(displacement, norm.new_tensor(eta), atol=1e-12, rtol=1e-10)
        return evaluate(), displacement, False
    finally:
        for value, old in zip(block, saved, strict=True):
            value.copy_(old)


def transfers(model, source_grad, target, etas):
    before = target_means(model, target)
    members = parameter_blocks(model)
    n_source = len(source_grad['qk'])
    after = torch.empty((len(SITES), len(etas), n_source, len(before)), dtype=torch.float64)
    step = torch.empty(after.shape[:-1], dtype=torch.float64)
    zero = torch.empty(step.shape, dtype=torch.bool)
    for s, site in enumerate(SITES):
        for i, g in enumerate(source_grad[site]):
            for j, eta in enumerate(etas):
                after[s, j, i], step[s, j, i], zero[s, j, i] = intervene(
                    members[site], g, eta, lambda: target_means(model, target))
    return dict(target_before=before, target_after=after, gain=before - after,
                actual_step_norm=step, zero_direction=zero)


def fit_features(z, seen, steps, seed):
    """Fit both the SAE and PCA on one row per seen cue."""
    train = z[seen]
    center = train.mean(0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        sae = TopKSAE(32, 128, 4, center)
    initial = deepcopy(sae.state_dict())
    with torch.no_grad():
        random_idx, random_values = sae.encode(z)
        centered = z - center
        fit = centered[seen].double()
        singular, basis = torch.linalg.eigh(fit.T @ fit)
        basis = basis[:, -4:].flip(1).contiguous()
        pivots = basis.abs().argmax(dim=0)
        basis *= basis[pivots, torch.arange(4)].sign()
        pca = centered.double() @ basis
    optimizer = torch.optim.Adam(sae.parameters(), lr=.005)
    trace = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        reconstruction, _, _ = sae(train)
        loss = F.mse_loss(reconstruction, train)
        loss.backward()
        sae.project_grad()
        optimizer.step()
        sae.renorm()
        trace.append(loss.detach())
    with torch.no_grad():
        idx, values = sae.encode(z)
    arrays = dict(z=z, center=center, centered=centered, pca4=pca.float(), pca_basis=basis,
                  pca_eigenvalues=singular[-4:].flip(0), sae_idx=idx, sae_values=values,
                  random_idx=random_idx, random_values=random_values, sae_mse=torch.stack(trace))
    state = dict(seed=seed, step=steps, fit_cues=torch.as_tensor(seen), initial=initial,
                 model=sae.state_dict(), optimizer=optimizer.state_dict())
    return arrays, state


def collect_snapshot(model, train_x, mix_step, examples, seen, held, pair_e, cfg, world, split, folder):
    support, source, target = examples
    counts = cue_counts(data.pair_ids(train_x[data.WARM:data.WARM + mix_step].numpy()))
    np.testing.assert_array_equal(np.flatnonzero(counts), seen)
    with torch.no_grad():
        z = (model.A[:, None] * model.B[None]).flatten(0, 1)
        scores = model.gate.head(z)
        gate = model.gate(z)
        log_gate = gate if model.spec['split'] else gate.log_softmax(-1)
    arrays, sae = fit_features(z, seen, cfg['sae_steps'], cfg['seed'] + world)
    probe = deepcopy(model).double().eval()
    fingerprint = qr.weights_hash(probe)
    loss, utilities, support_grad = cue_gradients(probe, support)
    source_loss, _, source_grad = cue_gradients(probe, source)
    arrays.update(transfers(probe, source_grad, target, cfg['etas']))
    assert qr.weights_hash(probe) == fingerprint
    arrays.update(gate_scores=scores, gate_prior=log_gate.exp(), gate_log_prior=log_gate,
                  support_nll=loss, utilities=utilities, source_nll=source_loss,
                  cue_id=np.arange(CUES), source_cue=seen, target_cue=held, pair_e=pair_e,
                  train_count=counts, site=np.asarray(SITES), eta=np.asarray(cfg['etas']),
                  mix_step=mix_step, global_step=data.WARM + mix_step, **split)
    arrays.update(source.histograms('source'))
    arrays.update(target.histograms('target'))
    arrays.update(support.histograms('support'))
    for site in SITES:
        arrays['support_grad_' + site] = support_grad[site]
        arrays['source_grad_' + site] = source_grad[site]
        arrays['support_grad_norm_' + site] = support_grad[site].norm(dim=-1)
        arrays['source_grad_norm_' + site] = source_grad[site].norm(dim=-1)
    arrays = {key: value.detach().numpy() if torch.is_tensor(value) else np.asarray(value)
              for key, value in arrays.items()}
    assert all(np.isfinite(value).all() for value in arrays.values() if value.dtype.kind in 'fciub')
    np.savez_compressed(folder / f's{mix_step}.npz', **arrays)
    torch.save(sae, folder / f's{mix_step}_sae.pt')


class Archive:
    def __init__(self, u, relative, kind):
        self.u = u
        self.root = u.ROOT / relative
        self.path = self.root / 'manifest.json'
        self.sha = u.sha(self.path)
        self.manifest = u.read(self.path)
        assert self.manifest['kind'] == kind and self.manifest['id'] == u.registry_id(relative)
        self.used = {}

    def file(self, name):
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        digest = self.manifest['files'][name]
        path = self.root / name
        if name not in self.used:
            assert self.u.sha(path) == digest, path
            self.used[name] = digest
        return path

    def finish(self):
        assert self.u.sha(self.path) == self.sha
        self.u.check_files(self.root, self.used)
        return dict(path=str(self.path), sha256=self.sha, files=self.used)


def load_fork(source, cfg, training):
    warm = torch.load(source.file(cfg['warm_checkpoint']), map_location='cpu', weights_only=True)
    condition = torch.load(source.file(cfg['prior_checkpoint']), map_location='cpu', weights_only=True)
    arm = cfg['arm']
    assert (arm['d'], arm['c'], arm['mode'], arm['spec']['read']) == (32, 32, 'gain', 'hard')
    assert arm['spec']['credit'] == 'soft'
    assert source.used[cfg['prior_checkpoint']] == cfg['prior_checkpoint_sha256']
    assert warm['step'] == warm['data_cursor'] == condition['step'] == data.WARM
    assert warm['tokens'] == condition['targets'] == data.WARM * data.BATCH
    for checkpoint in (warm, condition):
        for key in ('world', 'seed', 'stream_sha256', 'd', 'c'):
            expected = arm[key] if key in ('d', 'c') else cfg[key]
            assert checkpoint['config'][key] == expected, key
    assert warm['config']['warm'] == cfg['warm'] and warm['config']['mode'] == 'shared'
    assert condition['config']['prior'] == arm['prior']
    prompts = training[0][:data.WARM, :, 42:44].contiguous().numpy()
    assert condition['config']['prompt_sha256'] == source.u.digest(prompts)
    with torch.random.fork_rng(devices=[]):
        warmed = core.Head(device='cpu', dtype=torch.float32)
    warmed.load_state_dict(warm['model'], strict=True)
    assert qr.weights_hash(warmed, canonical=True) == warm['canonical_sha256'] == cfg['warm_sha256']
    assert condition['config']['warm_sha256'] == cfg['warm_sha256']
    tables = condition['condition']['A'], condition['condition']['B']
    assert prior.condition_hash(*tables) == condition['condition_init_sha256'] == cfg['condition_init_sha256']
    model, state = qr.start_arm(warmed, cfg, prior_tables=tables)
    assert isinstance(model, gain.Gain) and qr.weights_hash(model) == cfg['fork_weight_sha256']
    return model, state


def replay_world(source, dataset, source_cfg, record, item, cfg, folder):
    u = source.u
    world, label = record['world'], cfg['label']
    run_dir = f'train/w{world}_{label}'
    assert record['dir'] == f'w{world}_{label}'
    arm_cfg = u.read(source.file(run_dir + '/config.json'))
    original_arm, = (arm for arm in source_cfg['arms'] if arm['label'] == label)
    assert arm_cfg['arm'] == original_arm and arm_cfg['world'] == world
    assert arm_cfg['seed'] == world + source_cfg['seed_offset'] and arm_cfg['warm'] == source_cfg['warm']
    assert arm_cfg['data'] == source_cfg['data'] and arm_cfg['data_manifest_sha256'] == dataset.sha
    assert arm_cfg['warm_sha256'] == record['warm_sha256']
    filename = f'w{world}.npz'
    assert item['file'] == filename and item['sha'] == dataset.manifest['files'][filename] == arm_cfg['data_file_sha256']
    path = dataset.file(filename)
    training, panels, stream = qr.read_world(path, item['sha'], u)
    assert stream == arm_cfg['stream_sha256'] == record['stream_sha256']
    support, source_rows, target, seen, held, split = select_panels(panels, cfg['seed'] + world)
    examples = (CueRows(support, np.arange(CUES)), CueRows(source_rows, seen), CueRows(target, held))
    with np.load(path, allow_pickle=False) as archive:
        pair_e = archive['pair_e'].reshape(CUES)
        for name, columns in zip(PANEL_NAMES, (split['support_columns'], split['support_columns'],
                                               split['target_columns']), strict=True):
            split[name + '_support_index' if name != 'tail_held' else 'target_index'] = archive[name + '_idx'][:, columns]
        split['source_index'] = archive['old_seen_idx'][:, split['source_columns']]
    model, state = load_fork(source, arm_cfg, training)
    with np.load(source.file(run_dir + '/updates.npz'), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['step'], np.arange(1, data.STEPS + 1))
        np.testing.assert_array_equal(archive['tokens'], archive['step'] * data.BATCH)
        expected = archive['loss'][data.WARM:qr.JOINT]
    losses, snapshots = [], {}
    for number in range(data.WARM + 1, qr.JOINT + 1):
        rates = qr.learning_rates(number, arm_cfg['warm'], arm_cfg['arm'])
        report, _ = qr.update_batch(model, state, *(field[number - 1] for field in training), rates)
        loss = report['loss'].item()
        mix_step = number - data.WARM
        assert loss == expected[mix_step - 1], (world, number, loss, expected[mix_step - 1])
        losses.append(loss)
        if mix_step in cfg['steps']:
            snapshots[mix_step] = deepcopy(model)
    joint_file = run_dir + '/joint.pt'
    joint = torch.load(source.file(joint_file), map_location='cpu', weights_only=True)
    stamp = record['joint']
    assert source.used[joint_file] == stamp['file_sha256']
    assert joint['config'] == arm_cfg and joint['step'] == joint['data_cursor'] == qr.JOINT
    assert joint['tokens'] == qr.JOINT * data.BATCH
    assert qr.weights_hash(model) == joint['weights_sha256'] == stamp['weights_sha256']
    assert qr.weights_hash(model, canonical=True) == joint['canonical_sha256'] == stamp['canonical_sha256']
    torch.testing.assert_close(model.state_dict(), joint['model'], atol=0, rtol=0)
    torch.testing.assert_close(state.state_dict(), joint['optimizer'], atol=0, rtol=0)
    folder.mkdir()
    numbers = np.arange(data.WARM + 1, qr.JOINT + 1)
    np.savez_compressed(folder / 'replay.npz', step=numbers, mix_step=numbers - data.WARM,
                        loss=np.asarray(losses), archived_loss=expected)
    u.save(folder / 'replay.json', dict(world=world, stream_sha256=stream, fork_sha256=arm_cfg['fork_weight_sha256'],
           joint_sha256=stamp['weights_sha256'], snapshots={str(step): qr.weights_hash(m) for step, m in snapshots.items()}))
    rng = torch.random.get_rng_state().clone()
    for step, snapshot in snapshots.items():
        collect_snapshot(snapshot, training[0], step, examples, seen, held, pair_e, cfg, world, split, folder)
        print(world, 'mix step', step, 'collected', flush=True)
    assert torch.equal(torch.random.get_rng_state(), rng)


def run(tag, config_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u
    import util

    assert tag.isidentifier()
    cfg = u.read(config_path)
    validate_config(cfg)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    source_rel, data_rel = 'v5/' + cfg['source'], 'inputs/v5a2'
    flags = [arg for rel in (source_rel, data_rel) for arg in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output',
                    str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    source = Archive(u, source_rel, 'v5_qk_run')
    dataset = Archive(u, data_rel, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    source_cfg = u.read(source.file('config.json'))
    assert source_cfg['data'] == 'v5a2'
    assert (dataset.manifest['span'], dataset.manifest['batch'], dataset.manifest['warm'],
            dataset.manifest['mix'], dataset.manifest['review'], dataset.manifest['eval_rows']) == (
                45, data.BATCH, data.WARM, data.MIX, data.REVIEW, data.EVAL_ROWS)
    records = {r['world']: r for r in source.manifest['records'] if r['label'] == cfg['label']}
    items = {r['world']: r for r in dataset.manifest['records']}
    qr.cpu_setup()
    u.save(out / 'config.json', cfg)
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
           torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
           deterministic=torch.are_deterministic_algorithms_enabled()))
    src = out / 'src'
    src.mkdir()
    prefix_bank = sys.modules[latent.PrefixRouter.__module__]
    modules = (core, data, gain, latent, prior, qr, prefix_bank, prefix_bank.learn,
               sys.modules[TopKSAE.__module__], u, util)
    paths = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]
    hashes = {path.name: u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    with (out / 'progress.txt').open('x', buffering=1) as progress:
        for world in cfg['worlds']:
            replay_world(source, dataset, source_cfg, records[world], items[world], cfg, out / f'w{world}')
            print(world, 'replay and collection verified', flush=True)
            progress.write(f'{world} replay and collection verified\n')
    assert all(u.sha(path) == u.sha(src / path.name) == hashes[path.name] for path in paths)
    inputs = dict(source=source.finish(), dataset=dataset.finish())
    u.save(out / 'inputs.json', inputs)
    u.save(out / 'schema.json', dict(
        cue='Ascending visible cue ID, 12*(x[42]-71)+(x[43]-83). pair_e is archived metadata for posthoc use.',
        split='Aligned old table columns split in half by visible cue support. First-half old_seen and old_held supply support, second-half old_seen supplies sources, all tail_held supplies targets. *_index refers to original panel row IDs.',
        features='z, centered [144,32], pca4 [144,4], gate_scores, gate_prior, gate_log_prior [144,4]. SAE and random idx and values [144,4]. Fit center, PCA basis and SAE use one row per source cue observed in mix through this snapshot. PCA axes have positive largest-magnitude loading.',
        utility='utilities [144,4] is mean log p_route(clean y) on support. support_nll and source_nll use per-example marginal clean NLL before averaging. train_count [144] counts observed mixed-training cues through this snapshot.',
        gradient='support_grad_SITE [144,D] and source_grad_SITE [96,D] are raw mean NLL gradients on separate tables. Flatten order is Q[1:],K[1:]; V; A,B,gate.head.weight,gate.head.bias respectively. Norm arrays use the same cue order.',
        transfer='target_before [48], target_after and gain [site,eta,source,target]. gain = before minus after. actual_step_norm and zero_direction [site,eta,source]. Zero gradients produce an identified no-op. FP64 throughout intervention and target means.',
        histograms='Support, source and target each have answer, alias and item histograms [cue,16], normalized by their own per-cue counts. Support histograms use only first-half old panels and follow cue_id. Source and target follow source_cue and target_cue. IDs start at color 55, alias 23 and item 39 respectively.',
        sae='s*_sae.pt stores the initial and final TopKSAE states, final Adam, seed, step and fitted cue IDs. sae_mse in snapshot records pre-update MSE for each full-batch update.',
        replay='replay.npz records global and mix update numbers and both replayed and sealed FP32 training losses through joint.'))
    u.seal(out, dict(kind='v5_synthetic_transfer', config=cfg, inputs=inputs, sources=hashes))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(args.tag, args.config)
