"""Learn conditioning tables by replaying only the public warmup prompt pairs."""
import hashlib
import json
import math
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qk_core import BETAS, EPS
from qk_data import PAIR_WORDS

FIELDS = {'kind', 'rate', 'temperature', 'coef'}
MODES = ('gain', 'learned', 'shared', 'tied')
RELABEL_KINDS = ('isomorphic', 'permuted')
RELABEL_SEED_OFFSET = 830071


def validate_spec(spec):
    assert spec.keys() == FIELDS and spec['kind'] in ('causal', 'shuffle', 'random', *RELABEL_KINDS)
    assert all(math.isfinite(spec[key]) for key in ('rate', 'temperature', 'coef'))
    assert spec['rate'] > 0 and spec['temperature'] > 0 and 0 <= spec['coef'] <= 1


def recipe_id(spec):
    recipe = {key: spec[key] if key == 'kind' else float(spec[key]) for key in sorted(FIELDS)}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def condition_hash(A, B):
    digest = hashlib.sha256()
    for name, table in (('A', A), ('B', B)):
        array = table.detach().cpu().contiguous().numpy()
        digest.update(json.dumps((name, array.shape, array.dtype.str)).encode() + b'\n')
        digest.update(array.tobytes())
    return digest.hexdigest()


class Tables(nn.Module):
    def __init__(self, A, B):
        super().__init__()
        self.A = nn.Parameter(A.detach().clone())
        self.B = nn.Parameter(B.detach().clone())

    def forward(self, a, temperature):
        return (F.normalize(self.A[a], dim=-1) @ F.normalize(self.B, dim=-1).T) / temperature


def make_optimizer(tables, spec):
    return torch.optim.Adam(tables.parameters(), lr=spec['rate'], betas=BETAS, eps=EPS)


def targets_for(b, kind, generator):
    return b[torch.randperm(len(b), generator=generator)] if kind == 'shuffle' else b


def fit(prompts, A, B, spec, seed):
    """CPU replay of [steps, batch, 2] visible token IDs in their original order."""
    tables = Tables(A, B)
    optimizer = make_optimizer(tables, spec)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    updates = []
    for number, batch in enumerate(prompts, 1):
        started = perf_counter()
        a, b = batch.unbind(-1)
        target = targets_for(b - 83, spec['kind'], generator)
        optimizer.zero_grad(set_to_none=True)
        logits = tables(a - 71, spec['temperature'])
        loss = F.cross_entropy(logits, target)
        loss.backward()
        grad_norm = torch.stack((tables.A.grad.norm(), tables.B.grad.norm()))
        optimizer.step()
        count = len(target)
        updates.append(dict(step=number, targets=number * count, increment=count,
                            lr=optimizer.param_groups[0]['lr'], loss=float(loss.detach()),
                            accuracy=float((logits.argmax(-1) == target).float().mean()),
                            grad_norm_A=float(grad_norm[0]), grad_norm_B=float(grad_norm[1]),
                            step_seconds=perf_counter() - started))
    assert all(np.isfinite(list(row.values())).all() for row in updates)
    return tables, optimizer, updates


def public_graph(prompts):
    """Recover the four six-cycles from the visible public prompt stream."""
    a, b = prompts.reshape(-1, 2).unbind(-1)
    a, b = a - 71, b - 83
    assert ((0 <= a) & (a < PAIR_WORDS) & (0 <= b) & (b < PAIR_WORDS)).all()
    counts = torch.bincount(a * PAIR_WORDS + b, minlength=PAIR_WORDS**2).reshape(PAIR_WORDS, PAIR_WORDS)
    graph = counts > 0
    assert (graph.sum(0) == 2).all() and (graph.sum(1) == 2).all(), 'expected degree two on both prompt sides'
    components = []
    visited = torch.zeros(PAIR_WORDS, dtype=torch.bool)
    for root in range(PAIR_WORDS):
        if visited[root]:
            continue
        left = torch.arange(PAIR_WORDS) == root
        right = graph[left].any(0)
        while True:
            expanded = graph[:, right].any(1)
            if torch.equal(left, expanded):
                break
            left = expanded
            right = graph[left].any(0)
        ai, bi = left.nonzero(as_tuple=True)[0], right.nonzero(as_tuple=True)[0]
        assert len(ai) == len(bi) == 3, 'expected a six-cycle component'
        missing = ~graph[ai[:, None], bi]
        assert (missing.sum(0) == 1).all() and (missing.sum(1) == 1).all()
        components.append((ai, bi[missing.nonzero(as_tuple=True)[1]]))
        visited |= left
    assert len(components) == 4
    return graph, counts, components


def relabeling(prompts, kind, seed):
    """Return new-to-old row permutations and the observed public graph."""
    graph, counts, components = public_graph(prompts)
    rng = torch.Generator(device='cpu').manual_seed(seed + RELABEL_SEED_OFFSET)
    if kind == 'permuted':
        p_a, p_b = (torch.randperm(PAIR_WORDS, generator=rng) for _ in range(2))
    else:
        assert kind == 'isomorphic'
        cycle = torch.randperm(len(components), generator=rng).tolist()
        p_a = torch.empty(PAIR_WORDS, dtype=torch.long)
        p_b = torch.empty_like(p_a)
        for source, destination in zip(cycle, cycle[1:] + cycle[:1], strict=True):
            ai, missing_bi = components[source]
            aj, missing_bj = components[destination]
            order = torch.randperm(len(ai), generator=rng)
            p_a[ai] = aj[order]
            p_b[missing_bi] = missing_bj[order]
        assert (p_a != torch.arange(PAIR_WORDS)).all() and (p_b != torch.arange(PAIR_WORDS)).all()
        assert torch.equal(graph[p_a[:, None], p_b], graph)
    return p_a, p_b, graph, counts


@torch.no_grad()
def condition_tables(A, B, trained, spec, *, prompts=None, seed=None):
    if spec['kind'] in RELABEL_KINDS:
        p_a, p_b, _, _ = relabeling(prompts, spec['kind'], seed)
        causal_a, causal_b = condition_tables(A, B, trained, dict(spec, kind='causal'))
        return causal_a[p_a], causal_b[p_b]
    if spec['kind'] == 'random' or spec['coef'] == 0:
        return A.detach().clone(), B.detach().clone()
    result = []
    for original, learned in ((A, trained.A), (B, trained.B)):
        normalized = learned / learned.square().mean(dim=-1, keepdim=True).sqrt()
        result.append(torch.lerp(original, normalized, spec['coef']))
    assert all(torch.isfinite(table).all() for table in result)
    return tuple(result)


@torch.no_grad()
def write_relabeling(directory, prompts, seed, spec, initial, trained, applied, u):
    p_a, p_b, graph, counts = relabeling(prompts, spec['kind'], seed)
    inv_a, inv_b = p_a.argsort(), p_b.argsort()
    renamed = graph[p_a[:, None], p_b]
    a, b = prompts.reshape(-1, 2).unbind(-1)
    a, b = a - 71, b - 83
    new_a, new_b = inv_a[a], inv_b[b]
    rows = torch.arange(PAIR_WORDS)
    arrays = dict(p_a=p_a.numpy(), p_b=p_b.numpy(), public_graph=graph.numpy(),
                  public_pair_counts=counts.numpy(), renamed_graph=renamed.numpy(),
                  renamed_pair_counts=counts[p_a[:, None], p_b].numpy())
    metrics = {}
    causal = condition_tables(*initial, trained, dict(spec, kind='causal'))
    stages = {
        'trained': ((trained.A, trained.B), (trained.A[p_a], trained.B[p_b])),
        'applied': (causal, applied),
    }
    for name, (original, transformed) in stages.items():
        logits = Tables(*original)(rows, spec['temperature'])
        new_logits = Tables(*transformed)(rows, spec['temperature'])
        torch.testing.assert_close(new_logits, logits[p_a[:, None], p_b], atol=1e-7, rtol=1e-6)
        original_scores, renamed_scores = logits[a], new_logits[new_a]
        aligned_scores = renamed_scores[:, inv_b]
        loss = F.cross_entropy(original_scores, b, reduction='none')
        renamed_loss = F.cross_entropy(renamed_scores, new_b, reduction='none')
        torch.testing.assert_close(renamed_loss, loss, atol=1e-6, rtol=1e-6)
        correct = original_scores.argmax(-1) == b
        aligned_correct = aligned_scores.argmax(-1) == b
        assert torch.equal(correct, aligned_correct)
        metrics[name] = dict(ce=float(loss.double().mean()), renamed_ce=float(renamed_loss.double().mean()),
                             max_example_ce_difference=float((renamed_loss - loss).abs().max()),
                             accuracy=float(correct.double().mean()),
                             renamed_accuracy=float(aligned_correct.double().mean()),
                             renamed_native_argmax_accuracy=float((renamed_scores.argmax(-1) == new_b).double().mean()))
        arrays[name + '_logits'] = logits.numpy()
        arrays[name + '_renamed_logits'] = new_logits.numpy()
    path = directory / 'relabeling_v1.npz'
    np.savez_compressed(path, **arrays)
    kept = int((graph & renamed).sum())
    return dict(file=path.name, sha256=u.sha(path), seed=seed + RELABEL_SEED_OFFSET,
                permutation_direction='new row index to original row index', p_a=p_a.tolist(), p_b=p_b.tolist(),
                public_edges=int(graph.sum()), retained_edges=kept, changed_edges=int(graph.sum()) - kept,
                samples=len(a), scores=metrics, accuracy_ties='Aligned accuracy breaks ties in the original vocabulary order.',
                coordinates=dict(model='original training coordinates', optimizer='original training coordinates',
                                 condition='causal interpolated output, then indexed by p_a and p_b'))


def write_events(directory, updates, telemetry):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = telemetry.Events(directory)
    fields = ('loss', 'accuracy', 'increment', 'lr', 'grad_norm_A', 'grad_norm_B')
    try:
        for row in updates:
            events.log(row['step'], row['targets'], row['increment'], row['loss'], row['lr'])
            for axis in ('step', 'targets'):
                for field in fields:
                    events.tb.add_scalar(f'{axis}/prior_{field}', row[field], row[axis])
    finally:
        events.close()
    checked = telemetry.check_events(directory, updates[-1]['step'], updates[-1]['targets'])
    logged = EventAccumulator(str(directory / 'tensorboard'), size_guidance={'scalars': 0}).Reload()
    for axis in ('step', 'targets'):
        for field in fields:
            scalars = logged.Scalars(f'{axis}/prior_{field}')
            np.testing.assert_array_equal([value.step for value in scalars], [row[axis] for row in updates])
            np.testing.assert_array_equal([value.value for value in scalars],
                                          np.asarray([row[field] for row in updates], dtype=np.float32))
    return checked


def save_replay(directory, cfg, prompts, A, B, telemetry, u):
    """Write one replay and return the conditioning tables from its strict reload."""
    started = perf_counter()
    directory.mkdir()
    spec = cfg['prior']
    replay_cfg = dict(cfg, version=1, prompt_sha256=u.digest(prompts.contiguous().numpy()),
                      prompt_source='Original public warmup, only x[..., 42:44], replayed in batch order')
    u.save(directory / 'config.json', replay_cfg)
    trained, optimizer, updates = fit(prompts, A, B, spec, cfg['seed'])
    initial_hash = condition_hash(A, B)
    trained_hash = condition_hash(trained.A, trained.B)
    applied = condition_tables(A, B, trained, spec, prompts=prompts, seed=cfg['seed'])
    applied_hash = condition_hash(*applied)
    state_path = directory / 'prior_v1.pt'
    state = dict(config=replay_cfg, model=trained.state_dict(), optimizer=optimizer.state_dict(),
                 condition=dict(zip(('A', 'B'), applied, strict=True)), initial_sha256=initial_hash,
                 trained_sha256=trained_hash, condition_init_sha256=applied_hash,
                 step=updates[-1]['step'], targets=updates[-1]['targets'])
    telemetry.save_state(state_path, state)
    saved = torch.load(state_path, map_location='cpu', weights_only=True)
    assert saved['config'] == replay_cfg and saved['initial_sha256'] == initial_hash
    assert saved['step'] == len(prompts) and saved['targets'] == prompts.shape[0] * prompts.shape[1]
    reloaded = Tables(A, B)
    reloaded.load_state_dict(saved['model'], strict=True)
    restored_optimizer = make_optimizer(reloaded, spec)
    restored_optimizer.load_state_dict(saved['optimizer'])
    restored = restored_optimizer.state_dict()
    assert restored['param_groups'] == state['optimizer']['param_groups']
    torch.testing.assert_close(restored['state'], state['optimizer']['state'], atol=0, rtol=0)
    assert all(int(entry['step'].item()) == saved['step'] for entry in restored['state'].values())
    assert condition_hash(reloaded.A, reloaded.B) == saved['trained_sha256'] == trained_hash
    applied = saved['condition']['A'], saved['condition']['B']
    expected = condition_tables(A, B, reloaded, spec, prompts=prompts, seed=cfg['seed'])
    torch.testing.assert_close(applied, expected, atol=0, rtol=0)
    assert condition_hash(*applied) == saved['condition_init_sha256'] == applied_hash
    np.savez_compressed(directory / 'updates.npz',
                        **{key: np.asarray([row[key] for row in updates]) for key in updates[0]})
    u.save(directory / 'events.json', write_events(directory, updates, telemetry))
    forward = saved['targets'] * PAIR_WORDS * A.shape[1]
    report = dict(version=1, prior=spec, step=saved['step'], auxiliary_targets=saved['targets'],
                  trainable_parameters=A.numel() + B.numel(), auxiliary_forward_mac=forward,
                  auxiliary_train_matmul_mac=3 * forward,
                  mac_scope='Logit matrix product and both backward matrix products. Excludes normalization, CE, Adam and indexing.',
                  initial_sha256=initial_hash, trained_sha256=trained_hash, condition_init_sha256=applied_hash,
                  file_sha256=u.sha(state_path), step_seconds=sum(row['step_seconds'] for row in updates),
                  elapsed_seconds=perf_counter() - started, first_loss=updates[0]['loss'],
                  final_loss=updates[-1]['loss'], final_accuracy=updates[-1]['accuracy'])
    if spec['kind'] in RELABEL_KINDS:
        report['relabeling'] = write_relabeling(directory, prompts, cfg['seed'], spec, (A, B), reloaded, applied, u)
    u.save(directory / 'metrics.json', report)
    print(cfg['world'], directory.name, 'prior', spec['kind'], 'targets', report['auxiliary_targets'],
          'loss', report['first_loss'], report['final_loss'], 'accuracy', report['final_accuracy'], flush=True)
    return applied, report
