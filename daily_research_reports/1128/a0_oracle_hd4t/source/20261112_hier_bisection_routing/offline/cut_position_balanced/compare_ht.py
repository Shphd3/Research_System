"""Re-cut the frozen HT inputs using all eligible spectral boundaries."""
from pathlib import Path
import json

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
import torch

from measure import accumulate, bands, concentration, concentration_rows, load_counts
from teacher import R, dump, sha
from tree import SEED, cooc, target_paths

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent
WIDTH = 30000
CHUNK = 32768


def load(path):
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False)


def spectral_order(local, group, seed):
    degree = np.asarray(local.sum(1)).ravel()
    scale = sparse.diags(np.maximum(degree, 1e-12) ** -.5, format='csr')
    operator = scale @ local @ scale
    if not operator.nnz or len(group) <= 2:
        return np.sort(group)
    start = np.random.default_rng(seed).normal(size=len(group)).astype(np.float32)
    _, vectors = eigsh(operator, k=2, which='LA', v0=start, tol=2e-4)
    axis = vectors[:, 0]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    return group[np.lexsort((group, axis))]


def cut_profile(graph):
    """Undirected weight cut by every boundary, via edge endpoints."""
    size = graph.shape[0]
    delta = np.zeros(size + 1, dtype=np.float64)
    for start in range(0, size, 512):
        stop = min(start + 512, size)
        chunk = graph[start:stop]
        row = np.repeat(np.arange(start, stop, dtype=np.int32), np.diff(chunk.indptr))
        select = chunk.indices > row
        first, last = row[select], chunk.indices[select]
        weight = chunk.data[select]
        delta += np.bincount(first + 1, weights=weight, minlength=size + 1)
        delta -= np.bincount(last + 1, weights=weight, minlength=size + 1)
    return np.cumsum(delta)


def lookup_order(order, device):
    index = torch.full((WIDTH,), len(order), dtype=torch.long, device=device)
    index[torch.as_tensor(order, device=device)] = torch.arange(len(order), device=device)
    return index


def position_profile(index, dev_i, score, incoming, size):
    # Scores are nonnegative. Each position has a first boundary at which
    # left >= right, after which the position always takes the left child.
    histogram = torch.zeros(size + 1, dtype=torch.long, device=incoming.device)
    for ids in incoming.split(CHUNK):
        keys = index[dev_i[ids].long()]
        order, perm = keys.sort(dim=1, stable=True)
        values = score[ids].gather(1, perm).masked_fill(order == size, 0)
        prefix = values.cumsum(1, dtype=torch.float64)
        total = prefix[:, -1]
        crosses = (2 * prefix >= total[:, None]).to(torch.int8).argmax(1)
        threshold = order.gather(1, crosses[:, None]).flatten() + 1
        threshold[total == 0] = 0
        histogram += torch.bincount(threshold, minlength=size + 1)
    return (len(incoming) - histogram.cumsum(0)).cpu().numpy()


def split_positions(index, dev_i, score, incoming, size, cut):
    go_right = []
    for ids in incoming.split(CHUNK):
        loc = index[dev_i[ids].long()]
        value = score[ids]
        left = value.masked_fill(loc >= cut, 0).sum(1, dtype=torch.float64)
        right = value.masked_fill((loc < cut) | (loc == size), 0).sum(1, dtype=torch.float64)
        go_right.append(right > left)
    go_right = torch.cat(go_right)
    return incoming[~go_right], incoming[go_right]


def edge_stats(graph, left, right):
    group = np.r_[left, right]
    local = graph[group][:, group]
    total = float(local.data.sum(dtype=np.float64) / 2)
    cut = float(local[:len(left), len(left):].data.sum(dtype=np.float64))
    return {'cut_weight': cut, 'node_edge_weight': total, 'cut_fraction': cut / total if total else None}


def build(variant, graph, active, rare, weights, dev_i, dev_v):
    device = dev_i.device
    score = dev_v.float() * torch.as_tensor(weights, device=device)[dev_i.long()]
    leaf = np.full(WIDTH, -1, dtype=np.int64)
    nodes = []

    def descend(group, unplaced, incoming, level, node):
        if level == 4:
            leaf[group] = node
            leaf[unplaced] = node
            return
        local = graph[group][:, group]
        seed = SEED + (1 << level) - 1 + node
        order = spectral_order(local, group, seed)
        position = lookup_order(order, device)
        size = len(order)
        min_atoms = 1 << (3 - level)
        candidates = np.arange(min_atoms, size - min_atoms + 1)
        right_count = position_profile(position, dev_i, score, incoming, size)
        feasible = candidates[(20 * right_count[candidates] >= 9 * len(incoming)) &
                              (20 * right_count[candidates] <= 11 * len(incoming))]
        if not len(feasible):
            best = float(np.min(np.abs(right_count[candidates] / len(incoming) - .5))) if len(candidates) and len(incoming) else None
            raise ValueError(f'{variant} level={level} node={node}: no admissible cut (best imbalance={best})')
        ordered = graph[order][:, order]
        cuts = cut_profile(ordered)
        cut = int(feasible[np.argmin(cuts[feasible])])
        left, right = order[:cut], order[cut:]
        positions = split_positions(position, dev_i, score, incoming, size, cut)
        assert len(positions[1]) == right_count[cut], (variant, level, node)
        if len(unplaced):
            edges = graph[unplaced]
            right_nearer = np.asarray(edges[:, right].sum(1)).ravel() > np.asarray(edges[:, left].sum(1)).ravel()
            rare_by_side = (unplaced[~right_nearer], unplaced[right_nearer])
        else:
            rare_by_side = (unplaced, unplaced)
        stat = edge_stats(graph, left, right)
        assert np.isclose(stat['cut_weight'], cuts[cut], rtol=1e-9, atol=1e-7), (stat['cut_weight'], cuts[cut])
        row = dict(level=level, node=node, seed=seed, candidates=len(candidates), admissible=len(feasible),
                   cut_index=cut, dev_positions=len(incoming), dev_right=len(positions[1]),
                   dev_right_ratio=len(positions[1]) / len(incoming), **stat)
        nodes.append(row)
        print(variant, level, node, f"DEV {row['dev_right_ratio']:.5f}", f"eligible {len(feasible)}", flush=True)
        del local, ordered, cuts, position
        for side, child in enumerate((left, right)):
            descend(child, rare_by_side[side], positions[side], level + 1, node * 2 + side)

    descend(active, rare, torch.arange(len(dev_i), device=device), 0, 0)
    return leaf, sorted(nodes, key=lambda row: (row['level'], row['node']))


def nodes_a(graph, leaf, active):
    rows = []
    for level in range(4):
        parent = leaf[active] >> (4 - level)
        child = (leaf[active] >> (3 - level)) & 1
        for node in range(1 << level):
            left = active[(parent == node) & (child == 0)]
            right = active[(parent == node) & (child == 1)]
            rows.append(dict(level=level, node=node, **edge_stats(graph, left, right)))
    return rows


def composition(leaf, weight, bin_id):
    out = []
    for level in range(1, 5):
        for node in range(1 << level):
            mask = (leaf >= 0) & ((leaf >> (4 - level)) == node)
            freq = np.bincount(bin_id[mask] + 1, minlength=11)
            out.append(dict(level=level, node=node, atoms=int(mask.sum()),
                            scored_atoms=int((mask & (weight > 0)).sum()),
                            unclassified=int(freq[0]), bins=freq[1:].tolist()))
    return out


@torch.no_grad()
def route_counts(cache, leaf, weights, device, concentration_required=False, bin_id=None):
    # Map excluded atoms to a safe index at the routing interface. Their
    # weight is zero; the saved tree keeps them explicitly outside the tree.
    tree = {'leaf': torch.as_tensor(np.maximum(leaf, 0), device=device),
            'weight': torch.as_tensor(weights, device=device)}
    count = torch.zeros(30, dtype=torch.long, device=device)
    joint = torch.zeros((WIDTH, 30), dtype=torch.long, device=device) if concentration_required else None
    for ix, values in zip(cache['indices'].split(16384), cache['values'].split(16384)):
        ix, values = ix.to(device), values.to(device)
        path = target_paths(ix, values, tree)
        count += load_counts(path)
        if joint is not None:
            joint += accumulate(ix, values, path)
    rows = concentration_rows(concentration(joint, count), bin_id) if joint is not None else None
    return count.cpu().numpy(), rows


def add_load(nodes, values, split):
    at = 0
    for level in range(4):
        for node in range(1 << level):
            left, right = map(int, values[at:at + 2])
            row = nodes[(1 << level) - 1 + node]
            row[f'{split}_observed_positions'] = left + right
            row[f'{split}_observed_right'] = right
            row[f'{split}_observed_right_ratio'] = right / (left + right) if left + right else None
            at += 2


def main():
    device = torch.device('cuda')
    assert 'MIG' in torch.cuda.get_device_name(device), torch.cuda.get_device_name(device)
    input_dir = R / 'data'
    dev = load(input_dir / 'DEV_bf16_codes.pt')
    ev = load(input_dir / 'EVAL_codes.pt')
    p_dev = load(input_dir / 'frozen.pt')['p']
    bin_tensor = bands(p_dev.to(device))
    bin_id = bin_tensor.cpu().numpy()
    frozen_path = PARENT / 'ht_tree.pt'
    baseline = json.loads((PARENT / 'ht_eval.json').read_text())
    assert sha(frozen_path) == baseline['tree_sha256']
    frozen = load(frozen_path)
    weight = frozen['weight'].numpy()
    raw, _ = cooc(dev['indices'].numpy(), dev['values'].numpy(), WIDTH)
    occurrence = raw.diagonal().copy()
    raw.setdiag(0)
    raw.eliminate_zeros()
    diag = sparse.diags((np.maximum(occurrence, 1) ** -.5).astype(np.float32), format='csr')
    graph = (diag @ raw @ diag).tocsr()
    del raw
    print('normalized graph ready', graph.nnz, 'on', torch.cuda.get_device_name(device), flush=True)
    dev_i, dev_v = (dev[key].to(device) for key in ('indices', 'values'))
    results = {}
    for variant in ('A', 'B', 'Bprime'):
        excluded = bin_id == 9 if variant == 'Bprime' else np.zeros(WIDTH, dtype=bool)
        active = np.flatnonzero((occurrence >= 20) & ~excluded)
        rare = np.flatnonzero((occurrence < 20) & ~excluded)
        weights = weight.copy()
        weights[excluded] = 0
        if variant == 'A':
            leaf = frozen['leaf'].numpy()
            nodes = nodes_a(graph, leaf, active)
        else:
            try:
                leaf, nodes = build(variant, graph, active, rare, weights, dev_i, dev_v)
            except ValueError as exc:
                results[variant] = dict(status='infeasible', reason=str(exc))
                dump(OUT / f'HT_{variant}.json', results[variant])
                print(exc, flush=True)
                continue
            torch.save({'leaf': torch.from_numpy(leaf), 'weight': torch.from_numpy(weights)}, OUT / f'HT_{variant}_tree.pt')
        dev_counts, _ = route_counts(dev, leaf, weights, device)
        ev_counts, rows = route_counts(ev, leaf, weights, device, True, bin_tensor)
        add_load(nodes, dev_counts, 'dev')
        add_load(nodes, ev_counts, 'eval')
        if variant == 'A':
            assert ev_counts.tolist() == baseline['load']
            for x, y in zip(rows, baseline['rows']):
                np.testing.assert_allclose(x['median'], y['median'], atol=1e-10, rtol=0)
        data = dict(status='complete', variant=variant, rows=rows, nodes=nodes,
                    composition=composition(leaf, weights, bin_id), dev_positions=len(dev_i),
                    eval_positions=len(ev['indices']), excluded_atoms=int(excluded.sum()),
                    rare_atoms=len(rare), spectrum_atoms=len(active), frozen_a_sha256=baseline['tree_sha256'])
        results[variant] = data
        dump(OUT / f'HT_{variant}.json', data)
        print(variant, 'EVAL overall', rows[0]['median'][-1], flush=True)
    dump(OUT / 'ht_compare.json', results)


if __name__ == '__main__':
    main()
