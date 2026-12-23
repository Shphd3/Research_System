"""Compare loose and retrieval-matched A/C panels on the past E70 stream."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e100_signal as signal
import lex_pairs
import lex_triples as triples


u, e70 = signal.u, signal.e70
STEPS = (512, 1024, 1536, 2048)
MODES = ('loose', 'strict')
WINDOW_ROWS = 16384
SEED = 10011
QUOTAS = (144, 120, 96, 72, 48, 24)
SMALL = 24
WIDTH = 60
LAYERS = (4, 5)


def strict_cells(words, groups):
    """Read the A and C supports of each exact xy, position-bin, nx cell."""
    records = triples.candidate_records(words, np.arange(len(words)), groups, WIDTH)
    kinds, starts = np.unique(records >> triples.LINE_POS_BITS, return_index=True)
    bounds = np.r_[starts, len(records)]
    a_keys = kinds[kinds % triples.KINDS == 0]
    c_keys = kinds[kinds % triples.KINDS == 2] - 2
    supported = np.intersect1d(a_keys, c_keys, assume_unique=True)
    blocks = {}
    for key, a, c in zip(supported, np.searchsorted(kinds, supported),
                         np.searchsorted(kinds, supported + 2), strict=True):
        cell = int(key) // triples.KINDS
        xy = cell // (triples.COUNT_BASE * triples.POSITION_BINS)
        pair = tuple((records[bounds[i]:bounds[i + 1]] & triples.LINE_POS_MASK).astype(np.int64)
                     for i in (a, c))
        blocks.setdefault(xy, []).append(pair)
    return blocks


def vocabulary_partition(groups, occurrence, rng):
    """Separate adjacent frequency ranks of common IDs and shuffle tail IDs."""
    common = np.flatnonzero(groups < 2)
    tail = rng.permutation(np.flatnonzero(groups >= 2))
    common = common[np.lexsort((common, -occurrence[common]))]
    membership = np.empty(len(groups), dtype=np.uint8)
    for i, ids in enumerate((common, tail)):
        paired = ids[:len(ids) // 2 * 2].reshape(-1, 2)
        flips = rng.integers(0, 2, size=len(paired), dtype=np.uint8)
        membership[paired[:, 0]] = flips
        membership[paired[:, 1]] = 1 - flips
        if len(ids) % 2:
            membership[ids[-1]] = i
    return membership


def round_robin(keys, rng):
    """Visit one shuffled xy per current token before returning to that token."""
    by_x = {}
    for x, y in keys:
        by_x.setdefault(x, []).append(y)
    order = rng.permutation(sorted(by_x))
    queues = {x: iter(rng.permutation(by_x[x])) for x in order}
    while queues:
        for x in tuple(queues):
            y = next(queues[x], None)
            if y is None:
                del queues[x]
            else:
                yield int(x), int(y)


def draw_fold(blocks, membership, fold, used_docs, rng, cap):
    vocab = len(membership)
    keys = [divmod(key, vocab) for key in blocks]
    ordered = list(round_robin([(x, y) for x, y in keys if membership[x] == membership[y] == fold], rng))
    used_y, unique, deferred = set(), [], []

    def take(x, y):
        best = None
        for a, c in blocks[x * vocab + y]:
            pair = signal.closest_pair(a >> 8, a & 255, c >> 8, c & 255, used_docs)
            if pair is not None:
                candidate = (abs(pair[1] - pair[3]), *pair)
                if best is None or candidate < best:
                    best = candidate
        if best is not None:
            ad, ap, cd, cp = best[1:]
            used_docs.update((ad, cd))
            return (ad, ap, cd, cp)
        return None

    for x, y in ordered:
        if y in used_y:
            deferred.append((x, y))
            continue
        pair = take(x, y)
        if pair is not None:
            unique.append(pair)
            used_y.add(y)
            if len(unique) == cap:
                return unique
    for x, y in deferred:
        pair = take(x, y)
        if pair is not None:
            unique.append(pair)
            if len(unique) == cap:
                break
    return unique


def pack_panel(words, index, picks, membership, first_row, seed, attempt):
    fields = [np.asarray(fold, dtype=np.int64).T for fold in picks]
    docs = np.concatenate([part[[0, 2]] for part in fields])
    pos = np.concatenate([part[[1, 3]] for part in fields])
    return dict(window_row=docs, stream_row=docs + first_row, position=pos, token_rows=words[docs],
                index=index[docs], current=words[docs, pos], target=words[docs, pos + 1], seed=np.int64(seed),
                partition_attempt=np.int64(attempt), vocabulary_fold=membership, group_names=np.asarray(signal.GROUPS))


def audit_panel(panel, words, index, groups, first_row, mode):
    docs, pos = panel['window_row'], panel['position']
    x, y = panel['current'], panel['target']
    n = docs.shape[1]
    assert docs.shape == pos.shape == (4, n) and np.unique(docs).size == 4 * n
    assert ((0 <= docs) & (docs < len(words))).all() and ((0 <= pos) & (pos < words.shape[1] - 1)).all()
    for actual, expected in ((panel['stream_row'], docs + first_row), (panel['index'], index[docs]),
                             (panel['token_rows'], words[docs]), (x, words[docs, pos]), (y, words[docs, pos + 1])):
        np.testing.assert_array_equal(actual, expected)
    pairs = np.stack((x, y), axis=-1)
    np.testing.assert_array_equal(pairs[::2], pairs[1::2])
    assert len(np.unique(pairs[::2].reshape(-1, 2), axis=0)) == 2 * n
    assert not np.intersect1d(pairs[:2].ravel(), pairs[2:].ravel()).size
    np.testing.assert_array_equal(panel['vocabulary_fold'][pairs], np.broadcast_to(np.arange(4)[:, None, None] // 2, pairs.shape))
    assert (groups[y] >= 2).all()
    nx, ny, nxy, _ = (item.reshape(docs.shape) for item in triples.prefix_counts(
        panel['token_rows'].reshape(docs.size, -1), pos.ravel(), x.ravel(), y.ravel()))
    assert (ny[::2] == 0).all() and (nxy[1::2] >= 1).all()
    bins = (pos - lex_pairs.FIRST) // WIDTH
    if mode == 'strict':
        assert ((lex_pairs.FIRST <= pos) & (pos < lex_pairs.END)).all()
        assert (groups[x] < 2).all() and (nx >= 1).all()
        assert (ny[1::2] == 1).all() and (nxy[1::2] == 1).all()
        np.testing.assert_array_equal(nx[::2], nx[1::2])
        np.testing.assert_array_equal(bins[::2], bins[1::2])
    return dict(nx=nx, ny=ny, nxy=nxy, position_bin=bins)


def balance_key(picks, words, quota):
    profiles, unique = [], []
    for fold in picks:
        a_doc, a_pos, _, _ = np.asarray(fold[:quota], dtype=np.int64).T
        _, counts = np.unique(words[a_doc, a_pos], return_counts=True)
        profiles.append(np.pad(np.sort(counts)[::-1], (0, quota - len(counts))))
        unique.append(np.unique(words[a_doc, a_pos + 1]).size)
    # Vocabulary identities are disjoint, so compare sorted sample-count profiles.
    imbalance = int(np.abs(profiles[0] - profiles[1]).sum())
    return min(unique), sum(unique), -imbalance


def select_panel(words, index, groups, *, first_row, mode, seed=SEED, quotas=QUOTAS):
    """Choose a panel from an already seen window. Return panel and coverage receipt.

    Strict coverage is the maximum reached across the recorded search, capped
    at the requested quota. A panel is absent when the smallest quota fails.
    """
    assert mode in MODES
    if mode == 'loose':
        panel = signal.select_panel(words, index, groups, first_row=first_row, seed=seed, pairs_per_fold=quotas[0])
        panel.update(audit_panel(panel, words, index, groups, first_row, mode))
        return panel, dict(requested=quotas[0], selected=quotas[0])

    blocks = strict_cells(words, groups)
    occurrence = np.bincount(words[:, :-1].ravel(), minlength=len(groups))
    rng = np.random.default_rng(seed)
    best, best_key = None, None
    coverage = []
    for attempt in range(1, signal.PARTITIONS + 1):
        membership = vocabulary_partition(groups, occurrence, rng)
        used_docs = set()
        picks = [None, None]
        for fold in rng.permutation(2):
            picks[fold] = draw_fold(blocks, membership, fold, used_docs, rng, quotas[0])
        sizes = [len(fold) for fold in picks]
        coverage.append(sizes)
        quota = next((n for n in quotas if n <= min(sizes)), 0)
        if quota:
            key = (quota, *balance_key(picks, words, quota))
            if best_key is None or key > best_key:
                best_key, best = key, (attempt, membership, picks)
    largest = max(map(min, coverage))
    audit = dict(requested=quotas[0], selected=best_key[0] if best is not None else 0,
                 max_observed_balanced_pairs=largest, candidate_xy=len(blocks), per_attempt_fold_pairs=coverage)
    if best is None:
        return None, audit
    attempt, membership, picks = best
    n = best_key[0]
    panel = pack_panel(words, index, [fold[:n] for fold in picks], membership, first_row, seed, attempt)
    panel.update(audit_panel(panel, words, index, groups, first_row, mode))
    audit.update(partition_attempt=attempt, distinct_y_by_fold=[int(np.unique(row).size) for row in panel['target'][::2]],
                 x_profile_l1=-best_key[-1])
    return panel, audit


def measure_panel(model, panel, *, layers=LAYERS, block=24):
    """Use every sampled position once. Return small and full gradient geometry."""
    assert 1 <= block <= 24
    device = model.tok_emb.weight.device
    words, pos, target = (torch.as_tensor(panel[key].astype(np.int64), device=device)
                          for key in ('token_rows', 'position', 'target'))
    n = words.shape[1]
    small = min(SMALL, n)
    totals, result = {}, []
    for name, begin, end in (('first24', 0, small), ('full', small, n)):
        for start in range(begin, end, block):
            stop = min(start + block, end)
            part = slice(start, stop)
            means = signal.projection_gradients(model, words[:, part, :-1], pos[:, part], target[:, part], layers=layers)
            for key, mean in means.items():
                if key not in totals:
                    totals[key] = mean * (stop - start)
                else:
                    totals[key].add_(mean, alpha=stop - start)
        result.extend(dict(scale=name, pairs=end, **row)
                      for row in signal.geometry({key: total / end for key, total in totals.items()}))
    return result


def run(tag):
    import engine
    import per_layer
    import pyramid
    import sae_collect
    import util

    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    parents = {name: signal.open_parent(name) for name in signal.PARENTS}
    _, _, anchor, order, source, _ = parents['e70a2']
    for _, _, stream, other_order, other_source, _ in parents.values():
        assert stream['train_sha256'] == anchor['train_sha256'] and other_source == source
        np.testing.assert_array_equal(other_order, order)
    root = u.ROOT / source['path']
    files = ('train.npy', 'train_index.npy', 'groups.npy')
    _, corpus = signal.bind(root, files, source['manifest_sha256'])
    assert corpus['files'] == {key: source['files'][key] for key in files}
    words, index, groups = (np.load(root / name, mmap_mode='r', allow_pickle=False) for name in files)
    ordered, ordered_index = words[:e70.ROWS][order], index[:e70.ROWS][order]
    assert ordered.shape == (e70.ROWS, e70.SPAN + 1) and u.digest(ordered) == anchor['train_sha256']
    out.mkdir(exist_ok=False)
    code = e70.snapshot(out, u, (u, util, engine, per_layer, pyramid, signal, signal.dynamics,
                                 signal.nat_data, sae_collect, lex_pairs, triples))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e100_match.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    panel_dir = out / 'panels'
    panel_dir.mkdir()
    panels, panel_records = {}, []
    for step in STEPS:
        span = signal.training_window(step, 'rolling', rows=WINDOW_ROWS)
        assert span.stop == step * e70.BATCH
        for mode in MODES:
            tick = perf_counter()
            panel, audit = select_panel(ordered[span], ordered_index[span], groups, first_row=span.start, mode=mode)
            record = dict(step=step, mode=mode, stream_span=[span.start, span.stop], seed=SEED,
                          window_sha256=u.digest(ordered[span], ordered_index[span]), sampling=audit,
                          seconds=perf_counter() - tick, file=None, sha256=None)
            if panel is not None:
                path = panel_dir / f'{step}_{mode}.npz'
                assert (panel['stream_row'] < span.stop).all()
                np.savez_compressed(path, **panel, source_row=order[panel['stream_row']])
                record.update(file=f'panels/{path.name}', sha256=u.sha(path))
                panels[step, mode] = panel
            panel_records.append(record)
            print(step, mode, audit['selected'], flush=True)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows, checks = [], []
    for parent, (cfg, stages, _, _, _, binding) in parents.items():
        model = engine.build(cfg['arch']).to(device).eval()
        for stage in stages:
            step = stage['step']
            if step not in STEPS:
                continue
            path = Path(binding['path']).parent / stage['checkpoint']
            assert u.sha(path) == stage['sha']
            saved = torch.load(path, map_location='cpu', weights_only=False)
            assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == step
            assert saved['tokens'] == stage['tokens'] and saved['coordinate'] == e70.COORDINATE
            model.load_state_dict(saved['model'], strict=True)
            del saved
            fingerprint = engine.fingerprint(model)
            assert fingerprint == stage['fingerprint']
            for mode in MODES:
                if (step, mode) not in panels:
                    continue
                panel = panels[step, mode]
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                tick = perf_counter()
                measured = measure_panel(model, panel)
                torch.cuda.synchronize(device)
                seconds = perf_counter() - tick
                rows.extend(dict(parent=parent, step=step, mode=mode, **row) for row in measured)
                checks.append(dict(parent=parent, step=step, mode=mode, seconds=seconds,
                                   documents=int(panel['position'].size), checkpoint_sha256=stage['sha'],
                                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
                assert engine.fingerprint(model) == fingerprint
                print(parent, step, mode, round(seconds, 3), flush=True)
        del model
    documents = sum(row['documents'] for row in checks)
    assert documents <= 9216
    with (out / 'geometry.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for source_binding in (corpus, *(parent[-1] for parent in parents.values())):
        path = Path(source_binding['path'])
        u.check_files(path.parent, source_binding['files'])
        assert u.sha(path) == source_binding['sha256']
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=sys.orig_argv, steps=STEPS, seed=SEED, window_rows=WINDOW_ROWS,
                    train_sha256=anchor['train_sha256'], quotas=QUOTAS, partitions=signal.PARTITIONS,
                    layer_numbers=[layer + 1 for layer in LAYERS], torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    precision='FP32, TF32 disabled',
                    strict_selection='Match x, y, prior x count and position bin. Use high-frequency x and tail y. '
                                     'A has zero visible y. C has one visible y preceded by x. Split adjacent '
                                     'common-token frequency ranks using the current window. Prefer distinct y '
                                     'and choose the closest eligible distinct documents in each xy.',
                    coverage='Maximum balanced count reached by the seeded greedy search, capped at 144. '
                             'If fewer than 24 are reached, report coverage without strict geometry.',
                    aggregation='Pair counts are per fold. Accumulate document-weighted gradients before calculating '
                                'geometry. first24 uses the first 24 pair columns of each fold.')
    receipt = dict(settings=settings, parents={name: record[-1] for name, record in parents.items()},
                   corpus=corpus, panels=panel_records, checks=checks, measured_documents=documents, code=code)
    u.save(out / 'summary.json', receipt)
    u.seal(out, dict(kind='v5_e100_match', **receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
