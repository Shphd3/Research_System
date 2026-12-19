"""Measure prefix-matched A/C Q/K gradient alignment on past E70 training rows."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
from time import perf_counter

import universal as u
import numpy as np
import torch
from torch.nn import functional as F

import e70_train as e70
import e71_dynamics as dynamics
import nat_data


PARENTS = {'e70a2': 2841, 'e70b': 2842}
WINDOWS = {'fixed': 10001, 'rolling': 10002}
WINDOW_ROWS = 4096
PAIRS_PER_FOLD = 24
PARTITIONS = 32
GROUPS = ('A1', 'C1', 'A2', 'C2')
CONTRASTS = {'AA': (0, 2), 'CC': (1, 3), 'AC': (0, 3), 'CA': (1, 2)}


def training_window(step, window, *, batch=e70.BATCH, rows=WINDOW_ROWS):
    """Return a half-open slice on the actual zero-based training stream."""
    assert window in WINDOWS
    seen = step * batch
    assert rows <= seen
    start = 0 if window == 'fixed' else seen - rows
    return slice(start, start + rows)


def candidates(words, groups):
    masks = nat_data.test_masks(words, groups, batch=e70.BATCH)
    vocabulary = len(groups)
    pools = []
    for name in ('tail_first', 'tail_linked'):
        docs, pos = np.nonzero(masks[name])
        keys = words[docs, pos].astype(np.int64) * vocabulary + words[docs, pos + 1]
        order = keys.argsort(kind='stable')
        pools.append((keys[order], docs[order], pos[order]))
    return pools


def closest_pair(a_docs, a_pos, c_docs, c_pos, used):
    """Find the minimum position gap over unused, distinct documents in a cell."""
    occurrences = sorted((int(pos), side, int(doc))
                         for side, (docs, positions) in enumerate(((a_docs, a_pos), (c_docs, c_pos)))
                         for doc, pos in zip(docs, positions, strict=True) if int(doc) not in used)
    recent = [[], []]
    best = None
    for pos, side, doc in occurrences:
        for other_pos, other_doc in recent[1 - side]:
            if doc != other_doc:
                a, c = ((doc, pos), (other_doc, other_pos)) if side == 0 else ((other_doc, other_pos), (doc, pos))
                candidate = (pos - other_pos, *a, *c)
                if best is None or candidate < best:
                    best = candidate
                break
        # Two distinct documents suffice because only the current document is ineligible.
        recent[side] = [(pos, doc), *(p for p in recent[side] if p[1] != doc)][:2]
    return None if best is None else best[1:]


def select_panel(words, index, groups, *, first_row, seed, pairs_per_fold=PAIRS_PER_FOLD):
    """Select a model-independent panel from one already-authorized training window.

    Arrays are indexed [A1/C1/A2/C2, pair] except for the trailing token axis.
    Window, stream and target-position coordinates are zero-based. Pair columns
    align within each fold. One document and one xy key can be used only once.
    """
    (a_keys, ad, ap), (c_keys, cd, cp) = candidates(words, groups)
    keys = np.intersect1d(a_keys, c_keys)
    a_lo, a_hi = (np.searchsorted(a_keys, keys, side=side) for side in ('left', 'right'))
    c_lo, c_hi = (np.searchsorted(c_keys, keys, side=side) for side in ('left', 'right'))
    vocab = len(groups)
    x_key, y_key = np.divmod(keys, vocab)
    rng = np.random.default_rng(seed)
    for attempt in range(1, PARTITIONS + 1):
        vocab_order = rng.permutation(vocab)
        membership = np.zeros(vocab, dtype=bool)
        membership[vocab_order[vocab // 2:]] = True
        used, picks = set(), []
        for fold in (False, True):
            eligible = np.flatnonzero((membership[x_key] == fold) & (membership[y_key] == fold))
            pairs = []
            for i in rng.permutation(eligible):
                a, c = slice(a_lo[i], a_hi[i]), slice(c_lo[i], c_hi[i])
                pair = closest_pair(ad[a], ap[a], cd[c], cp[c], used)
                if pair is None:
                    continue
                a_doc, a_pos, c_doc, c_pos = pair
                used.update((a_doc, c_doc))
                pairs.append(pair)
                if len(pairs) == pairs_per_fold:
                    break
            if len(pairs) != pairs_per_fold:
                break
            picks.append(np.asarray(pairs, dtype=np.int64).T)
        if len(picks) == 2:
            break
    else:
        raise AssertionError(('Insufficient disjoint A/C coverage', seed, first_row, len(keys)))
    docs = np.concatenate([fold[[0, 2]] for fold in picks])
    pos = np.concatenate([fold[[1, 3]] for fold in picks])
    x, y = words[docs, pos], words[docs, pos + 1]
    np.testing.assert_array_equal(x[::2], x[1::2])
    np.testing.assert_array_equal(y[::2], y[1::2])
    assert np.unique(docs).size == docs.size
    assert len(np.unique(np.stack((x[::2], y[::2]), axis=-1).reshape(-1, 2), axis=0)) == 2 * pairs_per_fold
    assert not np.intersect1d(np.r_[x[:2].ravel(), y[:2].ravel()], np.r_[x[2:].ravel(), y[2:].ravel()]).size
    return dict(window_row=docs, stream_row=docs + first_row, position=pos, token_rows=words[docs],
                index=index[docs], current=x, target=y, seed=np.int64(seed), partition_attempt=np.int64(attempt),
                vocabulary_fold=membership.astype(np.uint8), group_names=np.asarray(GROUPS))


@torch.enable_grad()
def projection_gradients(model, x, pos, y, *, layers=None):
    """Return temporary [group, out, in] gradients per zero-based layer and part.

    Inputs are [4, pairs, time], and positions and targets are [4, pairs].
    The caller supplies a native or folded shared PerLayer model with FP32 weights.
    The CE uses targets only after the forward. Parameter .grad fields are untouched.
    """
    layers = tuple(range(model.depth)) if layers is None else tuple(layers)
    projection = {(layer, part): getattr(model.layers[layer].attn, f'{part}_proj')
                  for layer in layers for part in ('q', 'k')}
    records = {}

    def capture(key):
        def hook(_module, args, output):
            (features,) = args
            records[key] = (features.detach(), output)
        return hook

    handles = [module.register_forward_hook(capture(key)) for key, module in projection.items()]
    try:
        with torch.autocast(x.device.type, enabled=False):
            logits = dynamics.predict(model, x.flatten(0, 1), pos.flatten()).logits
            loss = F.cross_entropy(logits.float(), y.flatten(), reduction='sum')
            outputs = tuple(records[key][1] for key in projection)
            errors = torch.autograd.grad(loss, outputs)
    finally:
        for handle in handles:
            handle.remove()
    result = {}
    n = x.shape[1]
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        for key, error in zip(projection, errors, strict=True):
            features, _ = records[key]
            z = features.reshape(len(GROUPS), -1, features.shape[-1])
            h = error.reshape(len(GROUPS), -1, error.shape[-1])
            result[key] = torch.bmm(h.transpose(1, 2), z) / n
    return result


def geometry(gradients):
    """Reduce temporary gradients to four pairwise cosines and source norms."""
    rows = []
    for layer, part in gradients:
        if part != 'q':
            continue
        q = gradients[layer, 'q'].flatten(1)
        k = gradients[layer, 'k'].flatten(1)
        for name, matrix in (('Q', q), ('K', k), ('QK', torch.cat((q, k), dim=1))):
            with torch.autocast(matrix.device.type, enabled=False):
                norm = torch.linalg.vector_norm(matrix, dim=1)
                dots = torch.stack([(matrix[a] * matrix[b]).sum() for a, b in CONTRASTS.values()])
                norms, products = torch.cat((norm, dots)).tolist()[:4], None
                products = dots.tolist()
            assert np.isfinite(norms).all() and np.isfinite(products).all()
            cosine = {}
            for (label, (a, b)), dot in zip(CONTRASTS.items(), products, strict=True):
                denominator = norms[a] * norms[b]
                cosine[label] = dot / denominator if denominator else None
            aa, cc, ac, ca = cosine.values()
            s = (aa + cc) / 2 if aa is not None and cc is not None else None
            c = (ac + ca) / 2 if ac is not None and ca is not None else None
            rows.append(dict(layer=layer + 1, part=name, **cosine, s=s, c=c,
                             s_minus_c=s - c if s is not None and c is not None else None,
                             **{f'norm_{group}': value for group, value in zip(GROUPS, norms, strict=True)}))
    return rows


def measure(model, panel, *, layers=None):
    """Measure a synthetic or selected panel without accumulating parameter gradients."""
    device = model.tok_emb.weight.device
    words, pos, target = (torch.as_tensor(panel[key].astype(np.int64), device=device)
                          for key in ('token_rows', 'position', 'target'))
    return geometry(projection_gradients(model, words[..., :-1], pos, target, layers=layers))


def bind(root, filenames, expected=None):
    path = root / 'manifest.json'
    digest = u.sha(path)
    if expected is not None:
        assert digest == expected
    manifest = u.read(path)
    files = {name: manifest['files'][name] for name in filenames}
    u.check_files(root, files)
    assert u.sha(path) == digest
    return manifest, dict(path=str(path), sha256=digest, files=files)


def open_parent(tag):
    """Bind only parent training inputs and the native model checkpoints used here."""
    root = u.ROOT / 'analysis' / tag
    names = {step: f'train/{"final" if step == e70.MARKS[-1] else f"step{step}"}.pt' for step in e70.MARKS}
    manifest, binding = bind(root, ('train/config.json', 'template_config.json', 'train/start.json',
                                    'row_order.npy', 'stream.json', 'stages.json', *names.values()))
    cfg = u.read(root / 'train/config.json')
    assert manifest['kind'] == 'v5_e70_train'
    assert cfg == manifest['config'] == e70.config_for(u.read(root / 'template_config.json'), PARENTS[tag])
    stages = u.read(root / 'stages.json')
    assert stages == manifest['stages']
    for row, (step, name) in zip(stages, names.items(), strict=True):
        assert (row['step'], row['checkpoint'], row['config'], row['sha'], row['tokens']) == (
            step, name, 'train/config.json', binding['files'][name], step * e70.BATCH * e70.SPAN)
    stream = u.read(root / 'stream.json')
    initial = u.read(root / 'train/start.json')
    assert initial['stream'] == stream['train_sha256'] and initial['seed'] == PARENTS[tag]
    assert stream == manifest['stream'] and stream['protocol'] == cfg['e70_protocol']
    assert stream['row_order_sha256'] == binding['files']['row_order.npy']
    order = np.load(root / 'row_order.npy', allow_pickle=False)
    np.testing.assert_array_equal(order, e70.row_order(e70.ROWS))
    source = manifest['input']
    assert source['path'] == cfg['data'] == e70.DATA and source['manifest_sha256'] == cfg['asset_hash']
    return cfg, stages, stream, order, source, binding


def run(tag):
    import engine
    import per_layer
    import pyramid
    import sae_collect
    import util

    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    parents = {name: open_parent(name) for name in PARENTS}
    _, _, anchor_stream, order, source, _ = parents['e70a2']
    for _, _, stream, other_order, other_source, _ in parents.values():
        assert stream['train_sha256'] == anchor_stream['train_sha256'] and other_source == source
        np.testing.assert_array_equal(other_order, order)
    corpus_root = u.ROOT / source['path']
    files = ('train.npy', 'train_index.npy', 'groups.npy')
    _, corpus = bind(corpus_root, files, source['manifest_sha256'])
    assert corpus['files'] == {name: source['files'][name] for name in files}
    train, index, groups = (np.load(corpus_root / name, mmap_mode='r', allow_pickle=False) for name in files)
    ordered = train[:e70.ROWS][order]
    ordered_index = index[:e70.ROWS][order]
    assert ordered.shape == (e70.ROWS, e70.SPAN + 1) and ordered.dtype == np.uint16
    assert groups.shape == (parents['e70a2'][0]['arch']['vocab'],)
    assert u.digest(ordered) == anchor_stream['train_sha256']
    out.mkdir(exist_ok=False)
    code = e70.snapshot(out, u, (u, util, engine, per_layer, pyramid, dynamics, nat_data, sae_collect))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e100_signal.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    panel_dir = out / 'panels'
    panel_dir.mkdir()
    panels, panel_records = {}, {}
    for step in e70.MARKS:
        for window, seed in WINDOWS.items():
            span = training_window(step, window)
            assert span.stop <= step * e70.BATCH
            identity = (window, span.start, span.stop)
            if identity not in panels:
                tick = perf_counter()
                words, ids = ordered[span], ordered_index[span]
                panel = select_panel(words, ids, groups, first_row=span.start, seed=seed)
                relative = panel['window_row']
                np.testing.assert_array_equal(ordered[panel['stream_row']], panel['token_rows'])
                np.testing.assert_array_equal(ordered_index[panel['stream_row']], panel['index'])
                np.testing.assert_array_equal(words[relative, panel['position']], panel['current'])
                np.testing.assert_array_equal(words[relative, panel['position'] + 1], panel['target'])
                name = f'{window}_{span.start}_{span.stop}.npz'
                path = panel_dir / name
                np.savez_compressed(path, **panel, source_row=order[panel['stream_row']])
                panels[identity] = panel
                panel_records[identity] = dict(file=f'panels/{name}', sha256=u.sha(path), seed=seed,
                                               partition_attempt=int(panel['partition_attempt']),
                                               stream_span=[span.start, span.stop], seconds=perf_counter() - tick)
    rows, checks = [], []
    for tag, (cfg, stages, _, _, _, binding) in parents.items():
        with torch.random.fork_rng(devices=[]):
            model = engine.build(cfg['arch']).eval()
        root = Path(binding['path']).parent
        for stage in stages:
            step = stage['step']
            checkpoint = root / stage['checkpoint']
            assert u.sha(checkpoint) == stage['sha']
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            assert state['config'] == cfg
            assert state['step'] == state['data_cursor'] == step and state['tokens'] == stage['tokens']
            assert state['coordinate'] == e70.COORDINATE
            model.load_state_dict(state['model'], strict=True)
            del state
            assert engine.fingerprint(model) == stage['fingerprint']
            for window in WINDOWS:
                span = training_window(step, window)
                identity = (window, span.start, span.stop)
                tick = perf_counter()
                measured = measure(model, panels[identity])
                seconds = perf_counter() - tick
                rows.extend(dict(parent=tag, step=step, window=window, **row) for row in measured)
                checks.append(dict(parent=tag, step=step, window=window, panel=panel_records[identity]['file'],
                                   checkpoint_sha256=stage['sha'], fingerprint=stage['fingerprint'], seconds=seconds))
                print(tag, step, window, round(seconds, 3), flush=True)
            assert engine.fingerprint(model) == stage['fingerprint']
    with (out / 'geometry.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for binding in (corpus, *(parent[-1] for parent in parents.values())):
        path = Path(binding['path'])
        u.check_files(path.parent, binding['files'])
        assert u.sha(path) == binding['sha256']
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=sys.orig_argv, device='cpu', precision='FP32', steps=e70.MARKS,
                    window_seeds=WINDOWS, window_rows=WINDOW_ROWS, pairs_per_fold=PAIRS_PER_FOLD,
                    train_sha256=anchor_stream['train_sha256'], coordinates='Zero-based rows and positions. Step is the completed update count.',
                    panels='Random disjoint vocabulary halves. Visit matching token pairs in seeded order. Select the closest available positions across distinct unused documents.',
                    gradients='One shared forward and one output-adjoint call per panel. One position CE per document. Within each group sum over all token positions and divide by its document count.',
                    geometry='QK concatenates Q and K. Cosines with zero norms are undefined and left blank.')
    receipt = dict(settings=settings, parents={name: record[-1] for name, record in parents.items()}, corpus=corpus,
                   panels=list(panel_records.values()), checks=checks, code=code)
    u.save(out / 'summary.json', receipt)
    u.seal(out, dict(kind='v5_e100_signal', **receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
