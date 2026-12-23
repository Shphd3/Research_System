"""Prepare an X191 exposure order while preserving the full V7 Base state."""

import argparse
import hashlib
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

import evaluate_history as history
from contrast_panel import EXPOSURE_ROWS, TEST_ROWS
from history_panel import PARENT_END, SEQ, TRAIN_ROWS, VOCAB, row_stages
from score_contrast import load_panels


TIED = ('emb.weight', 'head.weight')
ROWS_PER_UPDATE = 128


def rotate(order, cursor, block_rows, stream):
    p, a, b, d = cursor, cursor + block_rows, cursor + 2 * block_rows, cursor + 3 * block_rows
    history.require(0 <= p < a and d <= len(order), 'Exposure blocks do not fit after the cursor')
    slices = {'P': (0, p), 'A': (p, a), 'B': (a, b), 'D': (b, d), 'tail': (d, len(order))}
    selected = {'A': ('P', 'A', 'D', 'B', 'tail'), 'B': ('P', 'B', 'D', 'A', 'tail')}[stream]
    permutation = np.concatenate([order[slice(*slices[name])] for name in selected])
    return permutation, slices, selected


def validate_order(order, saved, n_rows):
    row_stages(order, n_rows, 0, 0, 0)
    history.require(saved.device.type == 'cpu' and saved.dtype == torch.int64 and saved.shape == order.shape,
                    'Invalid saved sampler permutation layout')
    history.require(np.array_equal(order, saved.numpy()), 'Order differs from saved sampler permutation')


def validate_panel_rows(panels, order, slices, test_rows):
    start = len(order) - test_rows
    history.require(test_rows > 0 and start >= slices['D'][1], 'Held-out rows overlap the exposure schedule')
    membership = np.full(len(order), -1, dtype=np.int8)
    for side, name in enumerate(('A', 'B')):
        membership[order[slice(*slices[name])]] = side
    membership[order[start:]] = 2
    for gap, panel in panels.items():
        for field, expected in (('source_row', np.array([0, 1])), ('test_row', 2)):
            rows = panel[field]
            history.require(((0 <= rows) & (rows < len(order))).all(), f'{gap}: {field} outside the corpus')
            history.require((membership[rows] == expected).all(), f'{gap}: {field} outside its original stream')
    return start


def check_tied(state):
    history.require(state[TIED[0]].is_set_to(state[TIED[1]]), 'Expected tied embedding and head storage')


def validate_parent(snapshot, parent_sha):
    config = snapshot['config']
    cfg = history.canonical_model(config)
    data_sha = config['data_sha256']
    model, _ = history.checkpoint_weights(snapshot, 'parent', parent_sha, cfg, data_sha)
    history.require(all(re.fullmatch(r'[0-9a-f]{64}', data_sha[name])
                        for name in ('train.bin', 'val.npy', 'tok_bucket.npy')), 'Invalid parent data hashes')
    history.require((cfg['d_model'], cfg['stride'], cfg['aux_ntp'], cfg['seq'], cfg['n_loops'], cfg['vocab'])
                    == (384, 1, 0, SEQ, history.LOOPS, VOCAB), 'Expected the full-width V7 Base geometry')
    history.require((cfg['global_batch'], cfg['micro_batch'], config['accum'], config['autocast'])
                    == (ROWS_PER_UPDATE, 8, 16, 'bfloat16')
                    and config['raw_tokens_per_update'] == ROWS_PER_UPDATE * SEQ
                    and config['effective_tokens_per_update'] == ROWS_PER_UPDATE * (SEQ - 1),
                    'Unexpected parent batch geometry')
    sampler = snapshot['sampler']
    history.require(sampler['cursor'] == PARENT_END == history.PARENT_STEP * ROWS_PER_UPDATE,
                    'Unexpected parent cursor')
    np.random.PCG64().state = sampler['rng']
    np.random.RandomState().set_state(tuple(snapshot['numpy_rng']))
    arm = snapshot['arms']['base']
    adam, muon = arm['adam'], arm['muon']
    history.require(bool(adam['param_groups']) and bool(adam['state']) and len(muon) > 0,
                    'Expected a full optimizer checkpoint')
    for name in ('cpu', 'cuda'):
        rng = arm['rng'][name]
        history.require(rng.device.type == 'cpu' and rng.dtype == torch.uint8 and rng.ndim == 1 and rng.numel() > 0,
                        f'Invalid saved {name} RNG state')
    history.require(all(isinstance(t, torch.Tensor) and t.device.type == 'cpu' for t in model.values()),
                    'Expected CPU model tensors')
    check_tied(model)
    expected_shapes = {'emb.weight': (VOCAB, cfg['d_model']), 'ffn.expert_bias': (history.EXPERTS,),
                       'ffn.usage_ema': (history.EXPERTS,)}
    for step in range(history.LOOPS):
        expected_shapes[f'ffn.gates.{step}.weight'] = (history.EXPERTS, cfg['d_model'])
    e, d, h = history.EXPERTS, cfg['d_model'], cfg['d_expert']
    expected_shapes.update({'ffn.w1': (e, d, h), 'ffn.w3': (e, d, h), 'ffn.w2': (e, h, d)})
    for key, shape in expected_shapes.items():
        history.require(model[key].shape == shape, f'Unexpected parent model shape for {key}')
    return cfg, data_sha


def check_destinations(receipt, checkpoint, inputs):
    outputs = [receipt] if checkpoint is None else [receipt, checkpoint]
    resolved = {path.resolve() for path in outputs}
    history.require(len(resolved) == len(outputs) and resolved.isdisjoint(path.resolve() for path in inputs),
                    'Output paths must be distinct from each other and all inputs')
    for path in outputs:
        if os.path.lexists(path):
            raise FileExistsError(path)


def with_order(snapshot, permutation):
    return dict(snapshot, sampler=dict(snapshot['sampler'], permutation=permutation))


def publish_checkpoint(runner, path, original, permutation):
    payload = with_order(original, permutation)
    # The runner publishes by replacement. Use it only inside a private
    # sibling directory, then link the verified file without replacement.
    with TemporaryDirectory(prefix=f'.{path.name}.', dir=path.parent) as directory:
        staged = Path(directory) / 'parent.pt'
        runner.save_checkpoint(staged, payload, verify=True)
        reloaded = runner.load_checkpoint(staged)
        runner.equal_tree(reloaded['sampler']['permutation'], permutation)
        check_tied(reloaded['arms']['base']['model'])
        runner.equal_tree(with_order(reloaded, original['sampler']['permutation']), original)
        digest = history.digest(staged)
        os.link(staged, path)
    return digest


def array_sha256(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype='<i8')).hexdigest()


def describe_blocks(order, slices, selected):
    blocks, start = {}, 0
    for name in selected:
        lo, hi = slices[name]
        stop = start + hi - lo
        blocks[name] = dict(original_slice=[lo, hi], alternate_slice=[start, stop],
                            rows_sha256=array_sha256(order[lo:hi]))
        start = stop
    return blocks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'order', 'panel', 'receipt'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--write-parent', type=Path)
    parser.add_argument('--stream', choices=('B', 'A'), default='B')
    args = parser.parse_args(argv)
    panel_files = [args.panel / f'gap{gap}.npz' for gap in (0, 1)]
    check_destinations(args.receipt, args.write_parent, [args.parent, args.order, args.panel, *panel_files])

    import runner

    parent_sha = history.digest(args.parent)
    original = runner.load_checkpoint(args.parent)
    cfg, data_sha = validate_parent(original, parent_sha)
    order = np.load(args.order, mmap_mode='r', allow_pickle=False)
    sampler = original['sampler']
    validate_order(order, sampler['permutation'], TRAIN_ROWS)
    permutation, slices, selected = rotate(order, sampler['cursor'], EXPOSURE_ROWS, args.stream)
    panels, panel_sha = load_panels(args.panel)
    test_start = validate_panel_rows(panels, order, slices, TEST_ROWS)
    withheld = 'A' if args.stream == 'B' else 'B'
    report = dict(parent_file=str(args.parent.resolve()), parent_file_sha256=parent_sha,
                  order_file=str(args.order.resolve()), order_file_sha256=history.digest(args.order),
                  panel_directory=str(args.panel.resolve()), panel_file_sha256=panel_sha,
                  panel_pairs={name: len(panel['y']) for name, panel in panels.items()},
                  original_permutation_sha256=array_sha256(order), alternate_permutation_sha256=array_sha256(permutation),
                  array_hash_encoding='contiguous little-endian int64 row IDs', rows=len(order),
                  parent_step=original['step'], cursor=sampler['cursor'], rows_per_update=ROWS_PER_UPDATE,
                  original_order=list(slices), alternate_order=list(selected), blocks=describe_blocks(order, slices, selected),
                  selected_stream=args.stream, shared_next_stream='D', withheld_stream=withheld,
                  exposure_block_rows=EXPOSURE_ROWS, block_updates=EXPOSURE_ROWS // ROWS_PER_UPDATE,
                  panel_test_slice=[test_start, len(order)], panel_test_rows_sha256=array_sha256(order[test_start:]),
                  model=cfg, data_sha256=data_sha, written_parent=None)
    if args.write_parent is not None:
        output_sha = publish_checkpoint(runner, args.write_parent, original, torch.from_numpy(permutation))
        report['written_parent'] = dict(path=str(args.write_parent.resolve()), file_sha256=output_sha,
                                        verified_only_permutation_changed=True, verified_tied_storage=True)
    history.save_json(args.receipt, report)


if __name__ == '__main__':
    main()
