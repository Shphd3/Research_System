"""Compare staged and shuffled E147 teaching with equal exposure per row."""
import argparse
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

import e147_prior as prior
from e147_prior import load_prior


PLANS = ('ordered', 'shuffled')
EPOCHS = (16, 64)
KIND = 'v5_e147_curriculum'


def _ordered_batches(data, original, order_seed, epochs):
    """Reorder the first three quarters using only base and audit role IDs."""
    roles = np.concatenate((data['base'][:, :3], data['audit'][:, :3]))
    anchors = (roles < 2).sum(axis=1)
    early_epochs = 3 * epochs // 4
    rounds = original.reshape(epochs, prior.EPOCH_ROWS)
    prefix = rounds[:early_epochs]
    suffix = rounds[early_epochs:].ravel()

    # Each original epoch visits every row once, so this is its occurrence number.
    occurrence = np.arange(early_epochs)[:, None]
    prefix_anchors = anchors[prefix]
    single = (prefix_anchors >= 2) & (occurrence < 2 * early_epochs // 3)
    double = (prefix_anchors == 1) & (occurrence < early_epochs // 3)
    rng = np.random.default_rng(order_seed + 915)
    segments = tuple(rng.permutation(prefix[mask]) for mask in (single, double, ~(single | double)))
    segments = (*segments, suffix)
    flat = np.concatenate(segments)
    np.testing.assert_array_equal(np.bincount(flat, minlength=prior.EPOCH_ROWS),
                                  np.full(prior.EPOCH_ROWS, epochs))
    return flat.reshape(-1, prior.BATCH), [len(segment) for segment in segments]


def run(tag, *, seed, rotation, parent=prior.PARENT, epochs=16, lr=.0004, pilot=False,
        order='cba', neutral='marker', plan='ordered'):
    if epochs not in EPOCHS or plan not in PLANS:
        raise ValueError('E147 curriculum requires 16 or 64 epochs and an ordered or shuffled plan')
    native_batches, native_snapshot, native_seal = prior.batch_order, prior.snapshot_code, prior.u.seal
    suffix = '_pilot' if pilot else ''
    script = Path(__file__).resolve()
    command = [sys.executable, str(script), tag, '--seed', str(seed), '--rotation', str(rotation),
               '--parent', parent, '--epochs', str(epochs), '--lr', str(lr), '--order', order,
               '--neutral', neutral, '--plan', plan]
    if pilot:
        command.append('--pilot')
    segment_rows = None

    def batches(order_seed, epochs, pilot):
        nonlocal segment_rows
        if plan == 'shuffled':
            last = (epochs // 4) * prior.EPOCH_ROWS
            segment_rows = [0, 0, epochs * prior.EPOCH_ROWS - last, last]
            return native_batches(order_seed, epochs, pilot)
        original = native_batches(order_seed, epochs, False)
        data = prior.relations.build(seed, rotation)
        arranged, segment_rows = _ordered_batches(data, original, order_seed, epochs)
        return arranged[:prior.schedule(epochs, pilot)[-1]]

    def snapshot(out):
        code = native_snapshot(out)
        for path in (script, script.with_name('test_e147_curriculum.py')):
            code[str(path)] = prior.u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal(out, metadata):
        assert metadata['kind'] == prior.KIND + suffix
        remaining = prior.schedule(epochs, pilot)[-1] * prior.BATCH
        executed = []
        for count in segment_rows:
            used = min(count, remaining)
            executed.append(used)
            remaining -= used
        # Shuffled places its original prefix in the third segment for accounting.
        curriculum = dict(plan=plan, command=command, segment_rows=segment_rows,
                          executed_segment_rows=executed)
        prior.u.save(out / 'curriculum.json', curriculum)
        return native_seal(out, dict(metadata, kind=f'{KIND}_{plan}{suffix}', curriculum=curriculum))

    with patch.object(prior, 'batch_order', batches), patch.object(prior, 'snapshot_code', snapshot), \
            patch.object(prior.u, 'seal', seal):
        return prior.run(tag, seed=seed, rotation=rotation, parent=parent, epochs=epochs, lr=lr,
                         pilot=pilot, order=order, neutral=neutral)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--rotation', type=int, required=True, choices=range(3))
    parser.add_argument('--parent', choices=(prior.PARENT,), default=prior.PARENT)
    parser.add_argument('--epochs', type=int, choices=EPOCHS, default=16)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--order', choices=prior.ORDERS, default='cba')
    parser.add_argument('--neutral', choices=prior.NEUTRALS, default='marker')
    parser.add_argument('--plan', choices=PLANS, default='ordered')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
