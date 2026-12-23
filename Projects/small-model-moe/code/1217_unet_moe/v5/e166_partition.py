"""Partition the native CE write at the E149o output projection."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

import e149_read as read


base, e99, engine, stage, u = read.base, read.e99, read.engine, read.stage, read.u
SITES = ('trunk', 'head', 'both', 'zero')
PRIORS = ('pair', 'shift', 'global')
SHIFT = 4093
CUTOFF = .95
KIND = 'v5_e166_partition'


def options(site, prior, weight=.5, scalar=False):
    if site not in SITES or prior not in PRIORS or not .25 <= weight <= 1.:
        raise ValueError('E166 requires a supported site and prior and a finite weight in [.25, 1]')
    return dict(site=site, prior=prior, weight=weight, scalar=scalar,
                rho=1. if site == 'zero' else weight)


def build_table(words, vocab, prior):
    """Count within-document transitions from the parent part of the sealed E129 matrix."""
    prefix = words[:base.e70.ROWS]
    targets = prefix[:, 1:]
    keys = prefix[:, :-1].astype(np.int64)
    keys *= vocab
    keys += targets
    counts = np.bincount(keys.ravel(), minlength=vocab * vocab).reshape(vocab, vocab)
    del keys
    support = counts.sum(axis=1)
    successors = counts.sum(axis=0)
    global_id = int(successors.argmax())
    table = counts.argmax(axis=1)
    table[support == 0] = global_id
    if prior == 'shift':
        table = np.roll(table, SHIFT)
    elif prior == 'global':
        table.fill(global_id)
    table = table.astype('<i8', copy=False)
    transitions = int(support.sum())
    hits = int(counts[np.arange(vocab), table].sum())
    summary = dict(parent_rows=len(prefix), parent_words_sha256=u.digest(prefix), transitions=transitions,
                   seen_inputs=int(np.count_nonzero(support)), global_successor=global_id,
                   global_successor_count=int(successors[global_id]), hits=hits, hit_rate=hits / transitions)
    return table, summary


def training_objective(native, table, policy):
    """Scope one projection hook to the native objective of each training update."""
    lookup = None
    site, rho, scalar = (policy[key] for key in ('site', 'rho', 'scalar'))

    def objective(cfg, model, x, y):
        nonlocal lookup
        if not model.training or not torch.is_grad_enabled():
            return native(cfg, model, x, y)
        if lookup is None:
            lookup = torch.as_tensor(table, dtype=torch.long, device=x.device)
        with model.lm_head.register_forward_hook(projection_hook(lookup, x, y, site, rho, scalar)):
            return native(cfg, model, x, y)

    return objective


def projection_hook(lookup, x, y, site, rho, scalar):
    n = y.numel()
    target = y.unsqueeze(-1)
    change_head = site in ('head', 'both')
    split = site in ('head', 'trunk')

    def forward(head, args, output):
        selected = lookup.index_select(0, x.view(-1)).view_as(target)
        matches = selected == target
        coeff = None

        def logits_vjp(grad):
            nonlocal coeff
            if rho == 1.:
                return grad
            gs = grad.gather(-1, selected)
            probability = n * gs + matches.to(grad.dtype)
            eligible = probability < CUTOFF
            if scalar:
                k = (eligible & matches).to(grad.dtype) * (1. - rho)
            else:
                divisor = torch.where(eligible, 1. - probability, 1.)
                other = (rho - 1.) * probability / divisor
                k = torch.where(eligible, torch.where(matches, 1. - rho, other), 0.)
            if split:
                coeff = k
            if not change_head:
                return grad
            adjusted = grad * (1. - k)
            # Each scatter writes one column per position. When the columns
            # coincide, both writes preserve the scaled value exactly.
            delta = k / n
            apply_delta = ~matches & (delta != 0)
            at_selected = adjusted.gather(-1, selected)
            at_target = adjusted.gather(-1, target)
            adjusted.scatter_(-1, selected, torch.where(apply_delta, at_selected + delta, at_selected))
            adjusted.scatter_(-1, target, torch.where(apply_delta, at_target - delta, at_target))
            return adjusted

        if split:
            weight = head.weight.detach()
            linear_dtype = output.dtype

            def input_vjp(grad):
                if rho == 1.:
                    return grad
                k_h, k_t = (coeff, 0.) if change_head else (0., coeff)
                denom = 1. - k_h
                # Use the same rounded weight rows as the native Linear VJP.
                # Gather before casting so no full-vocabulary weight copy is needed.
                def rows(ids):
                    return weight.index_select(0, ids.reshape(-1)).view_as(grad).to(linear_dtype).to(coeff.dtype)

                direction = rows(selected) - rows(target)
                revised = ((1. - k_t) / denom) * grad.to(coeff.dtype)
                revised = revised + ((k_t - k_h) / (denom * n)) * direction
                return torch.where(coeff != 0, revised.to(grad.dtype), grad)

            args[0].register_hook(input_vjp)
        scores = output if output.dtype == torch.float64 else output.float()
        scores.register_hook(logits_vjp)
        return scores

    return forward


def check_policy(saved, expected=None):
    cfg = saved['config']
    record = cfg['e166']
    policy = record['policy']
    assert policy == options(policy['site'], policy['prior'], policy['weight'], policy['scalar'])
    assert type(policy['scalar']) is bool
    assert saved['fork_config']['e145'] == read.options(mode='output')
    table = np.asarray(record['table'])
    vocab = cfg['arch']['vocab']
    assert table.shape == (vocab,) and table.dtype.kind in 'iu'
    assert ((0 <= table) & (table < vocab)).all()
    assert u.digest(table.astype('<i8', copy=False)) == record['table_sha256']
    if expected is not None:
        assert record == expected


@contextmanager
def checkpoint_scope(expected):
    upstream = read._stage_load

    def restore(path, *, sha256):
        model, opt, saved = upstream(path, sha256=sha256)
        check_policy(saved, expected())
        return model, opt, saved

    with patch.object(read, '_stage_load', restore):
        yield


def load_checkpoint(path, *, sha256):
    """Restore the E149o architecture and verify embedded E166 metadata."""
    with checkpoint_scope(lambda: None):
        return read.load_checkpoint(path, sha256=sha256)


@contextmanager
def continuation_scope(policy, pilot):
    native_inputs, native_config = base.open_inputs, read._continuation_config
    native_snapshot, native_seal = base.snapshot_code, u.seal
    native_iteration = stage.gate_iteration
    kind = KIND + ('_pilot' if pilot else '')
    record = summary = objective = None

    def open_inputs(parent, start):
        nonlocal record, summary, objective
        inputs = native_inputs(parent, start)
        cfg, _, _, words, _, _, _, _ = inputs
        table, summary = build_table(words, cfg['arch']['vocab'], policy['prior'])
        record = dict(policy=policy, table_sha256=u.digest(table), table=table.tolist())
        objective = training_objective(engine.objective, table, policy)
        return inputs

    def config(cfg, spec):
        return dict(native_config(cfg, spec), e166=record)

    def iteration(cfg, model, opt, x, y, lr, guard=None):
        with patch.object(engine, 'objective', objective):
            return native_iteration(cfg, model, opt, x, y, lr, guard)

    def snapshot(out):
        hashes = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e166_partition.py')):
            hashes[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return hashes

    def seal(out, metadata):
        assert metadata['kind'] == kind
        settings = dict(metadata['settings'], e166=dict(policy=policy, table_sha256=record['table_sha256'],
                                                        parent_counts=summary))
        u.save(out / 'settings.json', settings)
        return native_seal(out, dict(metadata, settings=settings))

    with checkpoint_scope(lambda: record), patch.object(base, 'open_inputs', open_inputs), \
            patch.object(read, '_continuation_config', config), patch.object(stage, 'gate_iteration', iteration), \
            patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal), \
            patch.object(read, 'KIND', KIND):
        yield


def run(tag, *, site, prior, weight=.5, scalar=False, parent='e70a2', stream_start=430000, lr=.0004, pilot=False):
    with continuation_scope(options(site, prior, weight, scalar), pilot):
        return read.run(tag, parent=parent, stream_start=stream_start, lr=lr, mode='output', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--site', choices=SITES, required=True)
    parser.add_argument('--prior', choices=PRIORS, required=True)
    parser.add_argument('--weight', type=float, default=.5)
    parser.add_argument('--scalar', action='store_true')
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, default=430000)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    return run(**vars(parse_args(argv)))


if __name__ == '__main__':
    main()
