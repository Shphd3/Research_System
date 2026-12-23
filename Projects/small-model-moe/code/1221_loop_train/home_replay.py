"""Replay frozen V7 routing with expert eligibility by loop."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import bias_causality as bc
from evaluate_history import require, save_json


HISTORY_BATCHES = range(4)
REPLAY_BATCHES = range(16, 32)
HISTORY_PREFIX = 512
SEED = 20261221


def check_top3(top3, shape, experts):
    require(top3.shape == shape and top3.dtype.kind in 'iu', 'Invalid Top3 shape or dtype')
    require(((top3 >= 0) & (top3 < experts)).all(), 'Top3 expert index out of range')
    require((np.diff(np.sort(top3, axis=-1), axis=-1) != 0).all(), 'Duplicate Top3 expert')


def history_counts(history):
    counts = np.zeros((bc.LOOPS, bc.EXPERTS), dtype=np.int64)
    sources = []
    for i in HISTORY_BATCHES:
        path = history / f'batch_{i:03d}.npz'
        sources.append(dict(file=path.name, sha256=bc.digest(path)))
        with np.load(path, allow_pickle=False) as archive:
            top3 = archive['original_train_top3']
        check_top3(top3, (bc.BATCH, HISTORY_PREFIX, bc.LOOPS, 3), bc.EXPERTS)
        for t in range(bc.LOOPS):
            counts[t] += np.bincount(top3[:, :, t, :].ravel().astype(np.int64), minlength=bc.EXPERTS)
    return counts, sources


def make_rules(counts):
    experts = np.arange(counts.shape[1])
    rank = np.argsort(-counts, axis=0, kind='stable')
    primary, secondary = rank[:2]
    high, next_high = counts[primary, experts], counts[secondary, experts]
    require((high > 0).all(), 'Expert absent from routing history')
    require((high > next_high).all(), 'Tied home loop in routing history')
    home = np.zeros_like(counts, dtype=bool)
    home[primary, experts] = True
    require((home.sum(axis=1) >= 3).all(), 'A home loop has fewer than three experts')

    two = home.copy()
    borrowed = next_high > 0
    two[secondary[borrowed], experts[borrowed]] = True
    wrong = home.copy()
    rng = np.random.default_rng(SEED)
    for t, slots in enumerate((two & ~home).sum(axis=1)):
        extra = rng.choice(np.flatnonzero(~home[t]), size=slots, replace=False)
        wrong[t, extra] = True

    l8 = np.ones_like(home)
    l9 = np.ones_like(home)
    l8[8] = home[8]
    l9[9] = home[9]
    return dict(home=home, two=two, wrong=wrong, seen=counts > 0, l8=l8, l9=l9)


def selected_allowed(allowed, selected):
    return allowed[np.arange(allowed.shape[0])[:, None], selected]


def check_arm(name, allowed, native, observed):
    require(selected_allowed(allowed, observed).all(), f'{name}: selected a masked expert')
    legal = selected_allowed(allowed, native).all(axis=(0, 1, 3))
    blocked = np.flatnonzero(~legal)
    stop = int(blocked[0]) if blocked.size else allowed.shape[0]
    require(np.array_equal(native[:, :, :stop], observed[:, :, :stop]),
            f'{name}: Top3 changed before the first loop with an excluded native expert')


@torch.inference_mode()
def replay(model, ids, allowed=None):
    ffn = model.ffn
    bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()
    table = bias.expand(model.n_loops, -1)
    if allowed is not None:
        table = table.masked_fill(~torch.as_tensor(allowed, device=bias.device), -1e4)
    trace = bc.forward(model, ids, ids.shape[1], training=False, forced=table if allowed is not None else None)
    require(torch.equal(trace.bias, table), 'Forward read a different bias table')
    require(not any(trace.buffers['bias_updated_by_loop']) and not trace.buffers['final_usage_changed'],
            'Eval mutated routing state during the forward')
    require(torch.equal(ffn.expert_bias, bias) and torch.equal(ffn.usage_ema, usage) and not model.training,
            'Forward did not restore routing state or eval mode')
    ce = trace.ce.cpu().numpy()
    top3 = trace.top3.to(torch.int16).cpu().numpy()
    del trace
    require(ce.shape == (ids.shape[0], ids.shape[1] - 1) and np.isfinite(ce).all(), 'Invalid replay CE')
    check_top3(top3, (*ids.shape, model.n_loops, 3), ffn.E)
    return ce, top3


def replay_batch(model, ids, rules, check_all_open):
    ce, native = replay(model, ids)
    arrays = dict(ids=ids.cpu().numpy(), native_ce=ce, native_top3=native)
    if check_all_open:
        control_ce, control_top3 = replay(model, ids, np.ones_like(rules['home']))
        require(ce.tobytes() == control_ce.tobytes() and native.tobytes() == control_top3.tobytes(),
                'All-open forced replay differs from native CE or Top3')
    for name, allowed in rules.items():
        arm_ce, observed = replay(model, ids, allowed)
        check_arm(name, allowed, native, observed)
        arrays[f'{name}_ce'] = arm_ce
        arrays[f'{name}_top3'] = observed
    return arrays


def save_npz(path, **arrays):
    with path.open('xb') as stream:
        np.savez(stream, **arrays)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'panel', 'history', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    parent_sha = bc.digest(args.parent)
    require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    counts, history = history_counts(args.history)
    rules = make_rules(counts)
    args.output.mkdir(parents=True, exist_ok=False)
    save_npz(args.output / 'rules.npz', counts=counts, **rules)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    model, cfg, _ = bc.load_model(args.parent)
    batches = []
    for i in REPLAY_BATCHES:
        ids, source = bc.panel_batch(args.panel, i, cfg['vocab'])
        check_all_open = i == REPLAY_BATCHES.start
        arrays = replay_batch(model, ids, rules, check_all_open)
        file = f'batch_{i:03d}.npz'
        save_npz(args.output / file, **arrays)
        batches.append(dict(file=file, source=source, forwards=1 + len(rules) + int(check_all_open)))
        print(f'Completed {file}', flush=True)
    save_json(args.output / 'done.json', dict(parent=str(args.parent.resolve()), parent_sha256=parent_sha,
              history=str(args.history.resolve()), history_batches=history, history_prefix=HISTORY_PREFIX,
              panel=str(args.panel.resolve()), batches=batches, rules='rules.npz', wrong_seed=SEED,
              arms=['native', *rules], all_open_ce_and_top3_exact=True,
              forwards=sum(batch['forwards'] for batch in batches), seconds=perf_counter() - started))


if __name__ == '__main__':
    main()
