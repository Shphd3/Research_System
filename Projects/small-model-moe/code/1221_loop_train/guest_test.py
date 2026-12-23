"""Replay frozen V7 L9 guest-expert interventions on held-out history batches."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

import bias_causality as bc
from evaluate_history import require, save_json
import frequency_parts as parts
import home_replay as home


L9 = 9
GUESTS = (42, 58, 147)
BATCHES = range(8, 16)


def load_rules(path):
    with np.load(path, allow_pickle=False) as archive:
        counts = archive['counts']
        require(counts.shape == (bc.LOOPS, bc.EXPERTS) and counts.dtype.kind in 'iu'
                and (counts >= 0).all(), 'Invalid historical routing counts')
        counts = counts.astype(np.int64)
        rules = home.make_rules(counts)
        for name, expected in rules.items():
            stored = archive[name]
            require(stored.dtype == np.bool_ and np.array_equal(stored, expected),
                    f'Stored {name} rule differs from reconstructed history')
    return counts, rules


def guest_rules(counts, rules):
    primary = rules['home'][L9]
    guests = list(GUESTS)
    require(not primary[guests].any(), 'A designated guest has L9 as its home')
    candidates = ~primary & (counts[L9] > 0)
    candidates[guests] = False
    experts = np.flatnonzero(candidates)
    require(experts.size >= 3, 'Fewer than three positive-frequency L9 controls')
    other_experts = experts[np.argsort(-counts[L9, experts], kind='stable')[:3]].tolist()

    restricted = rules['l9']
    restore, other = restricted.copy(), restricted.copy()
    remove = np.ones_like(restricted)
    restore[L9, guests] = True
    remove[L9, guests] = False
    other[L9, other_experts] = True
    return dict(native=None, home=restricted, restore=restore, remove=remove, other=other), other_experts


def frequency_losses(logits, ids, ce, frequency):
    groups, within = [], []
    for scores, tokens, baseline in zip(logits, ids, ce, strict=True):
        g, w = parts.decompose(scores[:-1], tokens[1:], frequency)
        g, w = g.reshape_as(baseline), w.reshape_as(baseline)
        parts.check_torch_sum(baseline, g, w)
        groups.append(g)
        within.append(w)
    return torch.stack(groups), torch.stack(within)


def check_routing(name, allowed, native, selected):
    require(np.array_equal(native[:, :, :L9], selected[:, :, :L9]), f'{name}: changed routing before L9')
    require(home.selected_allowed(allowed, selected).all(), f'{name}: selected a masked expert')
    before, after = native[:, :, L9], selected[:, :, L9]
    kept = allowed[L9, before]
    present = (before[..., :, None] == after[..., None, :]).any(axis=-1)
    require((~kept | present).all(), f'{name}: lost an eligible native L9 expert')
    untouched = kept.all(axis=-1)
    require(np.array_equal(before[untouched], after[untouched]), f'{name}: reordered an untouched native L9 Top3')


@torch.inference_mode()
def replay(model, ids, allowed, frequency):
    ffn = model.ffn
    bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()
    table = bias.expand(bc.LOOPS, -1)
    if allowed is not None:
        table = table.masked_fill(~torch.as_tensor(allowed, device=bias.device), -1e4)
    trace = bc.forward(model, ids, bc.SEQ, training=False, forced=table if allowed is not None else None)
    require(torch.equal(trace.bias, table), 'Forward read a different bias table')
    require(not any(trace.buffers['bias_updated_by_loop']) and not trace.buffers['final_usage_changed'],
            'Eval mutated routing state during the forward')
    require(torch.equal(ffn.expert_bias, bias) and torch.equal(ffn.usage_ema, usage) and not model.training,
            'Forward did not restore routing state or eval mode')
    group_ce, within_ce = frequency_losses(trace.logits, ids, trace.ce, frequency)
    losses = {name: value.cpu().numpy() for name, value in
              zip(parts.PARTS, (trace.ce, group_ce, within_ce), strict=True)}
    selected = trace.top3.to(torch.int16).cpu().numpy()
    del trace
    require(all(value.shape == (bc.BATCH, bc.SEQ - 1) and np.isfinite(value).all() for value in losses.values()),
            'Invalid replay losses')
    home.check_top3(selected, (bc.BATCH, bc.SEQ, bc.LOOPS, 3), bc.EXPERTS)
    return losses, selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'panel', 'rules', 'bucket', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    parent_sha = bc.digest(args.parent)
    require(parent_sha == bc.PARENT_SHA, 'Unexpected parent checkpoint SHA256')
    counts, rules = load_rules(args.rules)
    arms, controls = guest_rules(counts, rules)
    rules_sha, bucket_sha = bc.digest(args.rules), bc.digest(args.bucket)
    buckets = np.load(args.bucket, allow_pickle=False)
    require(buckets.shape == (50304,) and buckets.dtype.kind in 'iu', 'Invalid V7 vocabulary buckets')
    args.output.mkdir(parents=True, exist_ok=False)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    frequency = parts.prepare_groups(buckets, 'cuda:0')
    model, cfg, _ = bc.load_model(args.parent)
    batches = []
    for i in BATCHES:
        ids, source = bc.panel_batch(args.panel, i, cfg['vocab'])
        arrays = dict(ids=ids.cpu().numpy())
        for name, allowed in arms.items():
            losses, selected = replay(model, ids, allowed, frequency)
            if name == 'native':
                native = selected
            else:
                check_routing(name, allowed, native, selected)
            arrays.update({f'{name}_{key}': value for key, value in losses.items()})
            arrays[f'{name}_top3'] = selected[:, :, L9].copy()
        path = args.output / f'batch_{i:03d}.npz'
        home.save_npz(path, **arrays)
        batches.append(dict(index=i, source=source, file=path.name, sha256=bc.digest(path)))
        print(f'Completed {path.name}', flush=True)
    save_json(args.output / 'done.json', dict(command=[sys.executable, sys.argv[0], *argv],
              parent=str(args.parent.resolve()), parent_sha256=parent_sha, panel=str(args.panel.resolve()),
              rules=str(args.rules.resolve()), rules_sha256=rules_sha, bucket=str(args.bucket.resolve()),
              frequency_parts=parts.rule_metadata(bucket_sha), guests=list(GUESTS), control_guests=controls,
              loop=L9, arms=list(arms), batches=batches, forwards=len(BATCHES) * len(arms),
              autocast='bfloat16', deterministic_algorithms=True))


if __name__ == '__main__':
    main()
