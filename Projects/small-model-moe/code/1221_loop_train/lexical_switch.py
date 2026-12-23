"""Separate input embedding and output projection effects in the X190 game."""

import argparse
import faulthandler
from math import comb
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

import evaluate_history as history
import frequency_parts as frequency
import score_contrast as contrast
import switch_uptake as switch


BITS = dict(I=1, O=2, E=4, G=8)
FULL = 15
FIELDS = {f'{gap}_{part}' for gap in contrast.GAPS for part in contrast.PARTS}
FROZEN_MASKS = {mask: (int(bool(mask & BITS['I'])) * switch.BITS['H']
                       + int(bool(mask & BITS['E'])) * switch.BITS['E']
                       + int(bool(mask & BITS['G'])) * sum(switch.BITS[g] for g in ('R', 'S', 'M')))
                for mask in range(FULL + 1) if bool(mask & BITS['I']) == bool(mask & BITS['O'])}
MIXED_MASKS = tuple(mask for mask in range(FULL + 1) if mask not in FROZEN_MASKS)
SCORED_MASKS = (0, FULL, *MIXED_MASKS)


def lexical_groups(groups):
    return dict(I=[switch.TIED[0]], O=[switch.TIED[1]], E=groups['E'],
                G=sorted(groups['R'] + groups['S'] + groups['M']))


def untie_for_eval(model):
    original = model.emb.weight
    history.require(model.head.weight is original, 'Expected a tied live embedding and head')
    new_head = nn.Parameter(original.detach().clone(), requires_grad=False)
    model.head.weight = new_head
    model.eval().requires_grad_(False)
    history.require(model.emb.weight is original and new_head is not original
                    and new_head.data_ptr() != original.data_ptr() and torch.equal(new_head, original),
                    'Untying must preserve values and isolate the output weight')


def mixed_state(mask, groups, old, new):
    state = {}
    for group, bit in BITS.items():
        checkpoint = new if mask & bit else old
        state.update({key: checkpoint[key] for key in groups[group]})
    return state


def verify_endpoint_checks(checks, masks):
    history.require(set(checks) == {str(mask) for mask in masks}
                    and all(set(errors) == FIELDS and all(0 <= x <= switch.ENDPOINT_ATOL for x in errors.values())
                            for errors in checks.values()), 'Missing or failed endpoint controls')


def load_frozen(directory, panels, hashes):
    path = directory / 'manifest.json'
    manifest = history.read_json(path)
    counts = {gap: len(panels[gap]['y']) for gap in contrast.GAPS}
    history.require(manifest['mode'] == switch.MODE and manifest['bits'] == switch.BITS
                    and manifest['panel_sha256'] == hashes and manifest['pairs'] == counts
                    and (manifest['prefix'], manifest['batch'], manifest['autocast'])
                    == (contrast.TEST_PREFIX, contrast.BATCH, 'bfloat16')
                    and (manifest['parent_step'], manifest['after_step']) == (history.PARENT_STEP, history.FINAL_STEP)
                    and manifest['frequency_rule'] == frequency.rule_metadata(manifest['bucket_sha256'])
                    and manifest['endpoint_atol'] == switch.ENDPOINT_ATOL
                    and set(manifest['masks']) == {str(mask) for mask in range(switch.FULL + 1)},
                    'Invalid X190 manifest or different panel')
    verify_endpoint_checks(manifest['endpoint_checks'], (0, switch.FULL))
    groups = manifest['groups']
    keys = [key for group in groups.values() for key in group]
    history.require(len(set(keys)) == len(keys) and switch.group_keys(keys) == groups
                    and set(groups['H']) == set(switch.TIED), 'Invalid X190 state partition')
    for mask, sha in ((0, manifest['parent_sha256']), (switch.FULL, manifest['after_sha256'])):
        ref = manifest['references'][str(mask)]
        expected_mode = 'parent' if mask == 0 else switch.MODE
        history.require(ref['name'] == switch.ENDPOINTS[mask] and ref['mode'] == expected_mode
                        and ref['checkpoint_sha256'] == sha
                        and all(ref[key] == manifest[key] for key in
                                ('parent_sha256', 'train_sha256', 'bucket_sha256', 'panel_sha256', 'model', 'pairs')),
                        'Invalid frozen endpoint reference')
    needed = set(FROZEN_MASKS.values())
    tied = {}
    for mask in range(switch.FULL + 1):
        values = switch.load_mask(directory, mask, manifest['masks'][str(mask)], counts)
        if mask in needed:
            tied[mask] = values
    return manifest, history.digest(path), tied


def score(args):
    started = perf_counter()
    panels, hashes = contrast.load_panels(args.panel)
    frozen, frozen_sha, tied = load_frozen(args.frozen, panels, hashes)
    parent_sha, after_sha = history.digest(args.parent), history.digest(args.after)
    history.require((parent_sha, after_sha) == (frozen['parent_sha256'], frozen['after_sha256']),
                    'Checkpoint hashes differ from X190')
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.cuda.init()
    torch.use_deterministic_algorithms(True)
    torch._dynamo.config.recompile_limit = 128
    import compat
    import h100_progress
    import pair_single
    import route
    import runner
    import train_d3_v6_ceiling as source

    compat.install(source)
    try:
        h100_progress.install()
        import v7_arch

        saved = runner.load_checkpoint(args.parent)
        model_cfg = saved['config']['model']
        cfg = history.canonical_model(saved['config'])
        data_sha = saved['config']['data_sha256']
        history.require(cfg == frozen['model'] and (data_sha['train.bin'], data_sha['tok_bucket.npy'])
                        == (frozen['train_sha256'], frozen['bucket_sha256']), 'Model or data differs from X190')
        old, _ = history.checkpoint_weights(saved, 'parent', parent_sha, cfg, data_sha)
        del saved
        saved = runner.load_checkpoint(args.after)
        new, width = history.checkpoint_weights(saved, switch.MODE, parent_sha, cfg, data_sha)
        del saved
        prompts, buckets, train_file = switch.read_prompts(args.data, panels, data_sha)
        # The corpus SHA is supplied by the checkpoint, so also bind the exact
        # local corpus file metadata used for the frozen score run.
        history.require(train_file == frozen['train_file'], 'Local corpus file binding differs from X190')
        model = pair_single.build_model(v7_arch, model_cfg)
        route.attach(model, switch.MODE, width)
        base_groups = switch.check_states(old, new, model.state_dict())
        history.require(base_groups == frozen['groups'], 'State partition differs from X190')
        groups = lexical_groups(base_groups)
        untie_for_eval(model)
        device = torch.device('cuda:0')
        model.to(device)
        history.require(model.emb.weight.data_ptr() != model.head.weight.data_ptr()
                        and (model.ffn.E, model.ffn.k, model.n_loops) == (history.EXPERTS, 3, history.LOOPS),
                        'Unexpected live lexical storage or router geometry')
        freq = frequency.prepare_groups(buckets, device)
        receipts, checks = {}, {}
        for mask in SCORED_MASKS:
            mask_started = perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            model.load_state_dict(mixed_state(mask, groups, old, new), strict=True)
            arrays = {}
            for gap in contrast.GAPS:
                parts = contrast.score_prompts(model, prompts[gap], panels[gap]['y'], freq, device)
                arrays.update({f'{gap}_{part}': values for part, values in parts.items()})
            torch.cuda.synchronize(device)
            if mask in (0, FULL):
                checks[str(mask)] = switch.check_endpoint(arrays, tied[FROZEN_MASKS[mask]], f'Untied mask {mask}')
            path = args.output / f'{mask}.npz'
            with path.open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            receipts[str(mask)] = dict(file=path.name, sha256=history.digest(path), seconds=perf_counter() - mask_started,
                                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
            print(f'Completed lexical mask {mask}', flush=True)
            faulthandler.dump_traceback_later(h100_progress.TIMEOUT_SECONDS, exit=True)
        history.save_json(args.output / 'manifest.json', dict(
            bits=BITS, groups=groups, frozen_masks={str(k): v for k, v in FROZEN_MASKS.items()},
            frozen_directory=str(args.frozen.resolve()), frozen_manifest_sha256=frozen_sha,
            parent=str(args.parent.resolve()), parent_sha256=parent_sha, after=str(args.after.resolve()),
            after_sha256=after_sha, train_file=train_file, train_sha256=frozen['train_sha256'],
            bucket_sha256=frozen['bucket_sha256'], panel_sha256=hashes, pairs=frozen['pairs'],
            mode=switch.MODE, batch=contrast.BATCH, prefix=contrast.TEST_PREFIX, autocast='bfloat16',
            endpoint_atol=switch.ENDPOINT_ATOL, endpoint_checks=checks, masks=receipts,
            seconds=perf_counter() - started))
    finally:
        faulthandler.cancel_dump_traceback_later()


def second_contrast(values, first, second):
    joint = first | second
    terms = [values[mask | joint] - values[mask | first] - values[mask | second] + values[mask]
             for mask in range(FULL + 1) if not mask & joint]
    return sum(terms) / len(terms)


def attributions(values):
    values = np.asarray(values, dtype=np.float64)
    total = values[FULL] - values[0]
    n = len(BITS)
    groups = {}
    for name, bit in BITS.items():
        shapley = sum((values[mask | bit] - values[mask]) / (n * comb(n - 1, mask.bit_count()))
                      for mask in range(FULL) if not mask & bit)
        groups[name] = dict(shapley=shapley, alone=values[bit] - values[0],
                            removal=values[FULL] - values[FULL ^ bit])
    history.require((np.abs(sum(g['shapley'] for g in groups.values()) - total) < 1e-8).all(),
                    'Lexical Shapley additivity failed')
    contrasts = dict(O_minus_I=groups['O']['shapley'] - groups['I']['shapley'],
                     E_and_O=second_contrast(values, BITS['E'], BITS['O']),
                     E_and_I=second_contrast(values, BITS['E'], BITS['I']))
    return total, groups, contrasts


def summarize(values, panel, minimum):
    keep = panel['bucket'] >= minimum
    y, values = panel['y'][keep], values[:, keep]
    total, groups, contrasts = attributions(values)
    blocks = {str(mask): values[mask] for mask in range(FULL + 1)}
    blocks.update(total=total, **contrasts)
    blocks.update({f'{group}_{effect}': value for group, effects in groups.items() for effect, value in effects.items()})
    draws = iter(history.answer_bootstrap(np.concatenate([x[:, 0] - x[:, 1] for x in blocks.values()], axis=1), y))
    reports = {name: dict(**contrast.side_means(x), A_minus_B={part: next(draws) for part in contrast.PARTS})
               for name, x in blocks.items()}
    return dict(pairs=len(y), unique_answers=int(np.unique(y).size), total=reports['total'],
                raw_masks={str(mask): reports[str(mask)] for mask in range(FULL + 1)},
                groups={name: {effect: reports[f'{name}_{effect}'] for effect in effects} for name, effects in groups.items()},
                contrasts={name: reports[name] for name in contrasts})


def load_game(directory, manifest, frozen, frozen_sha, tied):
    history.require(manifest['frozen_manifest_sha256'] == frozen_sha and manifest['bits'] == BITS
                    and manifest['groups'] == lexical_groups(frozen['groups'])
                    and manifest['frozen_masks'] == {str(k): v for k, v in FROZEN_MASKS.items()}
                    and all(manifest[key] == frozen[key] for key in
                            ('parent_sha256', 'after_sha256', 'train_file', 'train_sha256', 'bucket_sha256',
                             'panel_sha256', 'mode', 'pairs', 'batch', 'prefix', 'autocast'))
                    and set(manifest['masks']) == {str(mask) for mask in SCORED_MASKS}
                    and manifest['endpoint_atol'] == switch.ENDPOINT_ATOL,
                    'Lexical manifest does not match X190 or is incomplete')
    verify_endpoint_checks(manifest['endpoint_checks'], (0, FULL))
    measured = {}
    for mask in SCORED_MASKS:
        values = switch.load_mask(directory, mask, manifest['masks'][str(mask)], frozen['pairs'])
        if mask in (0, FULL):
            arrays = {f'{gap}_{part}': values[gap][..., i] for gap in contrast.GAPS
                      for i, part in enumerate(contrast.PARTS)}
            checks = switch.check_endpoint(arrays, tied[FROZEN_MASKS[mask]], f'Untied mask {mask}')
            history.require(checks == manifest['endpoint_checks'][str(mask)], f'Mask {mask}: endpoint receipt differs')
        else:
            measured[mask] = values
    return [tied[FROZEN_MASKS[mask]] if mask in FROZEN_MASKS else measured[mask] for mask in range(FULL + 1)]


def compare(args):
    started = perf_counter()
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    panels, hashes = contrast.load_panels(args.panel)
    frozen, frozen_sha, tied = load_frozen(args.frozen, panels, hashes)
    path = args.input / 'manifest.json'
    manifest = history.read_json(path)
    game = load_game(args.input, manifest, frozen, frozen_sha, tied)
    gaps = {}
    for gap in contrast.GAPS:
        values = np.stack([mask[gap] for mask in game])
        gaps[gap] = {f'bucket_ge_{minimum}': summarize(values, panels[gap], minimum) for minimum in (2, 3)}
    history.save_json(args.output, dict(frozen=frozen, sources=manifest, manifest_sha256=history.digest(path),
                      draws=history.DRAWS, seed=history.SEED, scope='Evaluation-time replacement at fixed checkpoints',
                      direction='Paired change is (new A - parent A) - (new B - parent B). Negative favors exposure.',
                      effects=dict(shapley='Average marginal change across all group orders',
                                   alone='One group switched minus parent', removal='Full minus full without the group',
                                   O_minus_I='Output Shapley minus input Shapley',
                                   second_contrast='Joint minus each alone plus neither, averaged across the four settings of the remaining groups. Negative is synergy.'),
                      gaps=gaps, seconds=perf_counter() - started))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    scorer, comparer = commands.add_parser('score'), commands.add_parser('compare')
    for child, extra in ((scorer, ('parent', 'after', 'data')), (comparer, ('input',))):
        for name in ('panel', 'frozen', 'output', *extra):
            child.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    (score if args.command == 'score' else compare)(args)


if __name__ == '__main__':
    main()
