"""Score fixed X188 cue pairs and compare answer-clustered changes."""

import argparse
import faulthandler
import gc
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import evaluate_history as history
import frequency_parts as frequency
from cue_layout import EOT, PROMPT, SEQ, TEST_PREFIX, TRAIN_ROWS, VOCAB


GAPS = ('gap0', 'gap1')
COORDS = ('source_row', 'source_pos', 'source_doc', 'test_row', 'test_pos', 'test_doc', 'key')
PARTS = frequency.PARTS
BATCH = 64


def label_arg(text):
    if text == 'parent' or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', text):
        raise argparse.ArgumentTypeError('Expected a non-parent label')
    return text


def case_arg(text):
    fields = text.split('=', 2)
    if len(fields) != 3 or not fields[2]:
        raise argparse.ArgumentTypeError('Expected LABEL=MODE=PATH')
    label, mode, path = fields
    return label_arg(label), (label_arg(mode), Path(path))


def pair_arg(text):
    lhs, sep, rhs = text.partition('=')
    if not sep:
        raise argparse.ArgumentTypeError('Expected LABEL=REFLABEL')
    return label_arg(lhs), label_arg(rhs)


def load_panels(directory):
    panels, hashes = {}, {}
    for gap in GAPS:
        path = directory / f'{gap}.npz'
        hashes[gap] = history.digest(path)
        with np.load(path, allow_pickle=False) as archive:
            panel = {key: archive[key] for key in (*COORDS, 'y', 'bucket')}
        y = panel['y']
        shape = (len(y), 2)
        history.require(y.ndim == 1 and panel['bucket'].shape == y.shape
                        and all(panel[key].shape == shape for key in COORDS)
                        and all(value.dtype.kind in 'iu' for value in panel.values())
                        and panel['key'].dtype == np.uint64, f'{gap}: invalid panel layout')
        history.require(((0 <= y) & (y < VOCAB) & (y != EOT)).all()
                        and ((2 <= panel['bucket']) & (panel['bucket'] < len(frequency.BUCKET_TO_GROUP))).all()
                        and np.unique(panel['key']).size == panel['key'].size
                        and (panel['key'] & np.uint64(0xffff) == y[:, None]).all(), f'{gap}: invalid answer or key')
        docs = np.sort(np.column_stack((panel['source_doc'], panel['test_doc'])), axis=1)
        history.require((np.diff(docs, axis=1) != 0).all(), f'{gap}: pair reuses a document')
        panels[gap] = panel
    return panels, hashes


def checked_prompts(panel, train, buckets, gap, test_prefix=TEST_PREFIX):
    """Verify fixed corpus coordinates and materialize only the test inputs."""
    y = panel['y'][:, None]
    history.require(np.array_equal(buckets[panel['y']], panel['bucket']), 'Panel bucket differs from corpus')
    width = train.shape[1]
    preceding_eot = {}

    def before_row(r):
        pending = []
        while r > 0 and r not in preceding_eot:
            pending.append(r)
            ends = np.flatnonzero(train[r - 1] == EOT)
            if len(ends):
                preceding_eot[r] = (r - 1) * width + int(ends[-1])
                break
            r -= 1
        doc = preceding_eot[r] if r else -1
        preceding_eot.update(dict.fromkeys(pending, doc))
        return doc

    def at(side, prefix):
        rows, pos, docs = (panel[f'{side}_{field}'] for field in ('row', 'pos', 'doc'))
        history.require(((0 <= rows) & (rows < len(train)) & (prefix <= pos) & (pos < width)).all(),
                        f'{side}: coordinate outside corpus or prefix range')
        rows, pos = rows.astype(np.int64), pos.astype(np.int64)
        target = train[rows, pos]
        history.require((target == y).all(), f'{side}: answer differs from corpus')
        a = train[rows, pos - 2 - gap].astype(np.uint64)
        b = train[rows, pos - 1 - gap].astype(np.uint64)
        key = (a << np.uint64(32)) | (b << np.uint64(16)) | target
        history.require(np.array_equal(key, panel['key']), f'{side}: cue key differs from corpus')
        inputs = train[rows[..., None], pos[..., None] - np.arange(prefix, 0, -1)]
        history.require(((inputs != EOT) & (inputs != y[..., None])).all(), f'{side}: EOT or answer in prefix')
        for r, p, doc, token in zip(rows.flat, pos.flat, docs.flat, target.flat, strict=True):
            preceding = train[r, :p - prefix]
            ends = np.flatnonzero(preceding == EOT)
            start = int(ends[-1]) + 1 if len(ends) else 0
            expected = int(r) * width + start - 1 if start else before_row(int(r))
            history.require(doc == expected and not (preceding[start:] == token).any(),
                            f'{side}: document ID differs or target is repeated in its visible document')
        return inputs

    source = at('source', PROMPT)
    test = at('test', test_prefix)
    history.require((source != test[..., -PROMPT:]).any(axis=-1).all(), 'Repeated source prompt at test hit')
    if gap == 1:
        history.require((source[..., -1] != test[..., -1]).all(), 'Gap1 intervening word did not change')
    return test


@torch.inference_mode()
def score_prompts(model, inputs, answers, groups, device):
    history.require(not any(module.training for module in model.modules()), 'Scoring requires eval mode')
    pairs, sides, length = inputs.shape
    prompts = inputs.reshape(pairs * sides, length)
    targets = np.repeat(answers, sides)
    values = np.empty((len(prompts), len(PARTS)), dtype=np.float32)
    bias, usage = model.ffn.expert_bias.clone(), model.ffn.usage_ema.clone()
    for start in range(0, len(prompts), BATCH):
        stop = start + BATCH
        ids = torch.as_tensor(prompts[start:stop].astype(np.int64), device=device)
        gold = torch.as_tensor(targets[start:stop].astype(np.int64), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits, _ = model(ids)
        last = logits[:, -1, :].contiguous().float()
        del logits
        ce = F.cross_entropy(last, gold, reduction='none')
        group, within = frequency.decompose(last, gold, groups)
        frequency.check_torch_sum(ce, group, within)
        values[start:stop] = torch.stack((ce, group, within), dim=-1).cpu().numpy()
    history.require(np.isfinite(values).all() and (values >= 0).all(), 'Invalid score values')
    history.require(torch.equal(bias, model.ffn.expert_bias) and torch.equal(usage, model.ffn.usage_ema),
                    'Evaluation changed routing buffers')
    return {part: values[:, i].reshape(pairs, sides) for i, part in enumerate(PARTS)}


def score(args):
    cases = history.case_map(args.case)
    history.require(cases or not args.skip_parent, '--skip-parent requires at least one case')
    jobs = cases if args.skip_parent else {'parent': ('parent', args.parent), **cases}
    args.output.mkdir(parents=True, exist_ok=args.skip_parent)
    for label in jobs:
        for ext in ('npz', 'json'):
            path = args.output / f'{label}.{ext}'
            if os.path.lexists(path):
                raise FileExistsError(path)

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

        parent_sha = history.digest(args.parent)
        parent = runner.load_checkpoint(args.parent)
        cfg = history.canonical_model(parent['config'])
        data_sha = parent['config']['data_sha256']
        history.checkpoint_weights(parent, 'parent', parent_sha, cfg, data_sha)
        del parent
        history.require((cfg['d_model'], cfg['stride'], cfg['aux_ntp'], cfg['seq']) == (384, 1, 0, SEQ),
                        'Expected V7 Base d384')
        train_path, bucket_path = (args.data / key for key in ('train.bin', 'tok_bucket.npy'))
        bucket_sha = history.digest(bucket_path)
        history.require(bucket_sha == data_sha['tok_bucket.npy'], 'Bucket hash differs from parent')
        buckets = np.load(bucket_path, allow_pickle=False)
        history.require(buckets.shape == (VOCAB,) and buckets.dtype.kind in 'iu', 'Invalid bucket layout')
        raw = np.memmap(train_path, mode='r', dtype='<u2')
        history.require(len(raw) // SEQ == TRAIN_ROWS, 'Unexpected number of complete corpus rows')
        train = raw[:TRAIN_ROWS * SEQ].reshape(TRAIN_ROWS, SEQ)
        stat = train_path.stat()
        train_file = dict(path=str(train_path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                          shape=list(train.shape), ignored_trailing_words=len(raw) % SEQ)
        panels, panel_sha = load_panels(args.panel)
        prompts = {gap: checked_prompts(panels[gap], train, buckets, i) for i, gap in enumerate(GAPS)}
        del train, raw
        device = torch.device('cuda:0')
        groups = frequency.prepare_groups(buckets, device)
        binding = dict(parent_sha256=parent_sha, train_sha256=data_sha['train.bin'],
                       train_sha256_source='parent config, corpus bytes verified externally', train_file=train_file,
                       bucket_sha256=bucket_sha, frequency_rule=frequency.rule_metadata(bucket_sha),
                       panel_sha256=panel_sha, model=cfg, prefix=TEST_PREFIX, autocast='bfloat16',
                       pairs={gap: len(panels[gap]['y']) for gap in GAPS})
        for label, (mode, checkpoint) in jobs.items():
            started = perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            checkpoint_sha = parent_sha if label == 'parent' else history.digest(checkpoint)
            with torch.inference_mode():
                saved = runner.load_checkpoint(checkpoint)
                state, width = history.checkpoint_weights(saved, mode, parent_sha, cfg, data_sha)
                model = pair_single.build_model(v7_arch, saved['config']['model'])
                if mode != 'parent':
                    route.attach(model, mode, width)
                model.load_state_dict(state, strict=True)
                step = saved['step']
                del state, saved
                model.to(device).eval()
                history.require((model.ffn.E, model.ffn.k, model.n_loops) == (history.EXPERTS, 3, history.LOOPS),
                                'Unexpected router geometry')
                arrays = {}
                for gap in GAPS:
                    parts = score_prompts(model, prompts[gap], panels[gap]['y'], groups, device)
                    arrays.update({f'{gap}_{part}': value for part, value in parts.items()})
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device)
                del model
            gc.collect()
            torch.cuda.empty_cache()
            path = args.output / f'{label}.npz'
            with path.open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            history.save_json(path.with_suffix('.json'), dict(binding, name=label, mode=mode, step=step,
                              checkpoint=str(checkpoint.resolve()), checkpoint_sha256=checkpoint_sha,
                              npz_sha256=history.digest(path), targets=sum(value.size for key, value in arrays.items()
                                                                          if key in ('gap0_ce', 'gap1_ce')),
                              seconds=perf_counter() - started, peak_cuda_allocated_bytes=peak))
            faulthandler.dump_traceback_later(h100_progress.TIMEOUT_SECONDS, exit=True)
    finally:
        faulthandler.cancel_dump_traceback_later()


def load_scores(path, label, panels, hashes):
    meta = history.read_json(path.with_suffix('.json'))
    counts = {gap: len(panels[gap]['y']) for gap in GAPS}
    is_parent = label == 'parent'
    history.require(meta['name'] == label and (meta['mode'] == 'parent') == is_parent
                    and meta['step'] == (history.PARENT_STEP if is_parent else history.FINAL_STEP)
                    and meta['panel_sha256'] == hashes and meta['pairs'] == counts
                    and meta['targets'] == 2 * sum(counts.values()) and meta['prefix'] == TEST_PREFIX
                    and meta['autocast'] == 'bfloat16' and meta['npz_sha256'] == history.digest(path)
                    and meta['frequency_rule'] == frequency.rule_metadata(meta['bucket_sha256'])
                    and all(re.fullmatch(r'[0-9a-f]{64}', meta[key]) for key in
                            ('checkpoint_sha256', 'parent_sha256', 'train_sha256', 'bucket_sha256'))
                    and (not is_parent or meta['checkpoint_sha256'] == meta['parent_sha256']),
                    f'{label}: invalid score provenance')
    scores = {}
    with np.load(path, allow_pickle=False) as archive:
        for gap in GAPS:
            ce, group, within = (archive[f'{gap}_{part}'] for part in PARTS)
            history.require(all(value.shape == (counts[gap], 2) and value.dtype == np.float32
                                and np.isfinite(value).all() and (value >= 0).all() for value in (ce, group, within)),
                            f'{label}: invalid {gap} scores')
            np.testing.assert_allclose(group + within, ce, rtol=frequency.RTOL, atol=frequency.ATOL,
                                       err_msg=f'{label}: {gap} decomposition differs from CE')
            scores[gap] = np.stack((ce, group, within), axis=-1).astype(np.float64)
    return meta, scores


def side_means(values):
    return {side: {part: float(values[:, i, j].mean()) if len(values) else None for j, part in enumerate(PARTS)}
            for i, side in enumerate(('A', 'B'))}


def summarize(panels, scores, pairs):
    result = {}
    for gap in GAPS:
        panel = panels[gap]
        result[gap] = {}
        for minimum in (2, 3):
            keep = panel['bucket'] >= minimum
            y = panel['y'][keep]
            parent = scores['parent'][gap][keep]
            arms, relative = {}, {}

            def stats(values):
                return dict(zip(PARTS, history.answer_bootstrap(values, y), strict=True))

            for label, by_gap in scores.items():
                if label == 'parent':
                    continue
                raw = by_gap[gap][keep]
                change = raw - parent
                relative[label] = change[:, 0] - change[:, 1]
                arms[label] = dict(raw=side_means(raw), change_vs_parent=side_means(change),
                                   paired_change=stats(relative[label]))
            contrasts = [dict(label=label, reference=ref, paired_change_difference=stats(relative[label] - relative[ref]))
                         for label, ref in pairs]
            result[gap][f'bucket_ge_{minimum}'] = dict(pairs=len(y), unique_answers=int(np.unique(y).size),
                                                       parent=side_means(parent), arms=arms, contrasts=contrasts)
    return result


def compare(args):
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    labels = set(args.labels)
    history.require(len(labels) == len(args.labels), 'Duplicate score labels')
    history.require(all(lhs in labels and rhs in labels for lhs, rhs in args.pair), 'Pair labels must appear in --labels')
    panels, hashes = load_panels(args.panel)
    metadata, scores = {}, {}
    for label in ('parent', *args.labels):
        path = args.scores / f'{label}.npz'
        metadata[label], scores[label] = load_scores(path, label, panels, hashes)
        for key in ('parent_sha256', 'train_sha256', 'bucket_sha256', 'model'):
            history.require(metadata[label][key] == metadata['parent'][key], f'{label}: {key} differs from parent scores')
    history.save_json(args.output, dict(panel_sha256=hashes, artifacts=metadata, draws=history.DRAWS, seed=history.SEED,
                      direction='(checkpoint A - parent A) - (checkpoint B - parent B), lower is better. Contrasts subtract the reference paired change.',
                      aggregation='Pair-weighted means and bootstrap clustered by answer token',
                      gaps=summarize(panels, scores, args.pair)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    scorer = commands.add_parser('score')
    comparer = commands.add_parser('compare')
    for command in (scorer, comparer):
        for name in ('panel', 'output'):
            command.add_argument(f'--{name}', type=Path, required=True)
    for name in ('parent', 'data'):
        scorer.add_argument(f'--{name}', type=Path, required=True)
    scorer.add_argument('--case', type=case_arg, action='append', default=[])
    scorer.add_argument('--skip-parent', action='store_true')
    comparer.add_argument('--scores', type=Path, required=True)
    comparer.add_argument('--labels', type=label_arg, nargs='+', required=True)
    comparer.add_argument('--pair', type=pair_arg, action='append', default=[])
    args = parser.parse_args(argv)
    (score if args.command == 'score' else compare)(args)


if __name__ == '__main__':
    main()
