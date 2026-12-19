"""Evaluate fixed E62 checkpoints on a disjoint DCLM validation window."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
from hashlib import sha256
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np


ROWS, SPAN, BLOCK, UNIT = 1024, 2048, 256, 8
OFFSET, EOS, HISTORICAL_END = 83_886_080, 151645, 4_212_958
VALIDATION_BYTES = 459_952_424
TRAIN_MANIFEST_SHA = '8a91bdbb0eb537bd80612015b99f178ca1cbb54a2fa7cf8442ab1eae7f0a2f2d'
RANKS_SHA = '1e60933caaac4df5a599e4e14e616fdb095d0df88d54716fac216c39d8fa0a6a'
ARMS = ('e62f', 'e62h', 'e62d')
MODELS = {'start': 'standard', 'e62f': 'standard', 'e62h': 'rec_match_half', 'e62d': 'soft_detach'}
CONDITIONS = {'start': 'start', 'native': 'e62f', 'exact_half': 'e62h', 'exact_full': 'e62h',
              'soft_half': 'e62d', 'soft_full': 'e62d'}
PAIRS = (*((name, 'start') for name in tuple(CONDITIONS)[1:]),
         *((name, 'native') for name in tuple(CONDITIONS)[2:]),
         ('soft_full', 'exact_full'), ('soft_full', 'exact_half'), ('soft_full', 'soft_half'),
         ('exact_full', 'exact_half'), ('soft_half', 'exact_half'))


def extract(tokens, offset, length):
    for left in range(offset, len(tokens), 1 << 20):
        matches = np.flatnonzero(tokens[left:left + (1 << 20)] == EOS)
        if matches.size:
            start = left + int(matches[0]) + 1
            stop = start + length
            assert stop <= len(tokens), 'Incomplete window after the first EOS'
            return tokens[start:stop], start, stop
    raise ValueError('No EOS at or after the fixed offset')


def bucket_masks(raw, words):
    """Match A0 first occurrence within each row, including the current input."""
    rows, span = words.shape
    windows = np.lib.stride_tricks.sliding_window_view(raw, span + 1)[::span]
    assert windows.shape == (rows, span + 1)
    prior = np.ones_like(words, dtype=bool)
    for row, window in zip(prior, windows, strict=True):
        first = np.unique(window, return_index=True)[1]
        row[first[first > 0] - 1] = False
    tail = words == 2
    return dict(all=np.ones_like(prior), common=words == 0, middle=words == 1,
                tail=tail, tail_first=tail & ~prior, tail_seen=tail & prior)


def word_classes(raw, ranks, shape):
    return np.searchsorted([500, 10000], ranks[raw[1:]], side='left').reshape(shape)


def read_scope(model_api, condition, soft_scope):
    if condition == 'soft_full':
        return soft_scope(model_api, 'full')
    if condition == 'exact_full':
        original = model_api.recall_read

        def full(*args, cue, alpha_scale):
            return original(*args, cue=cue, alpha_scale=1.)

        return patch.object(model_api, 'recall_read', full)
    return nullcontext()


def aggregate_rows(compare, sums, counts, weights, *, unit=UNIT, block=BLOCK):
    def grouped(values):
        return values.reshape(-1, unit, values.shape[-1]).sum(axis=1)

    grouped_counts = grouped(counts)
    for run, reference in PAIRS:
        actual, baseline = sums[run], sums[reference]
        for _, row in compare.paired_statistics(grouped(actual)[None], grouped(baseline)[None],
                                                grouped_counts, weights):
            units = row.pop('n_sequences')
            yield dict(run=run, reference=reference, n_sequences=len(counts), bootstrap_units=units, **row)


def block_rows(compare, sums, counts, *, block=BLOCK):
    for left in range(0, len(counts), block):
        rows = slice(left, left + block)
        n = counts[rows].sum(axis=0)
        for run, reference in PAIRS:
            actual, baseline = (sums[name][rows].sum(axis=0) for name in (run, reference))
            for bucket, count, a, b in zip(compare.BUCKETS, n, actual, baseline, strict=True):
                yield dict(run=run, reference=reference, first_seq_id=left, seq_id_stop=rows.stop,
                           bucket=bucket, n=int(count), run_nll=compare.ratio(a, count),
                           reference_nll=compare.ratio(b, count), delta_nats=compare.ratio(a - b, count))


def block_plan():
    return [(name, left) for name in CONDITIONS for left in range(0, ROWS, BLOCK)]


def block_name(condition, left):
    return f'{condition}_{left:04d}'


def check_prefix(directory, plan):
    names = [block_name(*entry) for entry in plan]
    found = {path.name for path in directory.iterdir()}
    assert found == set(names[:len(found)]), 'Stored blocks must form a unique prefix of the evaluation plan'
    return len(found)


def check_resume(out, settings, read):
    assert not (out / 'manifest.json').exists(), 'Run is already sealed'
    assert read(out / 'settings.json') == settings, 'Evaluation binding changed'


def read_block(u, panel_metrics, folder, binding, condition, ids, masks):
    assert {path.name for path in folder.iterdir()} == {'loss.npz', 'receipt.json'}
    path = folder / 'loss.npz'
    receipt = u.read(folder / 'receipt.json')
    assert receipt['binding_sha256'] == binding and receipt['condition'] == condition
    assert (receipt['first_seq_id'], receipt['seq_id_stop']) == (int(ids[0]), int(ids[-1]) + 1)
    assert math.isfinite(receipt['seconds']) and receipt['seconds'] >= 0.
    assert u.sha(path) == receipt['sha256'], path
    with np.load(path, allow_pickle=False) as payload:
        assert payload['condition'].item() == condition
        assert payload['seq_ids'].dtype == ids.dtype
        np.testing.assert_array_equal(payload['seq_ids'], ids)
        loss = payload['loss']
    assert loss.dtype == np.float32
    assert panel_metrics(loss, masks) == receipt['metrics']
    return loss, receipt


def publish_block(u, folder, binding, condition, ids, loss, metrics, seconds):
    # Publish the payload and receipt together on the output filesystem.
    with TemporaryDirectory(prefix='.e62_holdout_', dir=folder.parent.parent.parent) as staging:
        bundle = Path(staging) / 'block'
        bundle.mkdir()
        path = bundle / 'loss.npz'
        np.savez_compressed(path, condition=condition, seq_ids=ids, loss=loss)
        receipt = dict(binding_sha256=binding, condition=condition, first_seq_id=int(ids[0]),
                       seq_id_stop=int(ids[-1]) + 1, sha256=u.sha(path), metrics=metrics, seconds=seconds)
        u.save(bundle / 'receipt.json', receipt)
        assert not folder.exists()
        bundle.rename(folder)
    return receipt


@contextmanager
def own_output(out, resume):
    if not resume:
        out.mkdir(exist_ok=False)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def read_validation(u, identity_path):
    identity = u.read(identity_path)
    val = identity['validation']
    path = Path(val['file_path']).resolve(strict=True)
    manifest = Path(val['manifest_path']).resolve(strict=True)
    assert path == Path(val['source_path']) == Path(identity['training']['validation_source_path'])
    assert path.stat().st_size == val['size_bytes'] == VALIDATION_BYTES
    assert u.sha(manifest) == val['manifest_sha256'] == TRAIN_MANIFEST_SHA
    digest = u.sha(path)
    data = np.memmap(path, dtype=np.uint32, mode='r')
    raw, start, stop = extract(data, OFFSET, ROWS * SPAN + 1)
    assert start > HISTORICAL_END
    info = dict(identity=str(identity_path), identity_sha256=u.sha(identity_path), path=str(path), sha256=digest,
                manifest=str(manifest), manifest_sha256=TRAIN_MANIFEST_SHA, size_bytes=VALIDATION_BYTES,
                search_start_token=OFFSET, eos_id=EOS, eos_token_index=start - 1,
                start_token=start, stop_token_exclusive=stop, window_sha256=sha256(raw).hexdigest())
    return raw, info


def read_branch(u, compare, runner, root, metadata, rule, source, original, evaluation, stage, modules, start, end):
    manifest_path = root / 'manifest.json'
    manifest_sha = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    assert manifest_sha == metadata['manifest_sha256'] and manifest['kind'] == 'v5_e62_run'
    files = manifest['files']
    assert files == metadata['files'] and manifest['resume'] is None
    assert (manifest['start_step'], manifest['start_tokens']) == start
    assert (manifest['step'], manifest['tokens']) == end
    u.check_files(root, {'contract.json': files['contract.json']})
    receipt = u.read(root / 'contract.json')
    contract = receipt['contract']
    digest = receipt['sha256']
    assert receipt == metadata['contract'] and digest == compare.json_digest(contract) == manifest['contract_sha256']
    assert contract['rule'] == rule and contract['evaluation'] == evaluation
    assert (contract['start_step'], contract['start_tokens']) == start
    assert contract['original_contract'] == original
    assert (contract['inputs']['a0_manifest_sha256'], contract['inputs']['files'],
            contract['inputs']['milestone_state_sha256']) == (source['manifest_sha256'], source['files'], runner.MILESTONE_SHA)
    code = contract['code']
    frozen = {}
    for name, path in modules.items():
        if name.startswith('moe_baseline.'):
            entry = f"vendor/{name.replace('.', '/')}.py"
        else:
            entry, = (entry for entry in code if Path(entry).name == path.name)
        archive = f'src/{entry}'
        assert code[entry] == files[archive] == u.sha(path), path
        frozen[archive] = code[entry]
    u.check_files(root, frozen)
    path = stage / 'runs' / f'{root.name}.recovery' / 'rolling.pt'
    final_sha = files['final.pt']
    assert manifest['final_sha256'] == final_sha

    def sealed_sha(file):
        actual = u.sha(file)
        assert actual == final_sha, file
        return actual

    saved, state_sha = runner.read_state(path, sealed_sha, contract_sha256=digest, rule=rule)
    assert (saved['optimizer_step'], saved['tokens_seen']) == end
    assert saved['binding']['training_contract_sha256'] == original
    info = dict(manifest=str(manifest_path), manifest_sha256=manifest_sha, contract_sha256=digest,
                state=str(path), state_sha256=state_sha, rule=rule, step=end[0], tokens=end[1], frozen=frozen)
    return saved['model'], info


def publish_derived(out, generate, filename):
    # A resumed finalization accepts an existing table only when it is identical.
    with TemporaryDirectory(prefix='.e62_holdout_', dir=out.parent) as staging:
        candidate = Path(staging) / filename
        generate(candidate)
        target = out / filename
        if target.exists():
            assert target.read_bytes() == candidate.read_bytes(), target
        else:
            candidate.rename(target)


def run(tag, panel_tag, stage, *, resume=False):
    import e62_model as model_api
    import e62_core as kernel
    import e62_run as runner
    import e62_strength as strength
    import e62_compare as compare
    import e40_recall
    import e53_match
    import e1_model
    import a0_eval
    import torch
    import universal as u
    import moe_baseline.model as baseline_model
    import moe_baseline.train as baseline_train

    assert tag.isidentifier() and panel_tag.isidentifier() and tag not in (panel_tag, *ARMS)
    root = u.ROOT
    analysis = root / 'analysis'
    panel, out = analysis / panel_tag, analysis / tag
    stage = stage.resolve(strict=True)
    with own_output(out, resume):
        assert not (out / 'manifest.json').exists(), 'Run is already sealed'
        panel_path = panel / 'manifest.json'
        panel_sha = u.sha(panel_path)
        manifest = u.read(panel_path)
        assert manifest['kind'] == 'v5_e62_compare'
        u.check_files(panel, manifest['files'])
        panel_settings = u.read(panel / 'settings.json')
        assert panel_settings == manifest['settings'] and panel_settings['order'] == list(ARMS)
        start = kernel.START_STEP, kernel.START_TOKENS
        end = strength.STEP, strength.TOKENS
        assert (start, end) == ((1908, 500_000_000), (1932, 506_291_456))
        assert panel_settings['steps'] == list(range(start[0], end[0] + 1, 4))
        assert (panel_settings['seed'], panel_settings['draws'], panel_settings['interval']) == (
            compare.SEED, compare.DRAWS, .95)
        assert (runner.EVAL_ROWS, kernel.SPAN, runner.EVAL_BATCH, runner.EVAL_CHUNK) == (ROWS, SPAN, 2, 128)
        evaluation = panel_settings['evaluation']
        assert (evaluation['batch'], evaluation['chunk_tokens']) == (runner.EVAL_BATCH, runner.EVAL_CHUNK)
        assert evaluation['seq_ids'] == runner.evaluation_ids(256).tolist()
        assert kernel.RecallMoE is model_api.RecallMoE and model_api.recall_read is e40_recall.recall_read
        assert model_api.soft_match is e53_match.soft_match
        for module in (a0_eval, compare):
            path = Path(module.__file__).resolve()
            assert u.sha(path) == manifest['files'][f'src/{path.name}'], path

        base = root / 'inputs' / 'a0'
        base_manifest = base / 'manifest.json'
        base_source = panel_settings['source']
        assert base == a0_eval.BASE and u.sha(base_manifest) == base_source['manifest_sha256']
        a0 = u.read(base_manifest)
        assert a0['files'] == base_source['files']
        base_files = {name: a0['files'][name] for name in ('reference.json', 'batches.json', 'eval.npy', 'words.npy')}
        u.check_files(base, base_files)
        reference, history = (u.read(base / name) for name in ('reference.json', 'batches.json'))
        ranks_path = root.parent / '1118_narrow_expert_train' / '1118-training-unigram.npz'
        assert u.sha(ranks_path) == a0['sha'][str(ranks_path)] == RANKS_SHA
        with np.load(ranks_path, allow_pickle=False) as payload:
            ranks = payload['ranks']
        historical = np.load(base / 'eval.npy', allow_pickle=False)
        historical_words = np.load(base / 'words.npy', allow_pickle=False)
        np.testing.assert_array_equal(word_classes(historical, ranks, (ROWS, SPAN)), historical_words)
        for bucket, expected in a0_eval.panels().items():
            np.testing.assert_array_equal(bucket_masks(historical, historical_words)[bucket], expected, err_msg=bucket)
        identity_path = root.parent / '20261031_dense_order_aligned_moe_baseline' / 'runs/formal/data_identity.json'
        raw, validation = read_validation(u, identity_path)
        masks = bucket_masks(raw, word_classes(raw, ranks, (ROWS, SPAN)))
        counts = np.stack([masks[bucket].sum(axis=1) for bucket in compare.BUCKETS], axis=1)
        assert int(counts[:, 0].sum()) == ROWS * SPAN

        frozen = {m.__name__: Path(m.__file__).resolve() for m in (model_api, kernel, runner, e40_recall, e53_match,
                                                                 e1_model, baseline_model, baseline_train)}
        sources = dict(frozen)
        sources.update({m.__name__: Path(m.__file__).resolve() for m in (strength, compare, a0_eval, u)})
        script = Path(__file__).resolve()
        sources.update(e62_holdout=script, test_e62_holdout=script.with_name('test_e62_holdout.py'))
        code = {f'{name}.py': dict(path=str(path), sha256=u.sha(path)) for name, path in sources.items()}
        milestone = stage / 'state.pt'
        assert u.sha(milestone) == runner.MILESTONE_SHA
        saved = kernel.read_milestone(reference, milestone, history, baseline_train.json_digest)
        states = {'start': saved['model']}
        del saved
        origins = {'start': dict(state=str(milestone), state_sha256=runner.MILESTONE_SHA,
                                 rule='standard', step=start[0], tokens=start[1])}
        for name in ARMS:
            metadata = panel_settings['arms'][name]
            assert metadata['completion']['evaluated_steps'] == panel_settings['steps']
            assert not compare.contract_diff(panel_settings['arms'][ARMS[0]]['contract']['contract'],
                                             metadata['contract']['contract'])
            states[name], origins[name] = read_branch(u, compare, runner, analysis / name, metadata, MODELS[name],
                                                       base_source, reference['contract_sha256'], evaluation,
                                                       stage, frozen, start, end)
        device = runner.configure_cuda()
        props = torch.cuda.get_device_properties(device)
        plan = block_plan()
        settings = dict(validation=validation, ranks=dict(path=str(ranks_path), sha256=RANKS_SHA),
                        a0=dict(path=str(base_manifest), sha256=base_source['manifest_sha256'], files=base_files),
                        panel=dict(path=str(panel_path), sha256=panel_sha), models=origins, code=code,
                        runtime=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                     gpu=props.name, capability=[props.major, props.minor], precision='cuda:bfloat16',
                                     tf32=False, deterministic=True, workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']),
                        conditions=CONDITIONS, strengths=dict(exact_half=.25, exact_full=.5, soft_half=.25, soft_full=.5),
                        rows=ROWS, span=SPAN, rows_per_file=BLOCK, batch=runner.EVAL_BATCH, chunk=runner.EVAL_CHUNK,
                        pairs=[list(pair) for pair in PAIRS], plan=[list(entry) for entry in plan],
                        seed=compare.SEED, draws=compare.DRAWS, interval=.95, sequences_per_bootstrap_unit=UNIT,
                        bootstrap_units=ROWS // UNIT,
                        estimand='Run minus reference on fixed targets. Resample nonoverlapping contiguous eight-row '
                                 'blocks with common multiplicities and divide by resampled bucket token counts.')
        binding = compare.json_digest(settings)
        block_dir, src = out / 'blocks', out / 'src'
        if resume:
            check_resume(out, settings, u.read)
        else:
            block_dir.mkdir()
            src.mkdir()
            for name, path in sources.items():
                shutil.copyfile(path, src / f'{name}.py')
            u.save(out / 'launch.json', dict(command=sys.orig_argv, cwd=str(Path.cwd()),
                                             pythonpath=os.environ.get('PYTHONPATH')))
            u.save(out / 'settings.json', settings)
        u.check_files(src, {name: item['sha256'] for name, item in code.items()})
        completed = check_prefix(block_dir, plan)
        sums = {name: [] for name in CONDITIONS}
        evidence = []

        def consume(condition, loss, selected, folder, receipt):
            sums[condition].append(compare.sequence_sums(loss, selected))
            evidence.append(dict(path=str((folder / 'loss.npz').relative_to(out)), **receipt))

        def coordinates(condition, left):
            ids = np.arange(left, left + BLOCK, dtype=np.int64)
            return ids, {key: mask[ids] for key, mask in masks.items()}, block_dir / block_name(condition, left)

        for condition, left in plan[:completed]:
            ids, selected, folder = coordinates(condition, left)
            loss, receipt = read_block(u, runner.panel_metrics, folder, binding, condition, ids, selected)
            consume(condition, loss, selected, folder, receipt)
        model = active = None
        with torch.no_grad():
            for condition, left in plan[completed:]:
                name = CONDITIONS[condition]
                if name != active:
                    del model
                    with torch.device('cpu'):
                        model = model_api.RecallMoE(reference['config']['model'])
                        if name == 'start':
                            model.load_state_dict(states[name], strict=True)
                            model.enable_recall('standard')
                        else:
                            model.enable_recall(MODELS[name])
                            model.load_state_dict(states[name], strict=True)
                    model.to(device).eval()
                    versions = tuple(p._version for p in model.parameters())
                    active = name
                ids, selected, folder = coordinates(condition, left)
                tick = monotonic()
                with read_scope(model_api, condition, strength.read_scope):
                    loss = kernel.evaluate(model, raw, ids, batch_size=runner.EVAL_BATCH, chunk_tokens=runner.EVAL_CHUNK)
                torch.cuda.synchronize(device)
                seconds = monotonic() - tick
                assert all(not module.training for module in model.modules())
                assert tuple(p._version for p in model.parameters()) == versions
                metrics = runner.panel_metrics(loss, selected)
                receipt = publish_block(u, folder, binding, condition, ids, loss, metrics, seconds)
                consume(condition, loss, selected, folder, receipt)
                print(condition, left, seconds, metrics, flush=True)

        sums = {name: np.concatenate(parts) for name, parts in sums.items()}
        assert all(values.shape == counts.shape for values in sums.values())
        weights = compare.bootstrap_weights(ROWS // UNIT, draws=compare.DRAWS)
        publish_derived(out, lambda path: compare.write_csv(path, aggregate_rows(compare, sums, counts, weights)),
                        'summary.csv')
        publish_derived(out, lambda path: compare.write_csv(path, block_rows(compare, sums, counts)), 'blocks.csv')
        publish_derived(out, lambda path: u.save(path, dict(binding_sha256=binding, blocks=evidence)), 'evidence.json')
        assert u.sha(panel_path) == panel_sha and u.sha(base_manifest) == base_source['manifest_sha256']
        for name in ARMS:
            assert u.sha(Path(origins[name]['manifest'])) == origins[name]['manifest_sha256']
        u.seal(out, dict(kind='v5_e62_holdout', binding_sha256=binding, settings=settings))
        u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('panel')
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.panel, args.stage, resume=args.resume)


if __name__ == '__main__':
    main()
