"""Reevaluate the sealed E62d endpoint at three read strengths."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np


STEP, TOKENS = 1932, 506_291_456
RULE = 'soft_detach'
STRENGTHS = {'deploy': .25, 'full': .5, 'off': 0.}
PAIRS = (('full', 'deploy'), ('off', 'deploy'), ('deploy', 'e62f'),
         ('full', 'e62f'), ('off', 'e62f'), ('full', 'e62h'))


def read_scope(model_api, condition):
    strength = STRENGTHS[condition]
    if condition == 'deploy':
        return nullcontext()
    original = model_api.mix_soft_read

    def mix(attention, *args, training):
        if condition == 'off':
            return attention
        return original(attention, *args, training=True)

    assert strength in (0., .5)
    return patch.object(model_api, 'mix_soft_read', mix)


def load_checkpoint(path, runner, sha, final_sha, contract_sha):
    def sealed_sha(file):
        digest = sha(file)
        assert digest == final_sha, 'Local state differs from the sealed E62d final.pt'
        return digest

    state, digest = runner.read_state(path, sealed_sha, contract_sha256=contract_sha, rule=RULE)
    assert (state['optimizer_step'], state['tokens_seen']) == (STEP, TOKENS)
    return state['model'], digest


def summary_rows(sums, counts, columns, weights, recurrence):
    for run, reference in PAIRS:
        delta = sums[run] - sums[reference]
        recurrence.check_partition(delta, columns)
        for row in recurrence.paired_statistics(delta, counts, columns, weights):
            yield dict(run=run, reference=reference, step=STEP, tokens_seen=TOKENS, **row)


def read_arm(u, compare, runner, root, metadata, rule, base_source, original_contract, evaluation, ids, masks):
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert digest == metadata['manifest_sha256'] and manifest['kind'] == 'v5_e62_run', root
    files = manifest['files']
    assert files == metadata['files'] and (manifest['step'], manifest['tokens']) == (STEP, TOKENS), root
    stem = f'heldout_{STEP:09d}'
    names = ('contract.json', f'{stem}.json', f'{stem}.npz')
    used = {name: files[name] for name in names}
    u.check_files(root, used)
    receipt = u.read(root / 'contract.json')
    contract = receipt['contract']
    assert receipt == metadata['contract']
    assert receipt['sha256'] == compare.json_digest(contract) == manifest['contract_sha256']
    assert contract['rule'] == rule and contract['evaluation'] == evaluation
    assert contract['original_contract'] == original_contract
    assert contract['inputs']['a0_manifest_sha256'] == base_source['manifest_sha256']
    assert contract['inputs']['files'] == base_source['files']
    with np.load(root / names[2], allow_pickle=False) as payload:
        assert (payload['step'].item(), payload['tokens'].item()) == (STEP, TOKENS)
        np.testing.assert_array_equal(payload['seq_ids'], ids, err_msg=root.name)
        loss = payload['loss']
    assert loss.dtype == np.float32 and loss.shape == masks['all'].shape, root
    heldout = u.read(root / names[1])
    assert (heldout['step'], heldout['tokens']) == (STEP, TOKENS)
    assert heldout['sha'] == used[names[2]] and heldout['source'] == base_source['files']['eval.npy']
    assert heldout['bias_unchanged'] is True and heldout['metrics'] == runner.panel_metrics(loss, masks)
    assert manifest['final_sha256'] == files['final.pt']
    origin = dict(manifest=str(path), manifest_sha256=digest, files=used,
                  contract_sha256=receipt['sha256'], final_sha256=files['final.pt'])
    return loss, origin, contract['code']


def run(tag, panel_tag, state_path):
    # Import the runtime through the caller's PYTHONPATH, including frozen copies.
    import e62_model as model_api
    import e62_core as kernel
    import e62_run as runner
    import e53_match
    import a0_eval
    import e62_compare as compare
    import e62_recurrence as recurrence
    import torch
    import universal as u

    started = monotonic()
    assert tag.isidentifier() and panel_tag.isidentifier() and tag not in (panel_tag, *recurrence.RUNS)
    analysis = u.ROOT / 'analysis'
    panel, out = analysis / panel_tag, analysis / tag
    out.mkdir(exist_ok=False)
    panel_path = panel / 'manifest.json'
    panel_sha = u.sha(panel_path)
    manifest = u.read(panel_path)
    assert manifest['kind'] == 'v5_e62_compare'
    u.check_files(panel, manifest['files'])
    settings = u.read(panel / 'settings.json')
    assert settings == manifest['settings'] and settings['order'] == list(recurrence.RUNS)
    assert settings['steps'] == list(recurrence.STEPS) and settings['steps'][-1] == STEP
    assert (settings['seed'], settings['draws'], settings['interval']) == (compare.SEED, compare.DRAWS, .95)
    for module in (a0_eval, compare):
        file = Path(module.__file__).resolve()
        assert u.sha(file) == manifest['files'][f'src/{file.name}'], file

    base = u.ROOT / 'inputs' / 'a0'
    assert base == a0_eval.BASE
    base_source = settings['source']
    base_manifest = base / 'manifest.json'
    assert u.sha(base_manifest) == base_source['manifest_sha256']
    assert u.read(base_manifest)['files'] == base_source['files']
    base_files = {name: base_source['files'][name] for name in ('reference.json', 'eval.npy', 'words.npy')}
    u.check_files(base, base_files)
    reference = u.read(base / 'reference.json')
    evaluation = settings['evaluation']
    assert (evaluation['batch'], evaluation['chunk_tokens']) == (runner.EVAL_BATCH, runner.EVAL_CHUNK)
    ids = runner.evaluation_ids(256)
    np.testing.assert_array_equal(evaluation['seq_ids'], ids)
    raw = np.load(base / 'eval.npy', mmap_mode='r', allow_pickle=False)
    span = recurrence.SPAN
    assert raw.shape == (1024 * span + 1,) and span == kernel.SPAN == 2048
    masks = {name: mask[ids] for name, mask in a0_eval.panels().items()}
    assert {name: int(mask.sum()) for name, mask in masks.items()} == evaluation['denominators']
    assert int(masks['all'].sum()) == evaluation['full_targets'] == 256 * span
    x, y = (part.reshape(1024, span)[ids] for part in (raw[:-1], raw[1:]))
    groups = recurrence.group_masks(masks, *recurrence.classify(x, y))
    columns = tuple(groups)
    counts = np.stack([mask.sum(axis=1) for mask in groups.values()], axis=1)
    recurrence.check_partition(counts, columns)

    archived, origins = {}, {}
    for arm, rule in zip(recurrence.RUNS, recurrence.RULES, strict=True):
        archived[arm], origins[arm], branch_code = read_arm(
            u, compare, runner, analysis / arm, settings['arms'][arm], rule, base_source,
            reference['contract_sha256'], evaluation, ids, masks)
        if arm == 'e62d':
            soft_code = branch_code
    runtime = (kernel, model_api, runner, e53_match)
    frozen = {}
    for module in runtime:
        file = Path(module.__file__).resolve()
        entry, = (name for name in soft_code if Path(name).name == file.name)
        digest = soft_code[entry]
        name = f'src/{entry}'
        assert u.sha(file) == digest == settings['arms']['e62d']['files'][name], file
        frozen[name] = digest
        origins['e62d']['files'][name] = digest
    u.check_files(analysis / 'e62d', frozen)
    assert kernel.RecallMoE is model_api.RecallMoE

    script = Path(__file__).resolve()
    src = out / 'src'
    src.mkdir()
    paths = (script, script.with_name('test_e62_strength.py'),
             *(Path(m.__file__).resolve() for m in (*runtime, recurrence, a0_eval, compare, u)))
    code = {}
    for path in paths:
        digest = u.sha(path)
        shutil.copyfile(path, src / path.name)
        code[path.name] = dict(path=str(path), sha256=digest)
    for name, digest in frozen.items():
        assert code[Path(name).name]['sha256'] == digest
    u.check_files(src, {name: entry['sha256'] for name, entry in code.items()})

    state_path = state_path.resolve()
    soft = origins['e62d']
    weights, state_sha = load_checkpoint(state_path, runner, u.sha, soft['final_sha256'], soft['contract_sha256'])
    device = runner.configure_cuda()
    with torch.device('cpu'):
        model = model_api.RecallMoE(reference['config']['model'])
        model.enable_recall(RULE)
        model.load_state_dict(weights, strict=True)
    del weights
    model.to(device).eval()
    parameters = tuple(model.parameters())
    versions = tuple(p._version for p in parameters)
    timing = {}
    losses = {'e62f': archived['e62f'], 'e62h': archived['e62h']}
    with torch.no_grad():
        for condition in STRENGTHS:
            start = monotonic()
            with read_scope(model_api, condition):
                loss = kernel.evaluate(model, raw, ids, batch_size=runner.EVAL_BATCH, chunk_tokens=runner.EVAL_CHUNK)
            torch.cuda.synchronize(device)
            timing[condition] = monotonic() - start
            assert all(not module.training for module in model.modules())
            assert tuple(p._version for p in model.parameters()) == versions, condition
            assert loss.dtype == np.float32 and loss.shape == masks['all'].shape
            if condition == 'deploy':
                assert np.array_equal(loss, archived['e62d']), 'Deploy must exactly reproduce sealed E62d loss'
            losses[condition] = loss

    sums = {name: recurrence.sequence_sums(loss, groups) for name, loss in losses.items()}
    draws = compare.bootstrap_weights(len(ids))
    compare.write_csv(out / 'summary.csv', summary_rows(sums, counts, columns, draws, recurrence))
    ns = counts.sum(axis=0)
    absolute = []
    for name, values in sums.items():
        for (bucket, layer, group), n, total in zip(columns, ns, values.sum(axis=0), strict=True):
            absolute.append(dict(run=name, step=STEP, tokens_seen=TOKENS, bucket=bucket, layer=layer, group=group,
                                 n=int(n), nll_sum=float(total), nll=recurrence.ratio(total, n)))
    compare.write_csv(out / 'absolute.csv', absolute)
    loss_files = {}
    for name, loss in losses.items():
        path = out / f'{name}.npz'
        with path.open('xb') as handle:
            np.savez_compressed(handle, step=STEP, tokens=TOKENS, seq_ids=ids, loss=loss)
        loss_files[name] = dict(path=path.name, sha256=u.sha(path))
    for path, digest in ((panel_path, panel_sha), (base_manifest, base_source['manifest_sha256']),
                         *((Path(item['manifest']), item['manifest_sha256']) for item in origins.values())):
        assert u.sha(path) == digest, path
    record = dict(command=sys.orig_argv, cwd=str(Path.cwd()), pythonpath=os.environ.get('PYTHONPATH'),
                  environment=dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__),
                                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device)),
                  panel=dict(manifest=str(panel_path), manifest_sha256=panel_sha, files=manifest['files']),
                  a0=dict(manifest=str(base_manifest), manifest_sha256=base_source['manifest_sha256'], files=base_files),
                  arms=origins, state=dict(path=str(state_path), sha256=state_sha, strict_model_load=True),
                  code=code, evaluation=evaluation, step=STEP, tokens=TOKENS, strengths=STRENGTHS, pairs=PAIRS,
                  loss_files=loss_files, deploy_exact=True, parameter_versions_unchanged=True, load_bias_unchanged=True,
                  eval_seconds=timing, elapsed_seconds=monotonic() - started, seed=compare.SEED, draws=len(draws),
                  interval=.95, estimand='Run minus reference at one checkpoint. Paired sequence resampling. '
                  'Group means divide by group targets. Contributions divide by the original bucket targets. '
                  'Exact-token suggestions classify positions offline using the target only to score correctness.')
    u.save(out / 'settings.json', record)
    u.seal(out, dict(kind='v5_e62_strength', settings=record))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('panel')
    parser.add_argument('--state', type=Path, required=True)
    args = parser.parse_args(argv)
    return run(args.tag, args.panel, args.state)


if __name__ == '__main__':
    main()
