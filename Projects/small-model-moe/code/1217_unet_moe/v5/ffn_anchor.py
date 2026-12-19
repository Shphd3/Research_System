"""Isolate shared utility learning for swaps that keep the top-ranked expert."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_allocation as a
import ffn_switch as f


route, nr = a.route, a.nr
SIZE = a.SCOPES['anchor']
FAMILIES = {**a.FAMILIES, 'ID_fixed': a.FAMILIES['ID']}
ARCHIVED = dict(joint_ID='ID', joint_rank='rank', joint_noise='noise', RX='RX')
POLICIES = ('native', 'oracle', *FAMILIES, *ARCHIVED, 'ID_displaced', 'ID_forced')
TAGS = tuple(f'f03cap{i}' for i in range(1, 5))


def tune(read, deltas, fit, ce, span):
    totals = fit['weights'].new_zeros(len(a.ALPHAS))
    for part in route.parts(span):
        local = slice(part.start - span.start, part.stop - span.start)
        labels = torch.as_tensor(ce[local, ..., :SIZE], dtype=torch.float64, device=totals.device).flatten(0, 1)
        predicted = a.predict(read, deltas, fit, part)
        action = f.choose(predicted, SIZE)
        chosen = labels.expand(len(a.ALPHAS), -1, -1).gather(-1, action[..., None])
        totals += chosen.squeeze(-1).sum(-1)
    nll = (totals / ce[..., 0].size).cpu().numpy()
    return nll, int(nll.argmin())


def infer(read, deltas, fit, selected, span, length):
    """Freeze the selected alpha and emit predictions without answer labels."""
    bank = dict(fit, weights=fit['weights'][selected:selected + 1], intercept=fit['intercept'][selected:selected + 1])
    scores = np.empty((span.stop - span.start, length, SIZE), dtype=np.float64)
    for part in route.parts(span):
        local = slice(part.start - span.start, part.stop - span.start)
        scores[local] = a.predict(read, deltas, bank, part)[0].reshape(-1, length, SIZE).cpu().numpy()
    return scores, scores.argmax(-1).astype(np.uint8)


def fit_policies(source, arrays, fit_ce, tune_ce, device, emit):
    fit_span, tune_span, test = (a.SPLITS[key] for key in ('fit', 'tune', 'test'))
    columns = np.broadcast_to(np.arange(a.EXPERTS, dtype=np.uint8), arrays['ranks'].shape)
    noise = np.random.default_rng(a.NOISE_SEED).permuted(columns, axis=-1)
    actions, predictions, coefficients, diagnostics, timing = {}, {}, {}, [], {}
    for policy, (family, alignment) in FAMILIES.items():
        penalty_count = a.ALTERNATIVES if policy == 'ID_fixed' else SIZE - 1
        width = f.R_WIDTH + (arrays['feature_ffn'].shape[-1] if family == 'RX' else 0)
        read, deltas = a.readers(source, arrays, family, alignment, noise, device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        fit = a.fit_joint(read, deltas, width, fit_ce, fit_span, device,
                          alternatives=SIZE - 1, penalty_count=penalty_count)
        torch.cuda.synchronize(device)
        fitted = perf_counter()
        nll, selected = tune(read, deltas, fit, tune_ce, tune_span)
        tuned = perf_counter()
        predictions[policy], actions[policy] = infer(read, deltas, fit, selected, test, fit_ce.shape[1])
        timing[policy] = dict(fit_seconds=fitted - start, tune_seconds=tuned - fitted,
                              predict_seconds=perf_counter() - tuned,
                              gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                              gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        emit('family_complete', policy=policy, **timing[policy])
        for key, value in fit.items():
            coefficients[f'{policy}/{key}'] = value.cpu().numpy()
        coefficients[f'{policy}/alpha_index'] = np.asarray(selected)
        fit_n, tune_n = fit_ce[..., 0].size, tune_ce[..., 0].size
        for i, alpha in enumerate(a.ALPHAS):
            diagnostics.append(dict(policy=policy, scope='anchor', family=family, alignment=alignment,
                                    alternatives=SIZE - 1, penalty_count=penalty_count, alpha=alpha,
                                    selected=i == selected, tune_nll=float(nll[i]), ridge_lambda=penalty_count * fit_n * alpha,
                                    fit_n=fit_n, tune_n=tune_n, predict_n=actions[policy].size, width=width,
                                    fitted_parameters=a.EXPERTS * width + SIZE - 1,
                                    mac_per_position=a.EXPERTS * (width + SIZE - 1)))
    actions['ID_displaced'] = f.displace(actions['ID'])
    actions['ID_forced'] = (1 + predictions['ID'][..., 1:].argmax(-1)).astype(np.uint8)
    return actions, predictions, coefficients, diagnostics, timing, noise[test]


def open_baseline(u, tag, tags):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_allocation'
    u.check_files(root, manifest['files'])
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings']
    assert set(settings['runs']) == set(tags) == manifest['sources'].keys()
    assert settings['rank_pairs'] == [list(pair) for pair in a.PAIRS]
    assert settings['scopes'] == a.SCOPES and settings['policies'] == list(a.POLICIES)
    assert settings['split_ranges'] == {key: list(span) for key, span in route.capture.SPLITS.items()}
    assert settings['action_axes'] == ['scope', 'policy', 'document', 'position']
    assert settings['prediction_axes'] == ['scope', 'prediction_policy', 'document', 'position', 'rank_pair']
    assert settings['noise_seed'] == a.NOISE_SEED
    assert settings['baseline'] == manifest['baseline']
    parent = manifest['baseline']
    assert u.sha(Path(parent['path'])) == parent['sha256']
    for filename, sha in manifest['code'].items():
        assert manifest['files']['src/' + Path(filename).name] == sha
    assert u.sha(path) == digest
    return root, manifest, dict(path=str(path), sha256=digest)


def archived_actions(archive, test_ce, coords, noise):
    """Bind the archived choices to the same ranked CE and document coordinates."""
    np.testing.assert_array_equal(archive['scopes'], tuple(a.SCOPES))
    np.testing.assert_array_equal(archive['policies'], a.POLICIES)
    np.testing.assert_array_equal(archive['prediction_policies'], tuple(a.FAMILIES))
    np.testing.assert_array_equal(archive['rank_pairs'], a.PAIRS)
    for key in ('line', 'index'):
        np.testing.assert_array_equal(archive[key], coords[key], err_msg=key)
    np.testing.assert_array_equal(archive['rank_ce'], test_ce, err_msg='Rank CE, including native')
    np.testing.assert_array_equal(archive['noise_columns'], noise)
    np.testing.assert_array_equal(archive['donor'], np.roll(np.arange(len(test_ce)), 1))
    scope = tuple(a.SCOPES).index('anchor')
    actions = archive['actions']
    assert actions.dtype == np.uint8 and actions.shape == (len(a.SCOPES), len(a.POLICIES), *test_ce.shape[:2])
    anchor = actions[scope]
    assert (anchor < SIZE).all() and not anchor[a.POLICIES.index('native')].any()
    np.testing.assert_array_equal(anchor[a.POLICIES.index('oracle')], test_ce[..., :SIZE].argmin(-1))
    old = archive['predicted_advantage'][scope, ..., :SIZE]
    assert old.shape == (len(a.FAMILIES), *test_ce.shape[:2], SIZE)
    for policy, scores in zip(a.FAMILIES, old, strict=True):
        assert not scores[..., 0].any()
        np.testing.assert_array_equal(scores.argmax(-1), anchor[a.POLICIES.index(policy)])
    return {policy: anchor[a.POLICIES.index(previous)] for policy, previous in ARCHIVED.items()}


def summarize(identity, sums, loads, counts, n_models):
    totals, chosen = sums.sum(axis=1), loads.sum(axis=1)
    native = totals[POLICIES.index('native'), :, 0]
    support = counts.sum(0)
    for i, policy in enumerate(POLICIES):
        for j, bucket in enumerate(nr.BUCKETS):
            n = int(support[j])
            denominator = n * n_models
            loss, switched, harmful, beneficial, harm, win = totals[i, j]
            row = dict(**identity, scope='anchor', policy=policy, bucket=bucket, n=n, n_models=n_models,
                       model_token_count=denominator, nondeployable=policy in ('oracle', 'ID_displaced'),
                       nll_sum=float(loss), nll=float(loss / denominator) if denominator else None,
                       delta_vs_native=float((loss - native[j]) / denominator) if denominator else None,
                       switched=int(switched), switch_fraction=float(switched / denominator) if denominator else None,
                       harmful=int(harmful), beneficial=int(beneficial), harm_total=float(harm), win_total=float(win))
            for action, count in enumerate(chosen[i, j]):
                row[f'chosen_{action}'] = int(count)
                row[f'chosen_fraction_{action}'] = float(count / denominator) if denominator else None
            yield row


def paired_rows(sums, counts, *, draws=f.DRAWS):
    comparisons = dict.fromkeys([*((policy, 'native') for policy in POLICIES if policy != 'native'),
                                 *(('ID', policy) for policy in POLICIES if policy != 'ID'),
                                 ('rank', 'joint_rank'), ('ID_R', 'rank_R'), ('ID_fixed', 'joint_ID')])
    pending = iter(comparisons)
    while batch := list(islice(pending, 16)):
        delta = np.stack([sums[:, POLICIES.index(policy), ..., 0] - sums[:, POLICIES.index(ref), ..., 0]
                          for policy, ref in batch], axis=2)
        labels = (dict(scope='anchor', policy=policy, reference_scope='anchor', reference=ref, bucket=bucket)
                  for policy, ref in batch for bucket in nr.BUCKETS)
        stats = nr.bootstrap(delta, counts, seed=f.SEED, draws=draws)
        yield from (dict(**label, **stat) for label, stat in zip(labels, stats, strict=True))


def run(name, tags, baseline):
    import universal as u
    import util

    assert len(tags) == len(TAGS) and set(tags) == set(TAGS)
    assert name.isidentifier() and baseline.isidentifier() and name not in (*tags, baseline) and baseline not in tags
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    root, prior, baseline_binding = open_baseline(u, baseline, tags)
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    src = out / 'src'
    src.mkdir()
    modules = (sys.modules[__name__], a, f, f.opportunity, route, route.capture, route.utility, nr, route.report,
               route.capture.sae_collect, sys.modules['ffn_credit'], u, util)
    paths = [Path(module.__file__).resolve() for module in modules]
    code = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    checked, sources, timings = {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    results, all_loads, model_rows, tune_rows = [], [], [], []
    test = a.SPLITS['test']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            def emit(event, **fields):
                line = json.dumps(dict(event=event, run=tag, **fields), allow_nan=False)
                progress.write(line + '\n')
                print(line, flush=True)

            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            assert prior['sources'][tag] == identity
            assert prior['settings']['split_hashes'] == source['split_hashes']
            provenance = source['provenance']
            capture = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture)
            fingerprints.add(fingerprint)
            lms.add(lm)
            a.check_splits(source)
            docs = source['docs']
            if not sources:
                reference_docs = docs
                masks = {key: docs[key][test] for key in nr.BUCKETS}
                counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
            else:
                for key, reference in reference_docs.items():
                    assert docs[key].dtype == reference.dtype, key
                    np.testing.assert_array_equal(docs[key], reference, err_msg=f'{tag}/{key}')
            sources[tag] = identity
            emit('source_verified', capture=capture, sha256=identity['sha256'])
            fit_ce, tune_ce = (rank_ce[a.SPLITS[key], ..., :SIZE] for key in ('fit', 'tune'))
            actions, predictions, coefficients, tuning, timings[tag], noise = fit_policies(
                source, arrays, fit_ce, tune_ce, device, emit)
            coords = dict(line=docs['line'][test], index=docs['index'][test], rank_pairs=a.PAIRS[:SIZE],
                          position=np.arange(rank_ce.shape[1]))
            test_ce = rank_ce[test]
            member = f'{tag}/test_actions.npz'
            assert prior['settings']['arrays'][member] == prior['files'][member]
            with np.load(route.report.member(root, prior, member), allow_pickle=False) as archive:
                actions.update(archived_actions(archive, test_ce, coords, noise))
            ce = test_ce[..., :SIZE]
            actions['native'] = np.zeros(ce.shape[:2], dtype=np.uint8)
            actions['oracle'] = ce.argmin(-1).astype(np.uint8)
            choices = np.stack([actions[policy] for policy in POLICIES])
            sums, loads = f.document_results(ce, choices, masks)
            assert not loads[..., SIZE:].any()
            loads = loads[..., :SIZE]
            np.testing.assert_array_equal(loads.sum(-1), np.broadcast_to(counts, loads.shape[:-1]))
            results.append(sums)
            all_loads.append(loads)
            label = dict(run=tag, capture=capture, lm=lm)
            model_rows.extend(summarize(label, sums, loads, counts, 1))
            tune_rows.extend(dict(**label, **row) for row in tuning)
            target = out / tag
            target.mkdir()
            np.savez_compressed(target / 'test_actions.npz', actions=choices, rank_ce=ce, policies=POLICIES,
                                predicted_advantage=np.stack([predictions[key] for key in FAMILIES]),
                                prediction_policies=tuple(FAMILIES), noise_columns=noise,
                                ranks=arrays['ranks'][test], donor=np.roll(np.arange(len(ce)), 1), **coords)
            np.savez_compressed(target / 'document_sums.npz', sums=sums, loads=loads, counts=counts,
                                policies=POLICIES, buckets=nr.BUCKETS, measures=f.MEASURES, **coords)
            np.savez_compressed(target / 'ridge_coefficients.npz', alphas=a.ALPHAS, **coefficients)
            emit('model_complete', test_positions=ce[..., 0].size, actions_sha256=u.digest(choices))
            del source, arrays, rank_ce, fit_ce, tune_ce, test_ce, ce, predictions
        assert captures == set(f.opportunity.CAPTURES)
        model_sums = np.stack(results)
        pooled = summarize(dict(run='pooled', capture='pooled', lm='pooled'), model_sums.sum(0),
                           np.stack(all_loads).sum(0), counts, len(tags))
        for file, rows in (('model_summary', model_rows), ('pooled', list(pooled)), ('tune', tune_rows),
                           ('paired', list(paired_rows(model_sums, counts)))):
            nr.write_csv(out / f'{file}.csv', rows)
        progress.write(json.dumps(dict(event='bootstrap_complete', seed=f.SEED, draws=f.DRAWS)) + '\n')

    for binding in (baseline_binding, prior['baseline']):
        assert u.sha(Path(binding['path'])) == binding['sha256']
    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            assert u.sha(Path(binding['path'])) == binding['sha256']
    nr.verify_upstream(u, checked, {})
    assert all(u.sha(path) == u.sha(src / path.name) == code[str(path)] for path in paths)
    outputs = {file.relative_to(out).as_posix(): u.sha(file) for file in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, baseline=baseline_binding,
                    scope='anchor', rank_pairs=a.PAIRS[:SIZE], policies=POLICIES, families=FAMILIES,
                    archived_policies=ARCHIVED, split_ranges=route.capture.SPLITS,
                    split_hashes=prior['settings']['split_hashes'], batch_documents=route.BATCH,
                    alphas=a.ALPHAS, noise_seed=a.NOISE_SEED, timings=timings, arrays=outputs,
                    fit='FIT-only feature standardization and separate action centering. Use the first two CE differences. Action intercepts are unpenalized. Lambda is 2*N*alpha, or 5*N*alpha for ID_fixed.',
                    selection='First alpha minimizing realized TUNE NLL among three actions. TEST predictions and choices use frozen fits. The native score is zero and wins ties. Forced excludes native. Displaced rolls ID actions one document at fixed position.',
                    accounting='Per-position MACs count four dense utility projections and two four-column action products. Forced and displaced reuse predictions or actions.',
                    action_axes=['policy', 'document', 'position'],
                    prediction_axes=['prediction_policy', 'document', 'position', 'rank_pair'],
                    coefficient_axes=dict(weights=['alpha', 'feature', 'utility_column'], intercept=['alpha', 'alternate_rank_pair']),
                    document_sum_axes=['policy', 'document', 'bucket', 'measure'],
                    load_axes=['policy', 'document', 'bucket', 'rank_pair'],
                    bootstrap=dict(seed=f.SEED, draws=f.DRAWS, draw_batch=nr.DRAW_BATCH,
                                   contrast='Policy minus reference NLL over paired documents and fixed models'),
                    dtype='float64', tf32=False, deterministic=True, torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_ffn_anchor', sources=sources, baseline=baseline_binding, upstream=checked,
                     code=code, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in outputs.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--baseline', default='f04dev')
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.baseline)


if __name__ == '__main__':
    main()
