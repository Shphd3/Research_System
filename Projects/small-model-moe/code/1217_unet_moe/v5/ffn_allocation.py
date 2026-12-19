"""Fit shared FFN utilities in expert-ID, rank, and randomized coordinates."""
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

import ffn_switch as f


route, nr = f.route, f.nr
PAIRS, EXPERTS, SCOPES, SPLITS, ALPHAS = f.PAIRS, f.EXPERTS, f.SCOPES, f.SPLITS, f.ALPHAS
ALTERNATIVES = len(PAIRS) - 1
NOISE_SEED = 121857
TRAVEL_BUCKETS = ('all', 'common', 'tail')
FAMILIES = dict(ID=('RX', 'ID'), rank=('RX', 'rank'), noise=('RX', 'noise'),
                ID_R=('R', 'ID'), rank_R=('R', 'rank'))
POLICIES = ('native', 'oracle', 'RX', *FAMILIES, 'ID_displaced', 'ID_forced', 'RX_displaced', 'fit_best')


def mixture_deltas(scores, ranks, column_ids, pairs):
    """Return [position, rank pair, utility column] changes from native weights."""
    ordered = scores.gather(-1, ranks)
    logits = ordered[..., pairs]
    weights = scores.new_zeros((*logits.shape[:-1], EXPERTS))
    weights.scatter_(-1, pairs.expand_as(logits), logits.softmax(-1))
    delta = weights - weights[..., :1, :]
    return torch.zeros_like(delta).scatter_(-1, column_ids.unsqueeze(-2).expand_as(delta), delta)


def readers(source, arrays, features, alignment, noise, device):
    pairs = torch.tensor(PAIRS, device=device)
    rank_columns = torch.arange(EXPERTS, device=device)

    def read(part):
        return f.features(source, arrays, features, part, device)

    def deltas(part):
        scores = torch.tensor(arrays['feature_current'][part], dtype=torch.float64, device=device).flatten(0, 1)
        ranks = torch.tensor(arrays['ranks'][part], dtype=torch.long, device=device).flatten(0, 1)
        columns = ranks
        if alignment == 'rank':
            columns = rank_columns.expand_as(ranks)
        elif alignment == 'noise':
            columns = torch.tensor(noise[part], dtype=torch.long, device=device).flatten(0, 1)
        return mixture_deltas(scores, ranks, columns, pairs)

    return read, deltas


def fit_joint(read, deltas, width, fit_ce, span, device, *, alternatives=5, penalty_count=5):
    """Accumulate normal equations with a separate intercept for each fitted action."""
    assert alternatives in range(1, ALTERNATIVES + 1)
    assert penalty_count in range(1, ALTERNATIVES + 1)
    ce = torch.as_tensor(fit_ce, dtype=torch.float64, device=device).flatten(0, 1)
    labels = ce[:, :1] - ce[:, 1:1 + alternatives]
    n = len(labels)
    label_mean = labels.mean(0)
    labels = labels - label_mean
    origin = read(slice(span.start, span.start + 1))[0].clone()
    offset = torch.zeros_like(origin)
    for part in route.parts(span):
        offset += (read(part) - origin).sum(0)
    offset /= n
    variance = torch.zeros_like(origin)
    for part in route.parts(span):
        centered = read(part).sub_(origin).sub_(offset)
        variance += centered.square().sum(0)
    sd = (variance / n).sqrt()
    constant = sd == 0
    fit = dict(origin=origin, centered_mean=offset, scale=sd.masked_fill(constant, 1.), constant=constant)

    columns = EXPERTS * width
    gram = ce.new_zeros((columns, columns))
    rhs = ce.new_zeros((columns, 1))
    design_sum = ce.new_zeros((alternatives, columns))
    cursor = 0
    for part in route.parts(span):
        x = route.standardize(read(part), fit)
        delta = deltas(part)
        stop = cursor + len(x)
        for a in range(alternatives):
            # Feature-major order matches the final [feature, expert] coefficient matrix.
            design = (x.unsqueeze(-1) * delta[:, a + 1, None, :]).flatten(1)
            gram.addmm_(design.T, design)
            rhs.addmm_(design.T, labels[cursor:stop, a:a + 1])
            design_sum[a] += design.sum(0)
        cursor = stop
    assert cursor == n
    design_mean = design_sum / n
    gram.addmm_(design_mean.T, design_sum, alpha=-1.)
    weights, intercepts = [], []
    for alpha in ALPHAS:
        system = gram.clone()
        system.diagonal().add_(penalty_count * n * alpha)
        weight = torch.cholesky_solve(rhs, torch.linalg.cholesky(system)).squeeze(-1)
        weights.append(weight.reshape(width, EXPERTS))
        intercepts.append(label_mean - design_mean @ weight)
    return dict(fit, weights=torch.stack(weights), intercept=torch.stack(intercepts))


def predict(read, deltas, fit, part):
    utility = route.standardize(read(part), fit) @ fit['weights']
    delta = deltas(part)[:, 1:1 + fit['intercept'].shape[-1]]
    raw = torch.matmul(delta, utility.unsqueeze(-1)).squeeze(-1) + fit['intercept'].unsqueeze(-2)
    return f.advantages(raw)


def tune(read, deltas, fit, tune_ce, span):
    totals = fit['weights'].new_zeros((len(SCOPES), len(ALPHAS)))
    for part in route.parts(span):
        local = slice(part.start - span.start, part.stop - span.start)
        ce = torch.as_tensor(tune_ce[local], dtype=torch.float64, device=totals.device).flatten(0, 1)
        predicted = predict(read, deltas, fit, part)
        for i, size in enumerate(SCOPES.values()):
            action = f.choose(predicted, size)
            totals[i] += ce.expand(len(ALPHAS), -1, -1).gather(-1, action[..., None]).squeeze(-1).sum(-1)
    nll = (totals / tune_ce[..., 0].size).cpu().numpy()
    return nll, dict(zip(SCOPES, nll.argmin(-1).tolist(), strict=True))


def infer(read, deltas, fit, selected, span, length, *, force=False):
    indices = sorted(set(selected.values()))
    bank = dict(fit, weights=fit['weights'][indices], intercept=fit['intercept'][indices])
    shape = (span.stop - span.start, length)
    scores = {scope: np.empty((*shape, len(PAIRS)), dtype=np.float64) for scope in SCOPES}
    actions = {scope: np.empty(shape, dtype=np.uint8) for scope in SCOPES}
    forced = {scope: np.empty(shape, dtype=np.uint8) for scope in SCOPES} if force else {}
    for part in route.parts(span):
        local = slice(part.start - span.start, part.stop - span.start)
        predictions = predict(read, deltas, bank, part)
        for scope, size in SCOPES.items():
            values = predictions[indices.index(selected[scope])]
            scores[scope][local] = values.reshape(-1, length, len(PAIRS)).cpu().numpy()
            actions[scope][local] = f.choose(values, size).reshape(-1, length).cpu().numpy()
            if force:
                forced[scope][local] = f.choose(values, size, forced=True).reshape(-1, length).cpu().numpy()
    return scores, actions, forced


def fit_policies(source, arrays, fit_ce, tune_ce, device, emit):
    fit_span, tune_span, test = (SPLITS[key] for key in ('fit', 'tune', 'test'))
    length = fit_ce.shape[1]
    shape = arrays['ranks'].shape
    base = np.broadcast_to(np.arange(EXPERTS, dtype=np.uint8), shape)
    permutations = np.random.default_rng(NOISE_SEED).permuted(base, axis=-1)
    actions, scores, coefficients, diagnostics, timings = {}, {}, {}, [], {}
    for policy, (family, alignment) in FAMILIES.items():
        width = f.R_WIDTH + (arrays['feature_ffn'].shape[-1] if family == 'RX' else 0)
        read, deltas = readers(source, arrays, family, alignment, permutations, device)
        started = perf_counter()
        fit = fit_joint(read, deltas, width, fit_ce, fit_span, device)
        torch.cuda.synchronize(device)
        fitted = perf_counter()
        nll, selected = tune(read, deltas, fit, tune_ce, tune_span)
        tuned = perf_counter()
        predictions, chosen, forced = infer(read, deltas, fit, selected, test, length, force=policy == 'ID')
        timings[policy] = dict(fit_seconds=fitted - started, tune_seconds=tuned - fitted,
                               predict_seconds=perf_counter() - tuned, width=width)
        emit('family_complete', policy=policy, **timings[policy])
        coefficients.update({f'{policy}/{key}': value.cpu().numpy() for key, value in fit.items()})
        for i, scope in enumerate(SCOPES):
            scores[scope, policy] = predictions[scope]
            actions[scope, policy] = chosen[scope]
            index = selected[scope]
            coefficients[f'{policy}/{scope}/alpha_index'] = np.asarray(index)
            for j, alpha in enumerate(ALPHAS):
                diagnostics.append(dict(policy=policy, family=family, alignment=alignment, scope=scope,
                                        alpha=alpha, selected=j == index, tune_nll=float(nll[i, j]),
                                        ridge_lambda=ALTERNATIVES * fit_ce[..., 0].size * alpha,
                                        fit_n=fit_ce[..., 0].size, tune_n=tune_ce[..., 0].size,
                                        predict_n=chosen[scope].size, width=width,
                                        fitted_parameters=EXPERTS * width + ALTERNATIVES,
                                        mac_per_position=EXPERTS * width + EXPERTS * (SCOPES[scope] - 1)))
        for scope, choice in forced.items():
            actions[scope, 'ID_forced'] = choice
    return actions, scores, coefficients, diagnostics, timings, permutations[test]


def open_baseline(u, tag, tags):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_switch'
    u.check_files(root, manifest['files'])
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings']
    assert set(settings['runs']) == set(tags) == manifest['sources'].keys()
    assert settings['rank_pairs'] == [list(pair) for pair in PAIRS]
    assert settings['scopes'] == SCOPES and settings['policies'] == list(f.POLICIES)
    assert settings['split_ranges'] == {key: list(span) for key, span in route.capture.SPLITS.items()}
    assert settings['action_axes'] == ['scope', 'policy', 'document', 'position']
    for relative, sha in settings['arrays'].items():
        assert manifest['files'][relative] == sha
    for filename, sha in manifest['code'].items():
        assert manifest['files']['src/' + Path(filename).name] == sha
    assert u.sha(path) == digest
    return root, manifest, dict(path=str(path), sha256=digest)


def baseline_choices(root, manifest, tag, identity, source, test_ce):
    assert manifest['sources'][tag] == identity
    assert manifest['settings']['split_hashes'] == source['split_hashes']
    relative = f'{tag}/test_actions.npz'
    assert manifest['settings']['arrays'][relative] == manifest['files'][relative]
    docs, test = source['docs'], SPLITS['test']
    with np.load(route.report.member(root, manifest, relative), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['scopes'], tuple(SCOPES))
        np.testing.assert_array_equal(archive['policies'], f.POLICIES)
        np.testing.assert_array_equal(archive['rank_pairs'], PAIRS)
        for name in ('line', 'index'):
            np.testing.assert_array_equal(archive[name], docs[name][test])
        np.testing.assert_array_equal(archive['rank_ce'], test_ce)
        choices = archive['actions']
        np.testing.assert_array_equal(archive['donor'], np.roll(np.arange(len(test_ce)), 1))
    assert choices.dtype == np.uint8 and choices.shape == (len(SCOPES), len(f.POLICIES), *test_ce.shape[:2])
    result = {}
    for i, (scope, size) in enumerate(SCOPES.items()):
        assert (choices[i] < size).all()
        assert not choices[i, f.POLICIES.index('native')].any()
        np.testing.assert_array_equal(choices[i, f.POLICIES.index('oracle')], test_ce[..., :size].argmin(-1))
        rx, displaced = (choices[i, f.POLICIES.index(policy)] for policy in ('RX', 'RX_displaced'))
        np.testing.assert_array_equal(displaced, f.displace(rx))
        result[scope, 'RX'], result[scope, 'RX_displaced'] = rx, displaced
    return result


def check_splits(source):
    spans = source['spans']
    fit, tune_span, test = (spans[key] for key in ('fit', 'tune', 'test'))
    assert fit.start < fit.stop <= tune_span.start < tune_span.stop <= test.start < test.stop
    ids = source['docs']['index']
    groups = [np.unique(ids[part], axis=0) for part in (fit, tune_span, test)]
    assert len(np.unique(np.concatenate(groups), axis=0)) == sum(map(len, groups)), 'Document split overlap'


def assemble(actions, fit_ce, test_ce):
    for scope, size in SCOPES.items():
        fixed = fit_ce[..., :size].sum(axis=(0, 1), dtype=np.float64).argmin()
        actions[scope, 'native'] = np.zeros(test_ce.shape[:2], dtype=np.uint8)
        actions[scope, 'fit_best'] = np.full(test_ce.shape[:2], fixed, dtype=np.uint8)
        actions[scope, 'oracle'] = test_ce[..., :size].argmin(-1).astype(np.uint8)
        actions[scope, 'ID_displaced'] = f.displace(actions[scope, 'ID'])
    return np.stack([[actions[scope, policy] for policy in POLICIES] for scope in SCOPES])


def travel_statistics(ranks, action, ce, masks):
    """Attribute selected-minus-native CE on each side of an expert replacement."""
    pairs = np.asarray(PAIRS)
    actual = np.take_along_axis(ranks, pairs[action], axis=-1)
    ids = np.arange(EXPERTS)
    native = (ranks[..., :2, None] == ids).any(-2)
    selected = (actual[..., None] == ids).any(-2)
    removed, added = native & ~selected, selected & ~native
    replaced = removed.sum(-1)
    np.testing.assert_array_equal(added.sum(-1), replaced)
    np.testing.assert_array_equal(replaced > 0, action != 0)
    chosen = np.take_along_axis(ce, action[..., None], axis=-1).squeeze(-1)
    delta = chosen.astype(np.float64) - ce[..., 0]
    # With no replacement, the native action has exactly zero delta.
    share = np.divide(delta, replaced, out=np.zeros_like(delta), where=replaced != 0)
    output = {}
    for bucket in TRAVEL_BUCKETS:
        keep = masks[bucket]
        counts = np.stack([side[keep].sum(0) for side in (removed, added)])
        sums = np.stack([share[keep] @ side[keep] for side in (removed, added)])
        np.testing.assert_array_equal(counts.sum(-1), [replaced[keep].sum()] * 2)
        np.testing.assert_allclose(sums.sum(-1), [delta[keep].sum()] * 2, rtol=1e-12, atol=1e-10)
        output[bucket] = counts, sums
    return output


def summary_rows(identity, sums, loads, counts, n_models):
    totals, route_counts = sums.sum(axis=-3), loads.sum(axis=-3)
    support = counts.sum(0)
    for s, scope in enumerate(SCOPES):
        native = totals[s, POLICIES.index('native'), :, 0]
        for p, policy in enumerate(POLICIES):
            for k, bucket in enumerate(nr.BUCKETS):
                n = int(support[k])
                denom = n * n_models
                nll, switched, harmful, beneficial, harm, win = totals[s, p, k]
                row = dict(**identity, scope=scope, policy=policy, bucket=bucket, n=n, n_models=n_models,
                           model_token_count=denom, nondeployable=policy in ('oracle', 'ID_displaced', 'RX_displaced'),
                           nll_sum=float(nll), nll=float(nll / denom) if denom else None,
                           delta_vs_native=float((nll - native[k]) / denom) if denom else None,
                           switched=int(switched), switch_fraction=float(switched / denom) if denom else None,
                           harmful=int(harmful), beneficial=int(beneficial), harm_total=float(harm), win_total=float(win))
                for pair, load in enumerate(route_counts[s, p, k]):
                    row[f'chosen_{pair}'] = int(load)
                    row[f'chosen_fraction_{pair}'] = float(load / denom) if denom else None
                yield row


def paired_rows(sums, counts, *, draws=f.DRAWS):
    comparisons = dict.fromkeys([*((policy, 'native') for policy in POLICIES if policy != 'native'),
                                 *(('ID', policy) for policy in POLICIES if policy != 'ID'), ('ID_R', 'rank_R')])
    for s, scope in enumerate(SCOPES):
        pending = iter(comparisons)
        while batch := list(islice(pending, 16)):
            delta = np.stack([sums[:, s, POLICIES.index(policy), ..., 0] - sums[:, s, POLICIES.index(ref), ..., 0]
                              for policy, ref in batch], axis=2)
            labels = (dict(scope=scope, policy=policy, reference_scope=scope, reference=ref, bucket=bucket)
                      for policy, ref in batch for bucket in nr.BUCKETS)
            for label, stat in zip(labels, nr.bootstrap(delta, counts, seed=f.SEED, draws=draws), strict=True):
                yield dict(**label, **stat)


def run(name, tags, baseline):
    import universal as u
    import util

    assert len(tags) == len(f.opportunity.CAPTURES)
    names = (name, baseline, *tags)
    assert all(tag.isidentifier() for tag in names) and len(set(names)) == len(names) and 'pooled' not in tags
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    root, prior, baseline_binding = open_baseline(u, baseline, tags)
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    src = out / 'src'
    src.mkdir()
    modules = (sys.modules[__name__], f, f.opportunity, route, route.capture, route.utility, nr, route.report,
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
    results, loads_by_model, model_rows, tune_rows, travel_rows = [], [], [], [], []
    test = SPLITS['test']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            def emit(event, **fields):
                line = json.dumps(dict(event=event, run=tag, **fields), allow_nan=False)
                progress.write(line + '\n')
                print(line, flush=True)

            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            provenance = source['provenance']
            capture = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture)
            fingerprints.add(fingerprint)
            lms.add(lm)
            check_splits(source)
            docs = source['docs']
            if not sources:
                reference_docs, split_hashes = docs, source['split_hashes']
                masks = {key: docs[key][test] for key in nr.BUCKETS}
                counts = np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)
            else:
                assert source['split_hashes'] == split_hashes
                for key, value in reference_docs.items():
                    assert docs[key].dtype == value.dtype, key
                    np.testing.assert_array_equal(docs[key], value, err_msg=f'{tag}/{key}')
            sources[tag] = identity
            fit_ce, tune_ce = (rank_ce[SPLITS[key]] for key in ('fit', 'tune'))
            emit('source_verified', capture=capture, sha256=identity['sha256'])
            torch.cuda.reset_peak_memory_stats(device)
            actions, scores, coefficients, tuning, timing, noise = fit_policies(source, arrays, fit_ce, tune_ce, device, emit)
            timings[tag] = dict(families=timing, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            test_ce = rank_ce[test]
            actions.update(baseline_choices(root, prior, tag, identity, source, test_ce))
            choices = assemble(actions, fit_ce, test_ce)
            sums, loads = f.document_results(test_ce, choices, masks)
            np.testing.assert_array_equal(loads.sum(-1), np.broadcast_to(counts, loads.shape[:-1]))
            results.append(sums)
            loads_by_model.append(loads)
            label = dict(run=tag, capture=capture, lm=lm)
            model_rows.extend(summary_rows(label, sums, loads, counts, 1))
            tune_rows.extend(dict(**label, **row) for row in tuning)
            travel = travel_statistics(arrays['ranks'][test], actions['anchor', 'ID'], test_ce, masks)
            for bucket, (volumes, deltas) in travel.items():
                for side, direction in enumerate(('removed', 'added')):
                    for expert in range(EXPERTS):
                        travel_rows.append(dict(**label, scope='anchor', policy='ID', bucket=bucket,
                                                direction=direction, expert=expert, count=int(volumes[side, expert]),
                                                delta_ce_sum=float(deltas[side, expert])))
            target = out / tag
            target.mkdir()
            coordinates = dict(line=docs['line'][test], index=docs['index'][test], scopes=tuple(SCOPES), rank_pairs=PAIRS)
            np.savez_compressed(target / 'test_actions.npz', actions=choices, rank_ce=test_ce, policies=POLICIES,
                                predicted_advantage=np.stack([[scores[scope, policy] for policy in FAMILIES] for scope in SCOPES]),
                                prediction_policies=tuple(FAMILIES), noise_columns=noise,
                                donor=np.roll(np.arange(len(test_ce)), 1), **coordinates)
            np.savez_compressed(target / 'document_sums.npz', sums=sums, loads=loads, counts=counts, policies=POLICIES,
                                buckets=nr.BUCKETS, measures=f.MEASURES, **coordinates)
            np.savez_compressed(target / 'ridge_coefficients.npz', alphas=ALPHAS, **coefficients)
            emit('model_complete', test_positions=int(test_ce[..., 0].size))
            del rank_ce, fit_ce, tune_ce, test_ce, arrays, source, scores
        assert captures == set(f.opportunity.CAPTURES)
        model_sums = np.stack(results)
        pooled = summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), model_sums.sum(0),
                              np.stack(loads_by_model).sum(0), counts, len(tags))
        for file, rows in (('model_summary', model_rows), ('pooled', list(pooled)), ('tune', tune_rows),
                           ('paired', list(paired_rows(model_sums, counts))), ('expert_travel', travel_rows)):
            nr.write_csv(out / f'{file}.csv', rows)
        progress.write(json.dumps(dict(event='bootstrap_complete', seed=f.SEED, draws=f.DRAWS)) + '\n')

    assert u.sha(Path(baseline_binding['path'])) == baseline_binding['sha256']
    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            assert u.sha(Path(binding['path'])) == binding['sha256']
    nr.verify_upstream(u, checked, {})
    assert all(u.sha(path) == u.sha(src / path.name) == code[str(path)] for path in paths)
    outputs = {file.relative_to(out).as_posix(): u.sha(file) for file in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, baseline=baseline_binding, rank_pairs=PAIRS,
                    scopes=SCOPES, policies=POLICIES, families=FAMILIES, split_hashes=split_hashes,
                    split_ranges=route.capture.SPLITS, batch_documents=route.BATCH, alphas=ALPHAS,
                    noise_seed=NOISE_SEED, timings=timings, arrays=outputs,
                    fit='Center each action design and label on FIT. Penalize shared coefficients by 5*N*alpha. Action intercepts are unpenalized.',
                    normalization='FIT-only origin, centered mean and population SD as in v12_route.standardize.',
                    selection='Select the first minimum realized TUNE NLL separately per scope. TEST argmax uses the frozen selected fit. ID_forced excludes native from the same scores.',
                    displacement='Roll actions by one TEST document at the same position with wraparound.',
                    travel='Anchor ID. Counts are physical expert slots removed or added. Split chosen-minus-native CE equally across replaced experts on each side.',
                    accounting='Per-position MACs count four utility products over the feature width plus one four-column dot product per allowed alternate action. Feature extraction, within-pair softmax, scalar operations and lookup are excluded. Forced and displaced reuse scores or actions.',
                    action_axes=['scope', 'policy', 'document', 'position'],
                    prediction_axes=['scope', 'prediction_policy', 'document', 'position', 'rank_pair'],
                    coefficient_axes=dict(weights=['alpha', 'feature', 'utility_column'], intercept=['alpha', 'alternate_rank_pair']),
                    document_sum_axes=['scope', 'policy', 'document', 'bucket', 'measure'],
                    load_axes=['scope', 'policy', 'document', 'bucket', 'rank_pair'],
                    bootstrap=dict(seed=f.SEED, draws=f.DRAWS, draw_batch=nr.DRAW_BATCH, contrast='Policy minus reference NLL'),
                    dtype='float64', tf32=False, deterministic=True, torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_ffn_allocation', sources=sources, baseline=baseline_binding, upstream=checked,
                     code=code, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in outputs.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--baseline', required=True)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.baseline)


if __name__ == '__main__':
    main()
