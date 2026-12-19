"""Forecast the benefit of changing the frozen last FFN's native pair."""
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
from torch.nn import functional as F

import ffn_opportunity as opportunity
import v12_route as route


nr = route.nr
PAIRS = opportunity.PAIRS
ALPHAS = (.0001, .01, 1.)
FAMILIES = ('R', 'RX', 'RH', 'RC', 'RD', 'RZ')
SCOPES = {'anchor': 3, 'any': 6}
POLICIES = ('native', 'oracle', 'fit_best', *FAMILIES, 'additive_RX', 'RX_displaced', 'RX_forced')
MEASURES = ('nll', 'switched', 'harmful', 'beneficial', 'harm', 'win')
SEED, DRAWS = 121853, 4096
SPLITS = {'fit': slice(0, 1024), 'tune': slice(1024, 1280), 'test': slice(1280, 1792)}
EXPERTS, R_WIDTH = 4, 24


def rank_losses(loss, scores, ranks, native_pair, archived):
    """Translate expert-ID columns to rank columns and audit native identity."""
    np.testing.assert_array_equal(np.sort(ranks, axis=-1), np.broadcast_to(np.arange(EXPERTS), ranks.shape))
    ordered_scores = np.take_along_axis(scores, ranks, axis=-1)
    assert (ordered_scores[..., :-1] >= ordered_scores[..., 1:]).all(), 'Rank scores must descend'
    for start in (0, 2):
        ties = ordered_scores[..., start] == ordered_scores[..., start + 1]
        assert (ranks[..., start][ties] < ranks[..., start + 1][ties]).all(), 'Rank tie order'
    pairs = np.asarray(PAIRS)
    mapped = np.sort(ranks[..., pairs], axis=-1)
    lookup = np.full((EXPERTS, EXPERTS), -1, dtype=np.int64)
    lookup[pairs[:, 0], pairs[:, 1]] = np.arange(len(PAIRS))
    columns = lookup[mapped[..., 0], mapped[..., 1]]
    np.testing.assert_array_equal(columns[..., 0], native_pair, err_msg='Native pair ID')
    result = np.take_along_axis(loss, columns, axis=-1)
    # The capture checked two absolute tolerances with its live native CE as the intermediate.
    np.testing.assert_allclose(result[..., 0], archived, atol=2 * opportunity.CE_ATOL, rtol=0,
                               equal_nan=False, err_msg='Native pair CE vs U7')
    return result


def open_run(u, tag, checked):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_opportunity', tag
    u.check_files(root, manifest['files'])
    assert u.sha(path) == digest
    for name, sha in manifest['sources'].items():
        assert manifest['files']['src/' + Path(name).name] == sha
    assert manifest['files']['access.json'] == manifest['access_sha256']
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings'] and settings['updates'] == 0
    capture = settings['capture']
    assert capture in opportunity.CAPTURES
    source = route.open_capture(u, capture, checked)
    provenance = source['provenance']
    assert manifest['source'] == provenance and manifest['model'] == provenance['model']
    u7 = u.read(Path(provenance['path']))
    assert manifest['upstream'] == u7['upstream']
    assert source['spans'] == SPLITS
    schema = u.read(root / 'schema.json')
    old_schema = source['schema']
    assert schema['splits'] == old_schema['splits'] and schema['coordinate'] == old_schema['coordinate']
    assert schema['pairs'] == [list(pair) for pair in PAIRS]
    for name, old in (('documents', old_schema['documents']), ('loss_native', old_schema['arrays']['loss_native'])):
        file = old['file']
        assert schema['source_arrays'][name] == dict(file=file, sha256=u7['files'][file])
    archived = source['arrays']['loss_native']
    shape = (1792, 256)
    assert archived.shape == shape
    arrays = {}
    specs = {'loss_pairs': (6, np.float32), 'feature_current': (4, np.float32),
             'feature_ffn': (256, np.float32), 'ranks': (4, np.uint8), 'native_pair': (None, np.uint8)}
    assert schema['arrays'].keys() == specs.keys()
    for name, (width, dtype) in specs.items():
        spec = schema['arrays'][name]
        expected = shape if width is None else (*shape, width)
        file = name + '.npy'
        assert (spec['file'], spec['shape'], spec['dtype']) == (file, list(expected), np.dtype(dtype).name)
        data = np.load(route.report.member(root, manifest, file), mmap_mode='r', allow_pickle=False)
        assert data.shape == expected and data.dtype == dtype, name
        arrays[name] = data
    ranked = np.empty((*shape, len(PAIRS)), dtype=np.float32)
    for part in route.parts(slice(0, shape[0])):
        for name in ('loss_pairs', 'feature_current', 'feature_ffn'):
            assert np.isfinite(arrays[name][part]).all(), name
        ranked[part] = rank_losses(*(arrays[name][part] for name in ('loss_pairs', 'feature_current', 'ranks', 'native_pair')),
                                   archived[part])
    return source, arrays, ranked, dict(path=str(path), sha256=digest, source=provenance)


def features(source, arrays, family, part, device):
    scores = torch.tensor(arrays['feature_current'][part], dtype=torch.float64, device=device)
    ranks = torch.tensor(arrays['ranks'][part], dtype=torch.long, device=device)
    router = torch.cat((scores, scores.gather(-1, ranks), F.one_hot(ranks, EXPERTS).flatten(-2).to(scores)), dim=-1)
    blocks = [router.flatten(0, 1)]
    if family == 'RX':
        blocks.append(torch.tensor(arrays['feature_ffn'][part], dtype=torch.float64, device=device).flatten(0, 1))
    elif family != 'R':
        blocks.append(route.feature_batch(source['arrays'], source['widths'], family[1], part, device))
    return torch.cat(blocks, dim=-1)


def additive_matrix(device):
    design = F.one_hot(torch.tensor(PAIRS, device=device), EXPERTS).sum(dim=1).to(torch.float64)
    return design @ torch.linalg.pinv(design)


def additive_advantage(advantage, projection):
    fitted = advantage @ projection
    return fitted - fitted[..., :1]


def advantages(raw):
    return torch.cat((torch.zeros_like(raw[..., :1]), raw), dim=-1)


def choose(advantage, size, *, forced=False):
    start = int(forced)
    return advantage[..., start:size].argmax(dim=-1) + start


def displace(action):
    return np.roll(action, 1, axis=0)


def predict_deltas(read, bank, part):
    x = route.standardize(read(part), bank)
    return advantages(x.unsqueeze(0) @ bank['weights'] + bank['intercept'])


def calibrate(read, width, fit_ce, tune_ce, fit_span, tune_span, device, projection=None):
    """Fit five advantages on FIT and select by realized NLL on TUNE."""
    assert fit_span.stop <= tune_span.start
    assert route.ALPHAS == ALPHAS and tuple(route.TARGETS) == ('raw', 'tanh')
    native = np.broadcast_to(fit_ce[..., :1], fit_ce[..., 1:].shape)
    fit = route.fit_ridges(read, width, np.stack((fit_ce[..., 1:], native), axis=-1), fit_span, device)
    fit['weights'] = fit['weights'][..., ::2].contiguous()
    fit['intercept'] = fit['intercept'][::2].contiguous()
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    fitted = perf_counter()
    modes = ('ridge',) if projection is None else ('ridge', 'additive')
    totals = {(mode, scope): torch.zeros(len(ALPHAS), dtype=torch.float64, device=device)
              for mode in modes for scope in SCOPES}
    for part in route.parts(tune_span):
        start, stop = part.start - tune_span.start, part.stop - tune_span.start
        ce = torch.as_tensor(tune_ce[start:stop], dtype=torch.float64, device=device).flatten(0, 1)
        raw = predict_deltas(read, fit, part)
        predictions = (raw,) if projection is None else (raw, additive_advantage(raw, projection))
        for mode, predicted in zip(modes, predictions, strict=True):
            for scope, size in SCOPES.items():
                action = choose(predicted, size)
                selected_ce = ce.unsqueeze(0).expand(len(ALPHAS), -1, -1).gather(-1, action.unsqueeze(-1))
                totals[mode, scope] += selected_ce.squeeze(-1).sum(-1)
    nll = {key: value.cpu().numpy() / tune_ce[..., 0].size for key, value in totals.items()}
    selected = {key: int(value.argmin()) for key, value in nll.items()}
    return fit, nll, selected, fitted


def infer(read, fit, selected, span, length, family, projection=None):
    """Compute frozen test actions from features alone."""
    alternatives = sorted(set(selected.values()))
    bank = dict(fit, weights=fit['weights'][alternatives])
    output = {(scope, family if mode == 'ridge' else 'additive_RX'):
              np.empty((span.stop - span.start, length), dtype=np.uint8) for mode, scope in selected}
    if family == 'RX':
        output.update({(scope, 'RX_forced'): np.empty_like(output[scope, 'RX']) for scope in SCOPES})
    for part in route.parts(span):
        raw = predict_deltas(read, bank, part)
        local = slice(part.start - span.start, part.stop - span.start)
        for (mode, scope), alpha in selected.items():
            predicted = raw[alternatives.index(alpha)]
            policy = family
            if mode == 'additive':
                predicted = additive_advantage(predicted, projection)
                policy = 'additive_RX'
            size = SCOPES[scope]
            output[scope, policy][local] = choose(predicted, size).reshape(-1, length).cpu().numpy()
            if policy == 'RX':
                output[scope, 'RX_forced'][local] = choose(predicted, size, forced=True).reshape(-1, length).cpu().numpy()
    if family == 'RX':
        output.update({(scope, 'RX_displaced'): displace(output[scope, 'RX']) for scope in SCOPES})
    return output


def test_actions(source, arrays, fit_ce, tune_ce, device, emit):
    test = SPLITS['test']
    length = fit_ce.shape[1]
    actions, coefficients, tuning, timing = {}, {}, [], {}
    projection = additive_matrix(device)
    coefficients['additive_projection'] = projection.cpu().numpy()
    for family in FAMILIES:
        width = R_WIDTH
        if family == 'RX':
            width += arrays['feature_ffn'].shape[-1]
        elif family != 'R':
            width += source['widths'][route.VIEWS[family[1]]]

        def read(part):
            return features(source, arrays, family, part, device)

        project = projection if family == 'RX' else None
        start = perf_counter()
        fit, nll, selected, fitted = calibrate(read, width, fit_ce, tune_ce, SPLITS['fit'], SPLITS['tune'], device, project)
        tuned = perf_counter()
        actions.update(infer(read, fit, selected, test, length, family, project))
        timing[family] = dict(fit_seconds=fitted - start, tune_seconds=tuned - fitted,
                              predict_seconds=perf_counter() - tuned)
        emit('family_complete', family=family, **timing[family])
        for key in ('origin', 'centered_mean', 'scale', 'constant', 'intercept'):
            coefficients[f'{family}/{key}'] = fit[key].cpu().numpy()
        for (mode, scope), index in selected.items():
            policy = family if mode == 'ridge' else 'additive_RX'
            coefficients[f'{scope}/{policy}/weights'] = fit['weights'][index].cpu().numpy()
            coefficients[f'{scope}/{policy}/alpha_index'] = np.asarray(index)
            for i, alpha in enumerate(ALPHAS):
                tuning.append(dict(family=family, scope=scope, policy=policy, alpha=alpha, selected=i == index,
                                   tune_nll=float(nll[mode, scope][i]), ridge_lambda=fit_ce[..., 0].size * alpha,
                                   fit_n=fit_ce[..., 0].size, tune_n=tune_ce[..., 0].size,
                                   predict_n=(test.stop - test.start) * length, width=width,
                                   fitted_parameters=5 * (width + 1), mac_per_position=5 * width + (36 if mode == 'additive' else 0)))
    return actions, coefficients, tuning, timing


def add_baselines(actions, fit_ce, test_ce):
    for scope, size in SCOPES.items():
        shape = test_ce.shape[:2]
        fixed = fit_ce[..., :size].sum(axis=(0, 1), dtype=np.float64).argmin()
        actions[scope, 'native'] = np.zeros(shape, dtype=np.uint8)
        actions[scope, 'fit_best'] = np.full(shape, fixed, dtype=np.uint8)
        actions[scope, 'oracle'] = test_ce[..., :size].argmin(-1).astype(np.uint8)
    return np.stack([np.stack([actions[scope, policy] for policy in POLICIES]) for scope in SCOPES])


def document_results(ce, actions, masks):
    policy_ce = np.broadcast_to(ce, (*actions.shape, ce.shape[-1]))
    nll = np.take_along_axis(policy_ce, actions[..., None], axis=-1).squeeze(-1).astype(np.float64)
    delta = nll - ce[..., 0]
    measures = (nll, actions != 0, delta > 0, delta < 0, np.maximum(delta, 0.), np.maximum(-delta, 0.))
    sums = np.stack([nr.document_sums(value, masks) for value in measures], axis=-1)
    loads = np.stack([nr.document_sums(actions == pair, masks).astype(np.int64) for pair in range(len(PAIRS))], axis=-1)
    return sums, loads


def summary_rows(identity, sums, loads, counts, n_models):
    # Sum over documents after any desired sum over models.
    totals, route_counts = sums.sum(axis=-3), loads.sum(axis=-3)
    for s, scope in enumerate(SCOPES):
        native = totals[s, POLICIES.index('native'), :, 0]
        for p, policy in enumerate(POLICIES):
            for k, bucket in enumerate(nr.BUCKETS):
                n = int(counts[:, k].sum())
                denom = n * n_models
                nll, switched, harmful, beneficial, harm, win = totals[s, p, k]
                row = dict(**identity, scope=scope, policy=policy, bucket=bucket, n=n, n_models=n_models,
                           model_token_count=denom, nondeployable=policy in ('oracle', 'RX_displaced'),
                           nll_sum=float(nll), nll=float(nll / denom) if denom else None,
                           delta_vs_native=float((nll - native[k]) / denom) if denom else None,
                           switched=int(switched), switch_fraction=float(switched / denom) if denom else None,
                           harmful=int(harmful), beneficial=int(beneficial), harm_total=float(harm), win_total=float(win))
                for pair, load in enumerate(route_counts[s, p, k]):
                    row[f'chosen_{pair}'] = int(load)
                    row[f'chosen_fraction_{pair}'] = float(load / denom) if denom else None
                yield row


def contrast_keys():
    for scope in SCOPES:
        comparisons = dict.fromkeys([*((policy, 'native') for policy in POLICIES if policy != 'native'),
                                     *(('RX', policy) for policy in POLICIES if policy != 'RX'),
                                     *(('RD', policy) for policy in ('R', 'RH', 'RC', 'RZ', 'RX'))])
        for policy, reference in comparisons:
            yield scope, policy, scope, reference
    yield 'any', 'RX', 'anchor', 'RX'


def paired_rows(sums, counts):
    scopes, policies = tuple(SCOPES), POLICIES
    keys = iter(contrast_keys())
    while batch := list(islice(keys, 16)):
        delta = np.stack([sums[:, scopes.index(scope), policies.index(policy), ..., 0]
                          - sums[:, scopes.index(ref_scope), policies.index(ref), ..., 0]
                          for scope, policy, ref_scope, ref in batch], axis=2)
        labels = (dict(scope=scope, policy=policy, reference_scope=ref_scope, reference=ref, bucket=bucket)
                  for scope, policy, ref_scope, ref in batch for bucket in nr.BUCKETS)
        for label, stat in zip(labels, nr.bootstrap(delta, counts, seed=SEED, draws=DRAWS), strict=True):
            yield dict(**label, **stat)


def run(name, tags):
    import universal as u

    assert name.isidentifier() and len(tags) == len(set(tags)) == len(opportunity.CAPTURES)
    assert all(tag.isidentifier() and tag != name for tag in tags)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    src = out / 'src'
    src.mkdir()
    modules = (sys.modules[__name__], opportunity, route, route.capture, route.utility, nr, route.report,
               route.capture.sae_collect, sys.modules['ffn_credit'], u)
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
    results, route_counts, model_rows, tune_rows = [], [], [], []
    test = SPLITS['test']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            def emit(event, **fields):
                line = json.dumps(dict(event=event, run=tag, **fields), allow_nan=False)
                progress.write(line + '\n')
                print(line, flush=True)

            source, arrays, rank_ce, identity = open_run(u, tag, checked)
            u7 = source['provenance']
            capture = Path(u7['path']).parent.name
            fingerprint, lm = (u7['source'][key] for key in ('fingerprint', 'lm'))
            assert capture not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture)
            fingerprints.add(fingerprint)
            lms.add(lm)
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
            emit('source_verified', capture=capture, sha256=identity['sha256'])
            fit_ce, tune_ce = (rank_ce[SPLITS[part]] for part in ('fit', 'tune'))
            actions, coefficients, tuning, timings[tag] = test_actions(source, arrays, fit_ce, tune_ce, device, emit)
            choices = add_baselines(actions, fit_ce, rank_ce[test])
            sums, loads = document_results(rank_ce[test], choices, masks)
            results.append(sums)
            route_counts.append(loads)
            label = dict(run=tag, capture=capture, lm=lm)
            model_rows.extend(summary_rows(label, sums, loads, counts, 1))
            tune_rows.extend(dict(**label, **row) for row in tuning)
            target = out / tag
            target.mkdir()
            np.savez_compressed(target / 'test_actions.npz', actions=choices, rank_ce=rank_ce[test], scopes=tuple(SCOPES),
                                policies=POLICIES, rank_pairs=PAIRS, donor=np.roll(np.arange(len(masks['all'])), 1),
                                line=docs['line'][test], index=docs['index'][test])
            np.savez_compressed(target / 'document_sums.npz', sums=sums, loads=loads, counts=counts, scopes=tuple(SCOPES),
                                policies=POLICIES, buckets=nr.BUCKETS, measures=MEASURES, line=docs['line'][test],
                                index=docs['index'][test], rank_pairs=PAIRS)
            np.savez_compressed(target / 'ridge_coefficients.npz', alphas=ALPHAS, **coefficients)
            emit('model_complete', test_positions=int(rank_ce[test, ..., 0].size))
            del source, arrays, rank_ce, fit_ce, tune_ce
        assert captures == set(opportunity.CAPTURES)
        model_sums = np.stack(results)
        nr.write_csv(out / 'model_summary.csv', model_rows)
        pooled = summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), model_sums.sum(axis=0),
                              np.stack(route_counts).sum(axis=0), counts, len(tags))
        nr.write_csv(out / 'pooled.csv', list(pooled))
        nr.write_csv(out / 'tune.csv', tune_rows)
        nr.write_csv(out / 'paired.csv', list(paired_rows(model_sums, counts)))
        progress.write(json.dumps(dict(event='bootstrap_complete', seed=SEED, draws=DRAWS)) + '\n')

    for identity in sources.values():
        for binding in (identity, identity['source'], identity['source']['source']):
            path = Path(binding['path'])
            assert u.sha(path) == binding['sha256']
    nr.verify_upstream(u, checked, {})
    assert all(u.sha(path) == u.sha(src / path.name) == code[str(path)] for path in paths)
    arrays = {file.relative_to(out).as_posix(): u.sha(file) for file in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, rank_pairs=PAIRS, scopes=SCOPES,
                    policies=POLICIES, split_ranges=route.capture.SPLITS, split_hashes=split_hashes, batches=route.BATCH,
                    alphas=ALPHAS, timings=timings, arrays=arrays,
                    features=dict(R='Raw scores, rank-sorted scores and flattened rank-by-expert one-hot IDs',
                                  RX='R plus final FFN input', RH='R plus G', RC='R plus PCA',
                                  RD='R plus SAE', RZ='R plus random dictionary'),
                    selection='Fit raw native-minus-alternate CE on FIT. Select minimum realized TUNE CE, then first alpha. Test choices use frozen coefficients.',
                    actions='Native advantage is zero and wins ties. Other ties use the first rank pair. Forced uses the selected RX fit and disallows native. Displaced rolls RX actions by one document at each position.',
                    additive='Project the full six-vector onto the four pair-incidence columns by least squares, then subtract the projected native component. Tune independently with the same three ridge candidates.',
                    counts='Pool fixed models with a shared token denominator. Load counts are summed over models. Harm and win are positive CE differences in opposite directions.',
                    accounting='MACs per policy position count dense ridge products and the fixed dense additive projection when used. Feature extraction, centering, scalar operations and action lookup are excluded. Forced and displaced reuse RX coefficients.',
                    action_axes=['scope', 'policy', 'document', 'position'],
                    document_sum_axes=['scope', 'policy', 'document', 'bucket', 'measure'],
                    load_axes=['scope', 'policy', 'document', 'bucket', 'rank_pair'],
                    bootstrap=dict(seed=SEED, draws=DRAWS, draw_batch=nr.DRAW_BATCH, contrast='Policy minus reference NLL'),
                    dtype='float64', tf32=False, deterministic=True, torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_ffn_switch', sources=sources, upstream=checked, code=code, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[name] == sha for name, sha in arrays.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs=4)
    args = parser.parse_args(argv)
    return run(args.out, args.runs)


if __name__ == '__main__':
    main()
