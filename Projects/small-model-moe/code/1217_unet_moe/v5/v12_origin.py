"""Test whether frozen last-block routing can profitably return to native."""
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

import v12_route as r


nr = r.nr
FAMILIES = ('PW', 'PSBM', 'PSBMH', 'PSBMD', 'PSBMZ', 'PSBMC', 'PSBMR')
A, B, NATIVE = range(3)
ROUTES = ('a', 'b', 'native')
MODES = ('a_or_native', 'b_or_native', 'joint_ab', 'joint_or_native')
BASELINES = ('always_A', 'always_B', 'native')
PREVIOUS = r.policy_name('PSBM', 'raw')
SEALED_PSBM = 'sealed_raw_PSBM'
ORACLES = ('oracle2_nondeployable', 'oracle3_nondeployable')
DIAGNOSTICS = ('both_worse', 'oracle2_minus_native', 'oracle3_minus_native', 'positive_oracle2_excess')
SEED, DRAWS, CONTRAST_BATCH = 121850, 4096, 16


def policy(family, mode):
    return f'raw_{family}_{mode}'


def loss_panel(arrays, span, stage):
    ab = r.pair_losses(arrays, span, stage)
    native = np.broadcast_to(arrays['loss_native'][span][..., None, None], (*ab.shape[:-1], 1))
    return np.concatenate((ab, native), axis=-1)


def pseudo_pairs(loss):
    """Flatten pair and candidate, keeping (candidate loss, native loss) last."""
    candidates = loss[..., :2]
    native = np.broadcast_to(loss[..., NATIVE:], candidates.shape)
    return np.stack((candidates, native), axis=-1).reshape(*loss.shape[:2], 2 * len(r.PAIRS), 2)


def raw_predictions(read, fit, part):
    """Return [alpha, position, pair, candidate] from one standardized batch."""
    x = r.standardize(read(part), fit)
    weights = fit['weights'][..., ::len(r.TARGETS)]
    packed = weights.transpose(0, 1).reshape(x.shape[1], -1)
    scores = (x @ packed).reshape(len(x), len(r.ALPHAS), len(r.PAIRS), 2)
    intercept = fit['intercept'][::len(r.TARGETS)].reshape(len(r.PAIRS), 2)
    return scores.transpose(0, 1) + intercept


def route_choices(prediction):
    a, b = prediction.unbind(-1)
    joint = (b > a).long()
    return torch.stack((torch.where(a > 0, A, NATIVE), torch.where(b > 0, B, NATIVE),
                        joint, torch.where((a > 0) | (b > 0), joint, NATIVE)), dim=-1)


def tune_ridges(read, fit, loss, span):
    ce = torch.as_tensor(loss, dtype=torch.float64, device=fit['scale'].device).flatten(0, 1)
    totals = ce.new_zeros((len(r.ALPHAS), len(r.PAIRS), len(MODES)))
    cursor = 0
    for part in r.parts(span):
        choice = route_choices(raw_predictions(read, fit, part))
        batch = ce[cursor:cursor + choice.shape[1]].unsqueeze(0).expand(len(r.ALPHAS), -1, -1, -1)
        totals += batch.gather(-1, choice).sum(1)
        cursor += choice.shape[1]
    nll = (totals / len(ce)).cpu().numpy()
    selected = r.select_alphas(nll)
    selected[:, 2] = selected[:, 3]
    return nll, selected


def infer(read, fit, selected, span, length):
    """Index the MIX-tuned choices without loading any outcome."""
    idx = torch.as_tensor(selected, device=fit['scale'].device)[None, ..., None]
    result = np.empty((len(MODES), len(r.PAIRS), span.stop - span.start, length), dtype=np.uint8)
    for part in r.parts(span):
        choices = route_choices(raw_predictions(read, fit, part)).permute(1, 2, 3, 0)
        chosen = choices.gather(-1, idx.expand(len(choices), -1, -1, -1)).squeeze(-1)
        chosen = chosen.reshape(-1, length, len(r.PAIRS), len(MODES)).permute(3, 2, 0, 1)
        result[..., part.start - span.start:part.stop - span.start, :] = chosen.to(torch.uint8).cpu().numpy()
    return result


def fit_model(model, fit_loss, tune_loss, device, emit):
    spans, widths, arrays = (model[key] for key in ('spans', 'widths', 'arrays'))
    length = arrays['feature_prefix'].shape[1]
    choices, parameters, timing, coefficients, rows = {}, {}, {}, {}, []
    fit_pairs = pseudo_pairs(fit_loss)
    fit_n = fit_loss.shape[0] * length
    tune_n = tune_loss.shape[0] * length
    for family in FAMILIES:
        width = sum(size for _, size in r.family_layout(family, widths))

        def read(part):
            return r.feature_batch(arrays, widths, family, part, device)

        started = perf_counter()
        fit = r.fit_ridges(read, width, fit_pairs, spans['fit'], device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        fitted = perf_counter()
        nll, selected = tune_ridges(read, fit, tune_loss, spans['tune'])
        tuned = perf_counter()
        decisions = infer(read, fit, selected, spans['test'], length)
        timing[family] = dict(width=width, fit_seconds=fitted - started, tune_seconds=tuned - fitted,
                              test_decision_seconds=perf_counter() - tuned, raw_coefficients=2 * len(r.PAIRS) * (width + 1))
        for key in ('origin', 'centered_mean', 'scale', 'constant'):
            coefficients[f'{family}/{key}'] = fit[key].cpu().numpy()
        for key in ('weights', 'intercept'):
            coefficients[f'{family}/{key}'] = fit[key][..., ::len(r.TARGETS)].cpu().numpy()
        coefficients[f'{family}/selected_alpha_index'] = selected
        for m, mode in enumerate(MODES):
            name = policy(family, mode)
            choices[name] = decisions[m]
            parameters[name] = (width + 1) * (1 if m < 2 else 2)
            for p, pair in enumerate(r.PAIR_NAMES):
                for i, alpha in enumerate(r.ALPHAS):
                    rows.append(dict(pair=pair, family=family, policy=name, alpha=alpha,
                                     selected=bool(selected[p, m] == i), tune_nll=float(nll[i, p, m]),
                                     selection_policy=policy(family, MODES[3]) if m == 2 else name,
                                     width=width, parameters=parameters[name], fit_n=fit_n, tune_n=tune_n,
                                     ridge_lambda=fit_n * alpha))
        name = policy(family, 'joint_or_native')
        choices[name + '_rotated'] = r.rotate(choices[name])
        parameters[name + '_rotated'] = parameters[name]
        emit('family_complete', family=family, **timing[family])
    return choices, parameters, timing, coefficients, rows


def diagnostic_sums(loss, masks):
    native = loss[..., NATIVE].astype(np.float64)
    delta = np.minimum(loss[..., A], loss[..., B]).astype(np.float64) - native
    excess = np.maximum(delta, 0.)
    values = (delta > 0, delta, np.minimum(delta, 0.), excess)
    return np.stack([nr.document_sums(np.moveaxis(value, -1, 0), masks) for value in values], axis=1)


def score_stage(loss, frozen, sealed_oracle, masks):
    old = np.moveaxis(loss[..., A] < loss[..., B], -1, 0).astype(np.uint8)
    np.testing.assert_array_equal(sealed_oracle, old)
    # Oracle2 retains the sealed tie rule. Oracle3 retains native on a tie and otherwise prefers A over B.
    best = np.moveaxis(np.minimum(loss[..., A], loss[..., B]), -1, 0)
    prefer_a = np.moveaxis(loss[..., A] <= loss[..., B], -1, 0)
    oracle3 = np.where(best < np.moveaxis(loss[..., NATIVE], -1, 0), np.where(prefer_a, A, B), NATIVE)
    oracles = np.stack((1 - old, oracle3.astype(np.uint8)), axis=1)
    stage_choices = (*frozen.values(), oracles[:, 0], oracles[:, 1])
    ce = np.moveaxis(loss, -2, 0)
    sums, loads = [], []
    for choice in stage_choices:
        picked = np.take_along_axis(ce, choice[..., None], axis=-1).squeeze(-1)
        sums.append(nr.document_sums(picked, masks))
        loads.append(np.stack([np.stack([((choice == code) & masks[bucket]).sum(-1)
                                        for bucket in nr.BUCKETS], axis=-1) for code in range(len(ROUTES))], axis=-1))
    return np.stack(sums, axis=1), np.stack(loads, axis=1), oracles, diagnostic_sums(loss, masks)


def summary_rows(identity, sums, loads, diagnostics, counts, policies, parameters):
    totals = sums.sum(-2)
    route_counts = loads.sum(-3)
    diagnostic = diagnostics.sum(-2)
    for p, pair in enumerate(r.PAIR_NAMES):
        for s, stage in enumerate(r.STAGES):
            for i, name in enumerate(policies):
                for b, bucket in enumerate(nr.BUCKETS):
                    n = int(counts[:, b].sum())
                    total = float(totals[p, s, i, b])
                    row = dict(**identity, pair=pair, stage=stage, policy=name, bucket=bucket, n=n,
                               documents=int(np.count_nonzero(counts[:, b])), parameters=parameters[name],
                               nondeployable=name in ORACLES, nll_sum=total, nll=total / n if n else None)
                    for route, value in zip(ROUTES, route_counts[p, s, i, b], strict=True):
                        row[f'selected_{route}'] = int(value)
                        row[f'fraction_{route}'] = float(value) / n if n else None
                    for key, value in zip(DIAGNOSTICS, diagnostic[p, s, :, b], strict=True):
                        row[key + '_sum'] = int(value) if key == 'both_worse' else float(value)
                        row[key + ('_fraction' if key == 'both_worse' else '_mean')] = float(value) / n if n else None
                    for reference in BASELINES:
                        delta = total - totals[p, s, policies.index(reference), b]
                        row['delta_vs_' + reference] = float(delta) / n if n else None
                    yield row


def verify_summary(rows, previous):
    mapping = {'always_A': 'always_A', 'always_B': 'always_B', 'native': r.NATIVE,
               SEALED_PSBM: PREVIOUS, ORACLES[0]: r.ORACLE}
    for row in rows:
        name = row['policy']
        if name in mapping:
            key = (row['model'], row['pair'], row['stage'], mapping[name], row['bucket'])
            old = previous[key]
            assert old['lm'] == row['lm'] and int(old['n']) == row['n'] and int(old['documents']) == row['documents'], key
            np.testing.assert_allclose(row['nll_sum'], float(old['nll_sum']), rtol=1e-12, atol=1e-12, err_msg=str(key))
            if name != 'native':
                assert int(old['selected_a']) == row['selected_a'], key


def contrasts(sums, policies):
    comparisons = [(name, ref) for name in policies for ref in BASELINES if name != ref]
    comparisons.append((ORACLES[1], ORACLES[0]))
    for family in FAMILIES:
        joint = policy(family, 'joint_or_native')
        comparisons.extend((joint, ref) for ref in (policy(family, 'joint_ab'), joint + '_rotated', SEALED_PSBM))
    lookup = {name: i for i, name in enumerate(policies)}
    for p, pair in enumerate(r.PAIR_NAMES):
        for s, stage in enumerate(r.STAGES):
            for name, ref in comparisons:
                yield dict(pair=pair, stage=stage, policy=name, reference=ref), sums[:, p, s, lookup[name]] - sums[:, p, s, lookup[ref]]


def paired_rows(sums, counts, policies, *, draws=DRAWS):
    stream = contrasts(sums, policies)
    while batch := list(islice(stream, CONTRAST_BATCH)):
        labels, delta = zip(*batch, strict=True)
        keys = (dict(label, bucket=bucket) for label in labels for bucket in nr.BUCKETS)
        stats = nr.bootstrap(np.stack(delta, axis=2), counts, seed=SEED, draws=draws)
        yield from (dict(key, **stat) for key, stat in zip(keys, stats, strict=True))


def open_previous(u, tag):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_v12_route'
    u.check_files(root, manifest['files'])
    assert u.sha(path) == digest
    settings = manifest['settings']
    assert u.read(r.report.member(root, manifest, 'settings.json')) == settings
    captures = settings['captures']
    assert len(captures) == len(set(captures)) == 4 and set(captures) == manifest['sources'].keys()
    assert settings['pairs'] == list(r.PAIR_NAMES) and settings['stages'] == r.capture.STAGES
    assert settings['splits'] == {key: list(span) for key, span in r.capture.SPLITS.items()}
    assert settings['choice_values'] == dict(A=1, B=0)
    assert settings['choice_axes'] == ['pair', 'policy', 'document', 'position']
    assert settings['oracle_axes'] == ['pair', 'stage', 'document', 'position']
    rows = nr.csv_rows(r.report.member(root, manifest, 'model_summary.csv'))
    summary = {(row['model'], row['pair'], row['stage'], row['policy'], row['bucket']): row for row in rows}
    assert len(summary) == len(rows)
    return root, manifest, summary, dict(path=str(path), sha256=digest)


def sealed_choices(path, policies, shape):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['pairs'], r.PAIR_NAMES)
        np.testing.assert_array_equal(archive['stages'], r.STAGES)
        np.testing.assert_array_equal(archive['policies'], policies[:-2])
        raw = archive['choice'][:, policies.index(PREVIOUS)].copy()
        oracle = archive['oracle_choice']
    assert raw.shape == (len(r.PAIRS), *shape) and raw.dtype == np.uint8 and (raw <= 1).all()
    assert oracle.shape == (len(r.PAIRS), len(r.STAGES), *shape) and oracle.dtype == np.uint8
    return 1 - raw, oracle


def run(name, previous_tag):
    import universal as u

    assert name.isidentifier() and previous_tag.isidentifier() and name != previous_tag
    root, previous, recorded, previous_identity = open_previous(u, previous_tag)
    prior_settings = previous['settings']
    assert name not in prior_settings['captures']
    document_path = r.report.member(root, previous, 'test_documents.npz')
    with np.load(document_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['buckets'], nr.BUCKETS)
        test_docs = {key: archive[key] for key in ('line', 'index', *nr.BUCKETS)}
        counts = archive['counts']
    masks = {key: test_docs[key] for key in nr.BUCKETS}
    expected_counts = np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)
    assert counts.dtype == expected_counts.dtype
    np.testing.assert_array_equal(counts, expected_counts)

    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    src = out / 'src'
    src.mkdir()
    modules = (sys.modules[__name__], r, r.capture, r.utility, nr, r.report, r.capture.sae_collect, u)
    paths = [Path(module.__file__).resolve() for module in modules]
    code = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    shutil.copyfile(document_path, out / document_path.name)
    assert u.sha(out / document_path.name) == previous['files'][document_path.name]

    upstream, sources, timing, model_sums, metrics, tune = {}, {}, {}, [], [], []
    labels, fingerprints = set(), set()
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in prior_settings['captures']:
            def emit(event, **fields):
                progress.write(json.dumps(dict(event=event, model=tag, **fields), allow_nan=False) + '\n')

            model = r.open_capture(u, tag, upstream)
            source = model['provenance']
            assert source == previous['sources'][tag] and model['split_hashes'] == prior_settings['split_hashes']
            assert source['schema_sha256'] == prior_settings['feature_schemas'][tag]
            lm, fingerprint = (source['source'][key] for key in ('lm', 'fingerprint'))
            assert lm not in labels and fingerprint not in fingerprints
            labels.add(lm)
            fingerprints.add(fingerprint)
            sources[tag] = source
            spans, arrays, docs = (model[key] for key in ('spans', 'arrays', 'docs'))
            test = spans['test']
            if not model_sums:
                reference_docs = docs
            for key, value in docs.items():
                assert value.dtype == reference_docs[key].dtype == test_docs[key].dtype
                np.testing.assert_array_equal(value, reference_docs[key])
                np.testing.assert_array_equal(value[test], test_docs[key])
            emit('capture_verified', sha256=source['sha256'])

            target = out / tag
            target.mkdir()
            fit, tune_loss = (loss_panel(arrays, spans[split], 'mix') for split in ('fit', 'tune'))
            learned, params, timing[tag], coefficients, tune_rows = fit_model(model, fit, tune_loss, device, emit)
            del fit, tune_loss
            identity = dict(model=tag, lm=lm)
            tune.extend(dict(**identity, **row) for row in tune_rows)
            np.savez_compressed(target / 'ridge_coefficients.npz', pairs=r.PAIR_NAMES, modes=MODES, alphas=r.ALPHAS,
                                candidates=ROUTES[:2], **coefficients)
            previous_choices = r.report.member(root, previous, f'{tag}/test_choices.npz')
            raw, sealed_oracle = sealed_choices(previous_choices, prior_settings['policies'], masks['all'].shape)
            frozen = {label: np.full(raw.shape, code, dtype=np.uint8) for code, label in enumerate(BASELINES)}
            frozen.update({SEALED_PSBM: raw}, **learned)
            params.update(dict.fromkeys((*BASELINES, *ORACLES), 0))
            params[SEALED_PSBM] = sum(width for _, width in r.family_layout('PSBM', model['widths'])) + 1
            policies = (*frozen, *ORACLES)
            stages = [score_stage(loss_panel(arrays, test, stage), frozen, sealed_oracle[:, i], masks)
                      for i, stage in enumerate(r.STAGES)]
            sums, loads, oracles, diagnostics = (np.stack(values, axis=1) for values in zip(*stages, strict=True))
            np.testing.assert_array_equal(loads[:, 0, :-2], loads[:, 1, :-2])
            rows = list(summary_rows(identity, sums, loads, diagnostics, counts, policies, params))
            verify_summary(rows, recorded)
            metrics.extend(rows)
            model_sums.append(sums)
            choice = np.stack(tuple(frozen.values()), axis=1)
            np.savez_compressed(target / 'test_choices.npz', pairs=r.PAIR_NAMES, stages=r.STAGES, policies=tuple(frozen),
                                choice=choice, oracle_policies=ORACLES, oracle_choice=oracles)
            np.savez_compressed(target / 'document_sums.npz', pairs=r.PAIR_NAMES, stages=r.STAGES, policies=policies,
                                buckets=nr.BUCKETS, routes=ROUTES, counts=counts, nll_sums=sums, selected_counts=loads,
                                diagnostic_names=DIAGNOSTICS, diagnostic_sums=diagnostics)
            emit('model_complete', choice_sha256=u.digest(choice))
            del model, arrays, docs
        assert upstream == previous['upstream']
        nr.write_csv(out / 'model_summary.csv', metrics)
        nr.write_csv(out / 'tune.csv', tune)
        nr.write_csv(out / 'paired.csv', list(paired_rows(np.stack(model_sums), counts, policies)))
        progress.write(json.dumps(dict(event='bootstrap_complete', draws=DRAWS, seed=SEED)) + '\n')

    assert all(u.sha(path) == u.sha(src / path.name) == code[str(path)] for path in paths)
    assert u.sha(Path(previous_identity['path'])) == previous_identity['sha256']
    for source in sources.values():
        for member in (source, source['source']):
            assert u.sha(Path(member['path'])) == member['sha256']
    for location, binding in upstream.items():
        assert u.sha(Path(location) / 'manifest.json') == binding['manifest_sha256']
    settings = dict(command=[sys.executable, *sys.argv], captures=prior_settings['captures'],
                    pairs=r.PAIR_NAMES, primary_pair=r.PAIR_NAMES[0], splits=prior_settings['splits'],
                    split_hashes=prior_settings['split_hashes'], stages=r.STAGES, policies=policies, modes=MODES,
                    families={family: [r.VIEW_NAMES[c] for c in family] for family in FAMILIES},
                    lexical_support_indices=r.LEXICAL_SUPPORT_COLUMNS, timing=timing, alphas=r.ALPHAS,
                    batch_documents=r.BATCH, fitted_precision='float64', device=str(device), deterministic=True,
                    gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda, torch=str(torch.__version__),
                    numpy=np.__version__, tf32=False, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    fit='Raw native minus candidate NLL on all MIX FIT positions. Use v12_route population normalization and N*alpha ridge. Its tanh columns are discarded.',
                    selection='Minimum realized MIX TUNE NLL, first alpha on ties. Joint AB shares the selected joint-with-native alpha.',
                    routing='Select native unless a permitted candidate improves strictly. A wins candidate score ties. Frozen choices apply to both TEST stages. Rotation rolls by one whole document.',
                    oracle='Oracle2 keeps the sealed B tie rule. Oracle3 keeps native on equal loss and otherwise prefers A on a tie.',
                    choice_values=dict(zip(ROUTES, range(3), strict=True)),
                    choice_axes=['pair', 'policy', 'document', 'position'],
                    oracle_axes=['pair', 'stage', 'oracle_policy', 'document', 'position'],
                    nll_sum_axes=['pair', 'stage', 'policy', 'document', 'bucket'],
                    selected_count_axes=['pair', 'stage', 'policy', 'document', 'bucket', 'route'],
                    diagnostic_sum_axes=['pair', 'stage', 'diagnostic', 'document', 'bucket'],
                    coefficient_axes=dict(weights=['alpha', 'feature', 'pair_then_candidate'],
                                          intercept=['pair_then_candidate'], selected_alpha_index=['pair', 'mode']),
                    bootstrap=dict(draws=DRAWS, seed=SEED, contrast_batch=CONTRAST_BATCH, draw_batch=nr.DRAW_BATCH,
                                   interval='95% paired document percentile. Fixed-model mean and shared token denominator.'))
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_v12_origin', previous=previous_identity, sources=sources,
                     upstream=upstream, code=code, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('previous')
    args = parser.parse_args(argv)
    return run(args.name, args.previous)


if __name__ == '__main__':
    main()
