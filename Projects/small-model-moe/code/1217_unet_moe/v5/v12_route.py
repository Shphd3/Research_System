"""Fit a frozen Top1 router for captured pairs of expert computations."""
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

import v12_capture as capture


utility = capture.utility
nr, report = utility.nr, capture.report
PAIRS = (('lx0s7', 'jfs7'), ('lx7s7', 'jlb4'), ('lx0s7', 'jls6'))
PAIR_NAMES = tuple(':'.join(pair) for pair in PAIRS)
STAGES = tuple(capture.STAGES)
ALPHAS = utility.ALPHAS
TARGETS = ('raw', 'tanh')
VIEWS = dict(P='prefix', S='support', B='prediction', M='match', R='scores',
             H='hidden', C='pca', D='sae', Z='random')
VIEW_NAMES = dict(VIEWS, W='lexical_support')
LEXICAL_SUPPORT_COLUMNS = (0, 1, 2, 3, 6, 9)
FAMILIES = ('P', 'S', 'PS', 'PSB', 'PSBM', 'PSBMR', 'PSBMH', 'PSBMC', 'PSBMD', 'PSBMZ', 'PW')
CONTROLS = ('always_A', 'always_B', 'fit_best', 'repeated_query', 'past_tail_successor')
ORACLE, NATIVE = 'oracle_nondeployable', 'native_frozen'
BATCH, SEED, DRAWS = 16, 121848, 4096


def policy_name(family, target):
    return f'ridge_{target}_{family}'


def parts(span):
    for lo in range(span.start, span.stop, BATCH):
        yield slice(lo, min(lo + BATCH, span.stop))


def read_capture_documents(path, spec, start, shape):
    docs = nr.read_masks(path, dict(test_start=start, test_rows=shape[0]))
    assert docs['all'].shape == shape and spec.keys() == docs.keys()
    for name, array in docs.items():
        assert spec[name] == dict(shape=list(array.shape), dtype=str(array.dtype)), name
    return docs


def open_capture(u, tag, upstream):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_v12_capture'
    u.check_files(root, manifest['files'])
    assert u.sha(path) == digest

    def member(name):
        return report.member(root, manifest, name)

    source_identity = manifest['source']
    source_tag = Path(source_identity['path']).parent.name
    assert source_tag in capture.RUNS
    source = report.open_run(u, source_tag, upstream)
    assert source['provenance'] == source_identity and source['model'] == manifest['model']
    nr.verify_upstream(u, manifest['upstream'], upstream)
    for name, sha in manifest['sources'].items():
        assert manifest['files']['src/' + Path(name).name] == sha
    assert manifest['files']['access.json'] == manifest['access_sha256']
    settings = u.read(member('settings.json'))
    assert settings == manifest['settings']
    assert settings['features_sha256'] == source['refs']['features_sha256']
    for label in capture.ARMS:
        for stage, step in capture.STAGES.items():
            checkpoint = settings['checkpoints'][f'{label}_{stage}']
            assert checkpoint['sha256'] == source['manifest']['files'][f'{label}/{stage}.pt']
            assert checkpoint['step'] == step

    schema = u.read(member('schema.json'))
    length = capture.nt.data.SPAN
    start = next(iter(capture.SPLITS.values()))[0]
    spans, split_hashes = {}, {}
    assert schema['splits'].keys() == capture.SPLITS.keys()
    for name, (lo, hi) in capture.SPLITS.items():
        split = schema['splits'][name]
        assert split['corpus_range'] == [lo, hi]
        assert split['output_range'] == [lo - start, hi - start]
        assert (split['documents'], split['positions']) == (hi - lo, (hi - lo) * length)
        spans[name] = slice(lo - start, hi - start)
        split_hashes[name] = split['sha256']
    shape = (spans['test'].stop, length)
    doc_spec = schema['documents']
    assert doc_spec['file'] == 'documents.npz'
    docs = read_capture_documents(member('documents.npz'), doc_spec['arrays'], start, shape)

    specs, arrays = schema['arrays'], {}

    def array(name, expected_shape, dtype):
        spec = specs[name]
        assert (spec['file'], spec['shape'], spec['dtype']) == (name + '.npy', list(expected_shape), np.dtype(dtype).name)
        value = np.load(member(spec['file']), mmap_mode='r', allow_pickle=False)
        assert value.shape == expected_shape and value.dtype == dtype
        if dtype == np.float32:
            for part in parts(slice(0, shape[0])):
                assert np.isfinite(value[part]).all(), name
        arrays[name] = value
        return value

    losses = [('native', 'frozen', 0), *((label, stage, step) for label in capture.ARMS
                                        for stage, step in capture.STAGES.items())]
    for label, stage, step in losses:
        name = 'loss_native' if label == 'native' else f'loss_{label}_{stage}'
        spec = specs[name]
        assert (spec['arm'], spec['stage'], spec['step']) == (label, stage, step)
        array(name, shape, np.float32)
    widths = {}
    for view in VIEWS.values():
        name = 'feature_' + view
        if view in capture.DICTIONARIES:
            index = array(name + '_index', (*shape, 16), np.uint16)
            array(name + '_magnitude', (*shape, 16), np.float32)
            width = specs[name + '_index']['dictionary_width']
            assert 16 <= width <= 65536 and specs[name + '_magnitude']['dictionary_width'] == width
            for part in parts(slice(0, shape[0])):
                ordered = np.sort(index[part], axis=-1)
                assert (ordered[..., -1] < width).all() and (ordered[..., 1:] > ordered[..., :-1]).all(), name
        else:
            columns = specs[name]['columns']
            width = len(columns)
            assert width > 0 and width == len(set(columns))
            array(name, (*shape, width), np.float32)
    
        widths[view] = width
    assert specs.keys() == arrays.keys()
    assert specs['feature_prefix']['columns'][0] == 'token_seen'
    assert tuple(specs['feature_support']['columns']) == capture.SUPPORT
    return dict(arrays=arrays, widths=widths, schema=schema, docs=docs, spans=spans, split_hashes=split_hashes,
                provenance=dict(path=str(path), sha256=digest, source=source_identity, model=manifest['model'],
                                schema_sha256=manifest['files']['schema.json'],
                                documents_sha256=manifest['files']['documents.npz']))


def family_layout(family, widths):
    return [(VIEW_NAMES[letter], len(LEXICAL_SUPPORT_COLUMNS) if letter == 'W' else widths[VIEWS[letter]])
            for letter in family]


def feature_batch(arrays, widths, family, part, device):
    """Decode a document batch directly into one float64 design matrix."""
    layout = family_layout(family, widths)
    length = arrays['feature_prefix'].shape[1]
    out = torch.empty((part.stop - part.start, length, sum(width for _, width in layout)),
                      device=device, dtype=torch.float64)
    offset = 0
    for view, width in layout:
        name = 'feature_' + view
        block = out[..., offset:offset + width]
        if view == 'lexical_support':
            values = arrays['feature_support'][part][..., LEXICAL_SUPPORT_COLUMNS]
            block.copy_(torch.tensor(values, device=device))
        elif view in capture.DICTIONARIES:
            index = torch.tensor(arrays[name + '_index'][part].astype(np.int64), device=device)
            magnitude = torch.tensor(arrays[name + '_magnitude'][part], dtype=out.dtype, device=device)
            block.zero_().scatter_(-1, index, magnitude)
        else:
            block.copy_(torch.tensor(arrays[name][part], device=device))
        offset += width
    return out.flatten(0, 1)


def pair_losses(arrays, span, stage):
    return np.stack([np.stack([arrays[f'loss_{arm}_{stage}'][span] for arm in pair], axis=-1)
                     for pair in PAIRS], axis=-2)


def fit_ridges(read, width, fit_loss, span, device):
    """Fit all pair/target columns with one shared Cholesky factor per alpha."""
    arguments = dict(dtype=torch.float64, device=device)
    ce = torch.as_tensor(fit_loss, **arguments).flatten(0, 1)
    delta = ce[..., 1] - ce[..., 0]
    y = torch.stack((delta, (delta / 2).tanh()), dim=-1).flatten(1)
    n = len(y)
    intercept = y.mean(0)
    y.sub_(intercept)
    origin = read(slice(span.start, span.start + 1))[0].clone()
    total = torch.zeros(width, **arguments)
    for part in parts(span):
        total += read(part).sub_(origin).sum(0)
    offset = total / n
    gram = torch.zeros((width, width), **arguments)
    rhs = torch.zeros((width, y.shape[1]), **arguments)
    cursor = 0
    for part in parts(span):
        x = read(part).sub_(origin).sub_(offset)
        gram.addmm_(x.T, x)
        rhs.addmm_(x.T, y[cursor:cursor + len(x)])
        cursor += len(x)
    sd = (gram.diagonal() / n).sqrt()
    constant = sd == 0
    scale = sd.masked_fill(constant, 1.)
    gram.div_(scale[:, None]).div_(scale[None, :])
    rhs.div_(scale[:, None])
    weights = []
    for alpha in ALPHAS:
        system = gram.clone()
        system.diagonal().add_(n * alpha)
        factor = torch.linalg.cholesky(system)
        weights.append(torch.cholesky_solve(rhs, factor))
        del system, factor
    return dict(origin=origin, centered_mean=offset, scale=scale, constant=constant,
                intercept=intercept, weights=torch.stack(weights))


def standardize(x, fit):
    return x.sub_(fit['origin']).sub_(fit['centered_mean']).div_(fit['scale']).masked_fill_(fit['constant'], 0.)


def select_alphas(tune_nll):
    return tune_nll.argmin(axis=0)


def tune_ridges(read, fit, tune_loss, span):
    ce = torch.as_tensor(tune_loss, dtype=torch.float64, device=fit['scale'].device).flatten(0, 1)
    totals = ce.new_zeros((len(ALPHAS), len(PAIRS), len(TARGETS)))
    cursor = 0
    for part in parts(span):
        x = standardize(read(part), fit)
        batch_ce = ce[cursor:cursor + len(x)]
        for i, weight in enumerate(fit['weights']):
            prediction = (x @ weight + fit['intercept']).reshape(len(x), len(PAIRS), len(TARGETS))
            totals[i] += torch.where(prediction > 0, batch_ce[..., 0, None], batch_ce[..., 1, None]).sum(0)
        cursor += len(x)
    nll = (totals / len(ce)).cpu().numpy()
    return nll, select_alphas(nll)


def infer(read, fit, selected, span, length):
    bank = fit['weights']
    choice = torch.as_tensor(selected.ravel(), device=bank.device)
    rhs = torch.arange(bank.shape[-1], device=bank.device)
    weight = bank[choice, :, rhs].T.contiguous()
    decisions = np.empty((len(PAIRS), len(TARGETS), span.stop - span.start, length), dtype=np.uint8)
    for part in parts(span):
        x = standardize(read(part), fit)
        chosen = (x @ weight + fit['intercept']).gt(0).reshape(-1, length, len(PAIRS), len(TARGETS))
        decisions[..., part.start - span.start:part.stop - span.start, :] = chosen.permute(2, 3, 0, 1).cpu().numpy()
    return decisions


def rotate(choice):
    return np.roll(choice, 1, axis=-2)


def control_choices(fit_loss, prefix, support):
    shape = (len(PAIRS), *prefix.shape)
    fit_total = fit_loss.sum(axis=(0, 1), dtype=np.float64)
    best = fit_total[:, 0] < fit_total[:, 1]
    return dict(always_A=np.ones(shape, dtype=np.uint8), always_B=np.zeros(shape, dtype=np.uint8),
                fit_best=np.broadcast_to(best[:, None, None], shape).astype(np.uint8),
                repeated_query=np.broadcast_to(prefix > 0, shape).astype(np.uint8),
                past_tail_successor=np.broadcast_to(support > 0, shape).astype(np.uint8))


def stage_document_sums(loss, native, choices, masks):
    """Use one frozen choice array per policy and a stage-specific oracle."""
    oracle = np.moveaxis(loss[..., 0] < loss[..., 1], -1, 0).astype(np.uint8)
    sums = np.empty((len(PAIRS), len(choices) + 2, *masks['all'].shape[:1], len(nr.BUCKETS)), dtype=np.float64)
    selected = np.empty(sums[:, :-1].shape, dtype=np.int64)
    for i, choice in enumerate((*choices.values(), oracle)):
        for j in range(len(PAIRS)):
            use_a = choice[j].astype(bool)
            sums[j, i] = nr.document_sums(np.where(use_a, loss[..., j, 0], loss[..., j, 1]), masks)
            selected[j, i] = np.stack([(use_a & masks[bucket]).sum(-1) for bucket in nr.BUCKETS], axis=-1)
    sums[:, -1] = nr.document_sums(native, masks)
    return sums, selected, oracle


def summary_rows(tag, lm, sums, selected, counts, policies):
    totals = sums.sum(axis=-2)
    chosen = selected.sum(axis=-2)
    n = counts.sum(0)
    for p, (a, b) in enumerate(PAIRS):
        for s, stage in enumerate(STAGES):
            for i, policy in enumerate(policies):
                for k, bucket in enumerate(nr.BUCKETS):
                    count = int(n[k])
                    total = float(totals[p, s, i, k])
                    base_a, base_b = (float(totals[p, s, policies.index(base), k])
                                      for base in ('always_A', 'always_B'))
                    native = float(totals[p, s, policies.index(NATIVE), k])
                    selected_a = int(chosen[p, s, i, k]) if policy != NATIVE else None
                    yield dict(model=tag, lm=lm, pair=PAIR_NAMES[p], candidate_a=a, candidate_b=b,
                               policy=policy, stage=stage, bucket=bucket, n=count,
                               documents=int(np.count_nonzero(counts[:, k])), nll_sum=total,
                               native_nll=native / count if count else None, nll=total / count if count else None,
                               delta_vs_a=(total - base_a) / count if count else None,
                               delta_vs_b=(total - base_b) / count if count else None,
                               selected_a=selected_a, fraction_a=selected_a / count if count and policy != NATIVE else None,
                               nondeployable=policy == ORACLE)


def comparisons(sums, policies):
    named = [(policy, base) for policy in policies for base in ('always_A', 'always_B') if policy != base]
    named.extend((policy_name('PSBMD', 'raw'), policy_name(family, 'raw'))
                 for family in ('PSBM', 'PSBMH', 'PSBMZ', 'PSBMC', 'PSBMR'))
    match = policy_name('PSBM', 'raw')
    named.extend((match, policy_name(family, 'raw')) for family in ('PS', 'PSB'))
    named.append((match, match + '_rotated'))
    lexical = policy_name('PW', 'raw')
    named.extend(((match, lexical), (policy_name('PSB', 'raw'), lexical)))
    for p, pair in enumerate(PAIR_NAMES):
        for s, stage in enumerate(STAGES):
            for policy, base in named:
                left, right = policies.index(policy), policies.index(base)
                yield dict(pair=pair, stage=stage, policy=policy, reference=base), sums[:, p, s, left] - sums[:, p, s, right]


def paired_rows(sums, counts, policies, *, draws=DRAWS):
    contrasts = comparisons(sums, policies)
    while batch := list(islice(contrasts, 16)):
        keys, delta = zip(*batch, strict=True)
        stats = nr.bootstrap(np.stack(delta, axis=2), counts, seed=SEED, draws=draws)
        metadata = (dict(key, bucket=bucket) for key in keys for bucket in nr.BUCKETS)
        yield from (dict(key, **stat) for key, stat in zip(metadata, stats, strict=True))


def fit_and_choose(model, spans, fit_loss, tune_loss, device, out, emit):
    arrays, widths = model['arrays'], model['widths']
    test = spans['test']
    prefix = arrays['feature_prefix'][test, :, 0]
    support = arrays['feature_support'][test, :, 2]
    choices = control_choices(fit_loss, prefix, support)
    diagnostics, timing, coefficients = [], {}, {}
    for family in FAMILIES:
        width = sum(width for _, width in family_layout(family, widths))

        def read(part):
            return feature_batch(arrays, widths, family, part, device)

        started = perf_counter()
        fit = fit_ridges(read, width, fit_loss, spans['fit'], device)
        torch.cuda.synchronize(device)
        fitted = perf_counter()
        tune_nll, selected = tune_ridges(read, fit, tune_loss, spans['tune'])
        tuned = perf_counter()
        decisions = infer(read, fit, selected, test, prefix.shape[1])
        timing[family] = dict(fit_seconds=fitted - started, tune_seconds=tuned - fitted,
                              test_decision_seconds=perf_counter() - tuned, width=width)
        for key, value in fit.items():
            coefficients[f'{family}/{key}'] = value.cpu().numpy()
        coefficients[f'{family}/selected_alpha_index'] = selected
        for j, target in enumerate(TARGETS):
            policy = policy_name(family, target)
            choices[policy] = decisions[:, j]
            choices[policy + '_rotated'] = rotate(decisions[:, j])
            for p, pair in enumerate(PAIR_NAMES):
                for i, alpha in enumerate(ALPHAS):
                    diagnostics.append(dict(pair=pair, family=family, target=target, policy=policy,
                                            alpha=alpha, ridge_lambda=fit_loss.shape[0] * fit_loss.shape[1] * alpha,
                                            selected=bool(i == selected[p, j]), tune_nll=float(tune_nll[i, p, j]),
                                            fit_n=fit_loss.shape[0] * fit_loss.shape[1],
                                            tune_n=tune_loss.shape[0] * tune_loss.shape[1],
                                            width=width, parameters=width + 1, normalization_channels=width))
        emit('family_complete', family=family, **timing[family])
    np.savez_compressed(out / 'ridge_coefficients.npz', **coefficients)
    return choices, diagnostics, timing


def run(name, tags):
    import universal as u

    assert name.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(tag.isidentifier() and tag != name for tag in tags)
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
    modules = (sys.modules[__name__], capture, utility, nr, report, capture.sae_collect, u)
    paths = [Path(module.__file__).resolve() for module in modules]
    code = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)

    upstream, sources, fingerprints, lms = {}, {}, set(), set()
    metrics, tune, timing, model_sums = [], [], {}, []
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            def emit(event, **fields):
                progress.write(json.dumps(dict(event=event, model=tag, **fields), allow_nan=False) + '\n')

            model = open_capture(u, tag, upstream)
            provenance = model['provenance']
            lm, fingerprint = (provenance['source'][key] for key in ('lm', 'fingerprint'))
            assert lm not in lms and fingerprint not in fingerprints, 'duplicate model'
            lms.add(lm)
            fingerprints.add(fingerprint)
            sources[tag] = provenance
            docs, spans = model['docs'], model['spans']
            test = spans['test']
            if not model_sums:
                reference, split_hashes = docs, model['split_hashes']
                masks = {key: docs[key][test] for key in nr.BUCKETS}
                counts = np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)
                np.savez_compressed(out / 'test_documents.npz', line=docs['line'][test], index=docs['index'][test],
                                    counts=counts, buckets=nr.BUCKETS, **masks)
            else:
                assert model['split_hashes'] == split_hashes
                for key, value in docs.items():
                    assert value.dtype == reference[key].dtype
                    np.testing.assert_array_equal(value, reference[key], err_msg=f'{tag}/{key}')
            emit('capture_verified', sha256=provenance['sha256'])
            target = out / tag
            target.mkdir()
            arrays = model['arrays']
            fit_loss, tune_loss = (pair_losses(arrays, spans[split], 'mix') for split in ('fit', 'tune'))
            choices, diagnostics, timing[tag] = fit_and_choose(model, spans, fit_loss, tune_loss, device, target, emit)
            tune.extend(dict(model=tag, lm=lm, **row) for row in diagnostics)
            del fit_loss, tune_loss
            current_policies = (*choices, ORACLE, NATIVE)
            if not model_sums:
                policies = current_policies
            else:
                assert current_policies == policies
            stage_sums, stage_loads, oracles = [], [], []
            for stage in STAGES:
                sums, selected, oracle = stage_document_sums(pair_losses(arrays, test, stage),
                                                              arrays['loss_native'][test], choices, masks)
                stage_sums.append(sums)
                stage_loads.append(selected)
                oracles.append(oracle)
            sums = np.stack(stage_sums, axis=1)
            loads = np.stack(stage_loads, axis=1)
            np.testing.assert_array_equal(loads[:, 0, :-1], loads[:, 1, :-1])
            frozen_choice = np.stack(tuple(choices.values()), axis=1)
            np.savez_compressed(target / 'test_choices.npz', pairs=PAIR_NAMES, stages=STAGES, policies=tuple(choices),
                                choice=frozen_choice, oracle_choice=np.stack(oracles, axis=1))
            np.savez_compressed(target / 'document_sums.npz', pairs=PAIR_NAMES, stages=STAGES, buckets=nr.BUCKETS,
                                policies=policies, selected_a_policies=policies[:-1], sums=sums, selected_a=loads)
            metrics.extend(summary_rows(tag, lm, sums, loads, counts, policies))
            model_sums.append(sums)
            emit('model_complete', choice_sha256=u.digest(frozen_choice))
            del model, arrays, docs, frozen_choice, choices
        nr.write_csv(out / 'model_summary.csv', metrics)
        nr.write_csv(out / 'tune.csv', tune)
        nr.write_csv(out / 'paired.csv', list(paired_rows(np.stack(model_sums), counts, policies)))
        progress.write(json.dumps(dict(event='bootstrap_complete', draws=DRAWS, seed=SEED)) + '\n')

    assert all(u.sha(path) == u.sha(src / path.name) == code[str(path)] for path in paths)
    for source in sources.values():
        for item in (source, source['source']):
            assert u.sha(Path(item['path'])) == item['sha256']
    for location, info in upstream.items():
        assert u.sha(Path(location) / 'manifest.json') == info['manifest_sha256']
    settings = dict(command=[sys.executable, *sys.argv], captures=tags, pairs=PAIR_NAMES, primary_pair=PAIR_NAMES[0],
                    stages=capture.STAGES, splits=capture.SPLITS, split_hashes=split_hashes, policies=policies,
                    families={family: [VIEW_NAMES[c] for c in family] for family in FAMILIES},
                    lexical_support=dict(array='feature_support', indices=LEXICAL_SUPPORT_COLUMNS,
                                         columns=[capture.SUPPORT[i] for i in LEXICAL_SUPPORT_COLUMNS]),
                    dimensions={tag: {family: row['width'] for family, row in times.items()} for tag, times in timing.items()},
                    feature_schemas={tag: source['schema_sha256'] for tag, source in sources.items()},
                    timing=timing, batch_documents=BATCH, targets=dict(raw='B_mix - A_mix', tanh='tanh((B_mix - A_mix)/2)'),
                    alphas=ALPHAS, fit='Every FIT position. Population SD on FIT, constant channels zero, unpenalized intercept and lambda=N*alpha.',
                    selection='Minimum overall chosen MIX TUNE NLL. Ties use listed alpha order. Strictly positive score selects A. FIT-best and oracle loss ties select B.',
                    rotation='Roll TEST choices forward one whole document at the same position, with wraparound.',
                    stages_policy='All frozen choices apply unchanged at both stages. Oracle uses stage-specific TEST outcomes.',
                    choice_values=dict(A=1, B=0),
                    choice_axes=['pair', 'policy', 'document', 'position'],
                    oracle_axes=['pair', 'stage', 'document', 'position'],
                    sums_axes=['pair', 'stage', 'policy', 'document', 'bucket'],
                    counts_axes=['document', 'bucket'],
                    coefficient_axes=dict(weights=['alpha', 'feature', 'pair_then_target'],
                                          intercept=['pair_then_target'], selected_alpha_index=['pair', 'target']),
                    normalization='Center using x - origin - centered_mean, divide by scale, zero constant channels.',
                    bootstrap=dict(draws=DRAWS, seed=SEED, draw_batch=nr.DRAW_BATCH,
                                   interval='Paired document percentile 95%. Average loss sums across fixed models and divide by the shared sampled token count. Exclude draws with zero support.'),
                    device=str(device), gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                    fitted_precision='float64', deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_v12_route', sources=sources, upstream=upstream, code=code, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('captures', nargs='+')
    args = parser.parse_args(argv)
    return run(args.name, args.captures)


if __name__ == '__main__':
    main()
