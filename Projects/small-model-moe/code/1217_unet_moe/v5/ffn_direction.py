"""Separate learned FFN swap direction from self-distribution change cost."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import ffn_anchor as anchor
import ffn_switch as f
import ffn_teacher as teacher


route, nr, capture = f.route, f.nr, teacher.capture
SPLITS, ALPHAS = f.SPLITS, f.ALPHAS
SIZE = anchor.SIZE
PAIRS = f.PAIRS[:SIZE]
MASS_FLOOR = .02
BANKS = {f'split_{family}': (family, 'peer', 'split') for family in teacher.FAMILIES}
BANKS.update(scale_RX=('RX', 'peer', 'scale'), actual_split=('RX', 'actual', 'split'),
             moved_split=('RX', 'moved', 'split'), split_fixed=('RX', 'peer', 'fixed'))
PROBES = ('cost_only', 'direction_only', 'exact_C', 'exact_H')
ARCHIVED = ('native', 'oracle', 'actual_RX', 'peer_RX', 'peer_direct', 'peer_R', 'peer_RD', 'peer_RZ')
POLICIES = (*ARCHIVED, *BANKS, *PROBES, 'split_RX_displaced')
DIAGNOSTIC = ('oracle', 'peer_direct', 'exact_C', 'exact_H', 'split_RX_displaced')


def components(signal_ce, self_ce):
    """Return U, raw self KL C, and H = U + C in the two anchored alternate columns."""
    assert signal_ce.shape == self_ce.shape and signal_ce.ndim == 3 and signal_ce.shape[-1] == SIZE
    signal, own = (np.asarray(value, dtype=np.float64) for value in (signal_ce, self_ce))
    assert np.isfinite(signal).all() and np.isfinite(own).all()
    u = signal[..., :1] - signal[..., 1:]
    cost = own[..., 1:] - own[..., :1]
    assert (cost >= -teacher.SELF_ATOL).all(), 'Self KL is below the F06 tolerance'
    direction = u + cost
    np.testing.assert_allclose(direction - cost, u, atol=1e-12, rtol=0)
    return u, direction, cost


def runner_up_mass(scores, ranks):
    """Native rank-2 softmax mass, floored for target normalization."""
    ordered = torch.as_tensor(np.take_along_axis(scores, ranks[..., :2], axis=-1), dtype=torch.float64)
    assert (ordered[..., 0] >= ordered[..., 1]).all()
    return (ordered[..., 1:2] - ordered[..., :1]).sigmoid().clamp_min(MASS_FLOOR).numpy()


def fit_heads(read, width, labels, span, device):
    assert route.ALPHAS == ALPHAS and tuple(route.TARGETS) == ('raw', 'tanh')
    packed = np.stack((np.zeros_like(labels), labels), axis=-1)
    fit = route.fit_ridges(read, width, packed, span, device)
    fit['weights'] = fit['weights'][..., ::2].contiguous()
    fit['intercept'] = fit['intercept'][::2].contiguous()
    return fit


def predicted_heads(read, fit, part):
    x = route.standardize(read(part), fit)
    return x.unsqueeze(0) @ fit['weights'] + fit['intercept']


def gains(policy, h, cost, exact):
    """Supply an exact held-out component only for the two diagnostic reads."""
    if policy == 'cost_only':
        return -cost
    if policy == 'direction_only':
        return h
    if policy == 'exact_C':
        return h - exact[1]
    if policy == 'exact_H':
        return exact[0] - cost
    return h - cost


def batch_components(raw, mass, kind):
    """Undo target scaling and keep both the raw and applied cost predictions."""
    if kind == 'scale':
        return raw * mass, torch.zeros_like(raw), torch.zeros_like(raw)
    h, cost = raw.chunk(2, dim=-1)
    raw_cost = mass.square() * cost
    return mass * h, raw_cost, raw_cost.clamp_min(0.)


def evaluate_bank(read, fit, span, mass, kind, policies, *, tune_ce=None, selected=None, exact=None):
    """Tune on realized CE or emit fixed actions. Exact probes use peer/self CE only."""
    device = fit['weights'].device
    length = mass.shape[1]
    if tune_ce is not None:
        nll = {policy: torch.zeros(len(ALPHAS), dtype=torch.float64, device=device) for policy in policies}
    else:
        indices = sorted(set(selected.values()))
        fit = dict(fit, weights=fit['weights'][indices])
        actions = {policy: np.empty(mass.shape[:2], dtype=np.uint8) for policy in policies}
        predictions = {}
    for part in route.parts(span):
        local = slice(part.start - span.start, part.stop - span.start)
        w = torch.as_tensor(mass[local], device=device).flatten(0, 1)
        h, raw_cost, cost = batch_components(predicted_heads(read, fit, part), w, kind)
        actual = None if exact is None else tuple(torch.as_tensor(x[local], device=device).flatten(0, 1) for x in exact)
        if tune_ce is not None:
            y = torch.as_tensor(tune_ce[local], dtype=torch.float64, device=device).flatten(0, 1)
        for policy in policies:
            advantage = f.advantages(gains(policy, h, cost, actual))
            if tune_ce is not None:
                action = f.choose(advantage, SIZE)
                nll[policy] += y.expand(len(ALPHAS), -1, -1).gather(-1, action[..., None]).squeeze(-1).sum(-1)
            else:
                i = indices.index(selected[policy])
                actions[policy][local] = f.choose(advantage[i], SIZE).reshape(-1, length).cpu().numpy()
                if policy == 'split_RX':
                    for name, value in (('predicted_H', h), ('predicted_C_raw', raw_cost), ('predicted_C', cost)):
                        if name not in predictions:
                            predictions[name] = np.empty((*mass.shape[:2], SIZE - 1), dtype=np.float64)
                        predictions[name][local] = value[i].reshape(-1, length, SIZE - 1).cpu().numpy()
    if tune_ce is not None:
        return {policy: (value / tune_ce[..., 0].size).cpu().numpy() for policy, value in nll.items()}
    return actions, predictions


def fit_policies(source, arrays, rank_ce, losses, mass, device):
    tune_ce = rank_ce[SPLITS['tune'], ..., :SIZE]
    self_fit = losses['fit']['self']
    fit_signal = dict(peer=losses['fit']['peer'], moved=losses['fit']['moved'],
                      actual=rank_ce[SPLITS['fit'], ..., :SIZE])
    targets = {key: components(value, self_fit) for key, value in fit_signal.items()}
    exact = {split: components(losses[split]['peer'], losses[split]['self'])[1:] for split in ('tune', 'test')}
    actions, predictions, coefficients, rows, timings = {}, {}, {}, [], {}
    for name, (family, target, kind) in BANKS.items():
        policies = (name, *PROBES) if name == 'split_RX' else (name,)
        weights = {split: np.ones_like(values) for split, values in mass.items()} if kind == 'fixed' else mass
        w = weights['fit']
        u, h, cost = targets[target]
        labels = u / w if kind == 'scale' else np.concatenate((h / w, cost / (w * w)), axis=-1)
        width = f.R_WIDTH
        if family == 'RX':
            width += arrays['feature_ffn'].shape[-1]
        elif family != 'R':
            width += source['widths'][route.VIEWS[family[1]]]

        def read(part):
            return f.features(source, arrays, family, part, device)

        started = perf_counter()
        fit = fit_heads(read, width, labels, SPLITS['fit'], device)
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        fitted = perf_counter()
        nll = evaluate_bank(read, fit, SPLITS['tune'], weights['tune'], kind, policies, tune_ce=tune_ce,
                            exact=exact['tune'] if name == 'split_RX' else None)
        selected = {policy: int(values.argmin()) for policy, values in nll.items()}
        tuned = perf_counter()
        chosen, predicted = evaluate_bank(read, fit, SPLITS['test'], weights['test'], kind, policies,
                                          selected=selected, exact=exact['test'] if name == 'split_RX' else None)
        timings[name] = dict(fit_seconds=fitted - started, tune_seconds=tuned - fitted, test_seconds=perf_counter() - tuned)
        actions.update(chosen)
        predictions.update(predicted)
        coefficients.update({f'{name}/{key}': value.cpu().numpy() for key, value in fit.items()})
        for policy in policies:
            coefficients[f'{policy}/alpha_index'] = np.asarray(selected[policy])
            for i, alpha in enumerate(ALPHAS):
                rows.append(dict(scope='anchor', policy=policy, bank=name, family=family, target=target, width=width,
                                 alpha=alpha, selected=i == selected[policy], tune_nll=float(nll[policy][i]),
                                 fit_n=w[..., 0].size, tune_n=tune_ce[..., 0].size))
    actions['split_RX_displaced'] = f.displace(actions['split_RX'])
    return actions, predictions, coefficients, rows, timings


def open_baseline(u, tag, tags):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_teacher'
    u.check_files(root, manifest['files'])
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings'] and settings['baseline'] == manifest['baseline']
    assert set(tags) == set(settings['runs']) == manifest['sources'].keys()
    assert settings['scopes'] == f.SCOPES and settings['policies'] == list(teacher.POLICIES)
    assert settings['rank_pairs'] == [list(pair) for pair in f.PAIRS]
    assert settings['split_ranges'] == {key: list(span) for key, span in capture.SPLITS.items()}
    assert settings['teacher_axes'] == ['document', 'position', 'rank_pair']
    assert settings['action_axes'] == ['scope', 'policy', 'document', 'position']
    assert manifest['files']['access.json'] == manifest['access_sha256']
    for relative, sha in settings['arrays'].items():
        assert manifest['files'][relative] == sha
    for filename, sha in manifest['code'].items():
        assert manifest['files']['src/' + Path(filename).name] == sha
    assert u.sha(path) == digest
    return root, manifest, dict(path=str(path), sha256=digest)


def aligned_split(archive, split, source, rank_ce):
    span = SPLITS[split]
    docs = source['docs']
    for name, expected in (('line', docs['line'][span]), ('index', docs['index'][span]),
                           ('rank_ce', rank_ce[span]), ('split', split),
                           ('split_sha256', source['split_hashes'][split]), ('rank_pairs', f.PAIRS)):
        np.testing.assert_array_equal(archive[name], expected, err_msg=f'{split}/{name}')
    fields = ('peer', 'self', 'moved') if split == 'fit' else ('peer', 'self')
    losses = {}
    for name in fields:
        value = archive[name]
        assert value.shape == rank_ce[span].shape and value.dtype == np.float64 and np.isfinite(value).all()
        losses[name] = value[..., :SIZE].copy()
    if split == 'fit':
        lines = docs['line'][span].reshape(-1, teacher.o.BATCH)
        np.testing.assert_array_equal(archive['moved_donor_line'], np.roll(lines, 1, axis=1).ravel())
    return losses


def archived_actions(archive, docs, true_ce, peer_ce):
    test = SPLITS['test']
    for key, expected in (('scopes', tuple(f.SCOPES)), ('policies', teacher.POLICIES), ('rank_pairs', f.PAIRS),
                          ('line', docs['line'][test]), ('index', docs['index'][test]),
                          ('donor', np.roll(np.arange(len(true_ce)), 1))):
        np.testing.assert_array_equal(archive[key], expected, err_msg=key)
    actions = archive['actions']
    assert actions.dtype == np.uint8 and actions.shape == (len(f.SCOPES), len(teacher.POLICIES), *true_ce.shape[:2])
    selected = actions[tuple(f.SCOPES).index('anchor')]
    assert (selected < SIZE).all()
    result = {key: selected[teacher.POLICIES.index(key)] for key in ARCHIVED}
    assert not result['native'].any()
    np.testing.assert_array_equal(result['oracle'], true_ce[..., :SIZE].argmin(-1))
    np.testing.assert_array_equal(result['peer_direct'], peer_ce.argmin(-1))
    return result


def load_teacher(root, manifest, tag, source, rank_ce, identity):
    assert manifest['sources'][tag] == identity and manifest['settings']['split_hashes'] == source['split_hashes']

    def member(file):
        relative = f'{tag}/{file}.npz'
        assert manifest['settings']['arrays'][relative] == manifest['files'][relative]
        return np.load(route.report.member(root, manifest, relative), allow_pickle=False)

    losses = {}
    for split in SPLITS:
        with member(f'{split}_teacher_losses') as archive:
            losses[split] = aligned_split(archive, split, source, rank_ce)
    with member('test_actions') as archive:
        actions = archived_actions(archive, source['docs'], rank_ce[SPLITS['test']], losses['test']['peer'])
    return losses, actions


def summary_rows(identity, sums, loads, counts, models):
    totals, chosen = sums.sum(axis=1), loads.sum(axis=1)
    for i, policy in enumerate(POLICIES):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(counts[:, b].sum())
            denom = n * models
            nll, switched, harmful, beneficial, harm, win = totals[i, b]
            base = totals[POLICIES.index('native'), b, 0]
            yield dict(**identity, scope='anchor', policy=policy, bucket=bucket, n=n, n_models=models,
                       model_token_count=denom, nondeployable=policy in DIAGNOSTIC, nll_sum=float(nll),
                       nll=float(nll / denom) if denom else None, delta_vs_native=float((nll - base) / denom) if denom else None,
                       switched=int(switched), switch_fraction=float(switched / denom) if denom else None,
                       harmful=int(harmful), beneficial=int(beneficial), harm_total=float(harm), win_total=float(win),
                       **{f'chosen_{j}': int(value) for j, value in enumerate(chosen[i, b])})


def paired_rows(sums, counts, *, draws=f.DRAWS):
    pairs = dict.fromkeys([*((p, 'native') for p in POLICIES if p != 'native'),
                           *(('split_RX', p) for p in POLICIES if p != 'split_RX')])
    stream = iter(pairs)
    while batch := list(islice(stream, 16)):
        delta = np.stack([sums[:, POLICIES.index(p), ..., 0] - sums[:, POLICIES.index(r), ..., 0] for p, r in batch], axis=2)
        labels = (dict(scope='anchor', policy=p, reference_scope='anchor', reference=r, bucket=b)
                  for p, r in batch for b in nr.BUCKETS)
        stats = nr.bootstrap(delta, counts, seed=f.SEED, draws=draws)
        yield from (dict(**label, **stat) for label, stat in zip(labels, stats, strict=True))


def run(name, tags, baseline):
    import universal as u

    assert len(tags) == len(anchor.TAGS) and set(tags) == set(anchor.TAGS)
    names = (name, baseline, *tags)
    assert len(set(names)) == len(names) and all(tag.isidentifier() for tag in names)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    root, manifest, binding = open_baseline(u, baseline, tags)
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access_sha = u.sha(receipt)
    code = teacher.o.snapshot_sources(u, out)
    extra = [Path(module.__file__).resolve() for module in (anchor, teacher, teacher.allocation, f)]
    for path in (Path(__file__).resolve(), *extra, u.REPO / 'tools/check_assets.py'):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    checked, sources, timings = {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    results, all_loads, model_rows, tune_rows = [], [], [], []
    test = SPLITS['test']
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        for tag in tags:
            source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
            teacher.allocation.check_splits(source)
            provenance = source['provenance']
            capture_name = Path(provenance['path']).parent.name
            fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
            assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
            captures.add(capture_name)
            fingerprints.add(fingerprint)
            lms.add(lm)
            docs = source['docs']
            if not sources:
                reference = docs
                masks = {key: docs[key][test] for key in nr.BUCKETS}
                counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
            else:
                for key, value in reference.items():
                    assert docs[key].dtype == value.dtype
                    np.testing.assert_array_equal(docs[key], value, err_msg=f'{tag}/{key}')
            sources[tag] = identity
            losses, original = load_teacher(root, manifest, tag, source, rank_ce, identity)
            mass = {split: runner_up_mass(arrays['feature_current'][span], arrays['ranks'][span])
                    for split, span in SPLITS.items()}
            actions, predictions, coefficients, tuning, timings[tag] = fit_policies(source, arrays, rank_ce, losses, mass, device)
            actions.update(original)
            choices = np.stack([actions[p] for p in POLICIES])
            assert choices.dtype == np.uint8 and choices.shape == (len(POLICIES), *rank_ce[test].shape[:2])
            assert (choices < SIZE).all()
            ce = rank_ce[test, ..., :SIZE]
            sums, loads = f.document_results(ce, choices, masks)
            assert not loads[..., SIZE:].any()
            loads = loads[..., :SIZE]
            np.testing.assert_array_equal(loads.sum(-1), np.broadcast_to(counts, loads.shape[:-1]))
            results.append(sums)
            all_loads.append(loads)
            label = dict(run=tag, capture=capture_name, lm=lm)
            model_rows.extend(summary_rows(label, sums, loads, counts, 1))
            tune_rows.extend(dict(**label, **row) for row in tuning)
            dest = out / tag
            dest.mkdir()
            coords = dict(line=docs['line'][test], index=docs['index'][test], rank_pairs=PAIRS, policies=POLICIES)
            np.savez_compressed(dest / 'test_actions.npz', actions=choices, rank_ce=ce, ranks=arrays['ranks'][test],
                                mass=mass['test'], donor=np.roll(np.arange(len(ce)), 1), **predictions, **coords)
            np.savez_compressed(dest / 'document_sums.npz', sums=sums, loads=loads, counts=counts, buckets=nr.BUCKETS,
                                measures=f.MEASURES, **coords)
            np.savez_compressed(dest / 'ridge_coefficients.npz', alphas=ALPHAS, **coefficients)
            progress.write(json.dumps(dict(event='model_complete', run=tag, actions_sha256=u.digest(choices))) + '\n')
            del arrays, source, rank_ce, losses, original, actions, predictions, coefficients, ce
        assert captures == set(teacher.o.CAPTURES) and checked == manifest['upstream']
    model_sums = np.stack(results)
    pooled = summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), model_sums.sum(0),
                          np.stack(all_loads).sum(0), counts, len(tags))
    for file, rows in (('model_summary', model_rows), ('pooled', list(pooled)), ('tune', tune_rows),
                       ('paired', list(paired_rows(model_sums, counts)))):
        nr.write_csv(out / f'{file}.csv', rows)
    for item in (binding, manifest['baseline'], *(part for value in sources.values()
                 for part in (value, value['source'], value['source']['source']))):
        path = Path(item['path'])
        assert u.sha(path) == item['sha256']
        u.check_files(path.parent, u.read(path)['files'])
        assert u.sha(path) == item['sha256']
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == access_sha
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    outputs = {file.relative_to(out).as_posix(): u.sha(file) for file in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], baseline=binding, runs=tags, scope='anchor', policies=POLICIES,
                    rank_pairs=PAIRS, archived_policies=ARCHIVED, diagnostic_policies=DIAGNOSTIC, arrays=outputs,
                    split_ranges=capture.SPLITS, split_hashes=manifest['settings']['split_hashes'], timings=timings,
                    alphas=ALPHAS, banks=BANKS, mass_floor=MASS_FLOOR, self_atol=teacher.SELF_ATOL,
                    target='H = U + C. U is native minus alternate signal CE. C is raw alternate minus native self CE. Split fits H/w and C/w^2. Scale fits U/w. Fixed uses w=1.',
                    prediction='Rescale both heads and clamp predicted C at zero. Exact C is kept raw. Native gain is zero and wins ties. Displacement rolls selected split_RX actions by one TEST document.',
                    selection='Select the first alpha minimizing realized TUNE NLL for each fitted read, including each exact-component probe. Archived policies and displacement reuse their original selections.',
                    coefficient_columns=['H_rank_1_3', 'H_rank_1_4', 'C_rank_1_3', 'C_rank_1_4'],
                    scale_columns=['U_rank_1_3', 'U_rank_1_4'], component_axes=['document', 'position', 'alternate_rank_pair'],
                    action_axes=['policy', 'document', 'position'], document_sum_axes=['policy', 'document', 'bucket', 'measure'],
                    dtype='float64', tf32=False, deterministic=True, torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    bootstrap=dict(seed=f.SEED, draws=f.DRAWS, contrast='Policy minus reference over paired documents and fixed models'))
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_ffn_direction', sources=sources, upstream=checked, baseline=binding,
                     code=code, access_sha256=access_sha, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == digest for key, digest in outputs.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--baseline', default='f06dev')
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.baseline)


if __name__ == '__main__':
    main()
