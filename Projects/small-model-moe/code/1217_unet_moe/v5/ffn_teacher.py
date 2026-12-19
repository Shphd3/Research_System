"""Test whether peer predictions improve frozen FFN pair-routing supervision."""
import argparse
from itertools import islice, product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import ffn_allocation as allocation
import ffn_opportunity as o
import ffn_switch as f


route, nr, capture = f.route, f.nr, o.capture
SPLITS, SCOPES = f.SPLITS, f.SCOPES
TARGETS = ('actual', 'peer', 'self', 'moved', 'mixed')
FAMILIES = ('RX', 'R', 'RD', 'RZ')
POLICIES = ('native', 'oracle', 'peer_direct', 'peer_displaced',
            *(f'{target}_{family}' for target, family in product(TARGETS, FAMILIES)))
DIAGNOSTIC = ('oracle', 'peer_direct', 'peer_displaced')
SELF_ATOL = 2 * o.CE_ATOL


def peer_probability(read_native, models, student):
    """Average the other models' probabilities on the same visible prefix."""
    peers = tuple(model for model in models if model != student)
    first, *remaining = peers
    probability = read_native(first).softmax(dim=-1)
    for model in remaining:
        probability.add_(read_native(model).softmax(dim=-1))
    return probability.div_(len(peers))


def expected_costs(log_probability, peer, own, *, moved):
    """Reduce one vocabulary head in FP64, using a within-batch document donor on FIT."""
    names = ('peer', 'self', 'moved') if moved else ('peer', 'self')
    result = {name: [] for name in names}
    for doc, logp in enumerate(log_probability):
        neg_logp = -logp.double()
        result['peer'].append((peer[doc] * neg_logp).sum(dim=-1))
        result['self'].append((own[doc] * neg_logp).sum(dim=-1))
        if moved:
            result['moved'].append((peer[doc - 1] * neg_logp).sum(dim=-1))
    return {name: torch.stack(parts) for name, parts in result.items()}


@torch.no_grad()
def batch_outcomes(arms, student, words, *, moved):
    x, y = words[:, :-1], words[:, 1:]
    arm = arms[student]
    peer = peer_probability(lambda tag: arms[tag].top1(arms[tag].encode(x)), arms, student)
    read = o.read_prefix(arm, x)
    logits = read.pop('logits')
    assert logits.dtype == peer.dtype == torch.float32
    native = capture.nt.per_position_ce(logits, y)
    own = logits.softmax(dim=-1)
    del logits
    true_losses, costs = [], []
    model = arm.model
    for content in read['pair_contents'].unbind(-2):
        logp = model.lm_head(model.final_norm(read['residual'] + content)).log_softmax(dim=-1)
        true_losses.append(-logp.gather(-1, y.unsqueeze(-1)).squeeze(-1))
        costs.append(expected_costs(logp, peer, own, moved=moved))
        del logp
    scores, chosen = read['feature_current'], read['chosen']
    actual = dict(native_ce=native, loss_pairs=torch.stack(true_losses, dim=-1), feature_current=scores,
                  ranks=o.rank_order(scores, chosen).to(torch.uint8), native_pair=o.pair_ids(chosen).to(torch.uint8))
    expected = {key: torch.stack([column[key] for column in costs], dim=-1) for key in costs[0]}
    return actual, expected


def rank_expected(losses, scores, ranks, native_pair):
    selected = np.take_along_axis(losses, native_pair[..., None], axis=-1).squeeze(-1)
    return f.rank_losses(losses, scores, ranks, native_pair, selected)


def capture_student(arms, tag, pools, source, arrays, rank_ce, dest, device, emit):
    timing, maxima = {}, {}
    teacher = {}
    torch.cuda.reset_peak_memory_stats(device)
    for split, span in SPLITS.items():
        rows, _ = pools[split]
        true_ce = rank_ce[span]
        names = ('peer', 'self', 'moved') if split == 'fit' else ('peer', 'self')
        values = {name: np.empty(true_ce.shape, dtype=np.float64) for name in names}
        start = perf_counter()
        gpu_seconds, max_self_gap, batches = 0., 0., 0
        for part in route.parts(span):
            local = slice(part.start - span.start, part.stop - span.start)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            words = capture.nt.ids(rows[local], device)
            actual, expected = batch_outcomes(arms, tag, words, moved=split == 'fit')
            end.record()
            end.synchronize()
            gpu_seconds += begin.elapsed_time(end) / 1000
            batches += 1
            native_archived = source['arrays']['loss_native'][part]
            errors = o.verify_native(actual, torch.tensor(native_archived, device=device))
            scores, ranks, pair = (actual[key].cpu().numpy() for key in ('feature_current', 'ranks', 'native_pair'))
            for name, observed in (('ranks', ranks), ('native_pair', pair)):
                np.testing.assert_array_equal(observed, arrays[name][part], err_msg=f'{split}/{name}')
            pair_ce = actual['loss_pairs'].cpu().numpy()
            errors['pair_vs_f03'] = float(np.max(np.abs(pair_ce - arrays['loss_pairs'][part])))
            assert errors['pair_vs_f03'] <= o.CE_ATOL
            live_rank = f.rank_losses(pair_ce, scores, ranks, pair, native_archived)
            np.testing.assert_allclose(live_rank, rank_ce[part], atol=o.CE_ATOL, rtol=0)
            for key, value in expected.items():
                loss = value.cpu().numpy()
                assert loss.dtype == np.float64 and np.isfinite(loss).all()
                values[key][local] = rank_expected(loss, scores, ranks, pair)
            self_ce = values['self'][local]
            gap = float((self_ce[..., 0] - self_ce.min(axis=-1)).max())
            assert gap <= SELF_ATOL, (tag, split, part, gap)
            max_self_gap = max(max_self_gap, gap)
            for key, error in errors.items():
                maxima[key] = max(maxima.get(key, 0.), error)
        vocab_heads = len(arms) + len(f.PAIRS)
        n = true_ce[..., 0].size
        timing[split] = dict(batches=batches, positions=n, gpu_seconds=gpu_seconds,
                             wall_seconds=perf_counter() - start, max_self_native_gap=max_self_gap,
                             student_native_heads_per_position=1, peer_heads_per_position=len(arms) - 1,
                             student_pair_heads_per_position=len(f.PAIRS), vocabulary_projections=n * vocab_heads,
                             vocabulary_mac=n * vocab_heads * arms[tag].model.dim * arms[tag].model.vocab)
        docs = source['docs']
        metadata = dict(line=docs['line'][span], index=docs['index'][span], split=split,
                        split_sha256=source['split_hashes'][split], rank_pairs=f.PAIRS, rank_ce=true_ce)
        if split == 'fit':
            metadata['moved_donor_line'] = metadata['line'].reshape(-1, o.BATCH)[:, np.roll(np.arange(o.BATCH), 1)].ravel()
        np.savez_compressed(dest / f'{split}_teacher_losses.npz', **metadata, **values)
        if split == 'fit':
            teacher['fit'] = values
        elif split == 'test':
            teacher['test_peer'] = values['peer']
        emit('split_complete', run=tag, split=split, **timing[split])
    diagnostics = dict(splits=timing, max_true_ce_error=maxima,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return teacher, diagnostics


def fit_policy(read, width, fit_ce, tune_ce, device, policy):
    fit, nll, selected, fitted = f.calibrate(read, width, fit_ce, tune_ce, SPLITS['fit'], SPLITS['tune'], device)
    # The policy name is independent of the feature family. Only F03's literal RX triggers forced inference.
    actions = f.infer(read, fit, selected, SPLITS['test'], fit_ce.shape[1], policy)
    return actions, fit, nll, selected, fitted


def fit_policies(source, arrays, rank_ce, teacher, device):
    actual, tune = (rank_ce[SPLITS[key]] for key in ('fit', 'tune'))
    targets = dict(actual=actual, **teacher, mixed=.5 * teacher['peer'] + .5 * actual)
    actions, coefficients, rows = {}, {}, []
    for (target, ce), family in product(targets.items(), FAMILIES):
        policy = f'{target}_{family}'
        width = f.R_WIDTH
        if family == 'RX':
            width += arrays['feature_ffn'].shape[-1]
        elif family != 'R':
            width += source['widths'][route.VIEWS[family[1]]]

        def read(part):
            return f.features(source, arrays, family, part, device)

        started = perf_counter()
        chosen, fit, nll, selected, fitted = fit_policy(read, width, ce, tune, device, policy)
        elapsed = perf_counter() - started
        actions.update(chosen)
        for key in ('origin', 'centered_mean', 'scale', 'constant', 'intercept'):
            coefficients[f'{policy}/{key}'] = fit[key].cpu().numpy()
        for scope in SCOPES:
            key = 'ridge', scope
            index = selected[key]
            coefficients[f'{scope}/{policy}/weights'] = fit['weights'][index].cpu().numpy()
            coefficients[f'{scope}/{policy}/alpha_index'] = np.asarray(index)
            for i, alpha in enumerate(f.ALPHAS):
                rows.append(dict(policy=policy, target=target, family=family, scope=scope, alpha=alpha,
                                 selected=i == index, tune_nll=float(nll[key][i]), width=width,
                                 fit_n=ce[..., 0].size, tune_n=tune[..., 0].size, ridge_lambda=ce[..., 0].size * alpha,
                                 fit_seconds=fitted - started, policy_seconds=elapsed))
    return actions, coefficients, rows


def assemble(actions, true_ce, peer_ce):
    for scope, size in SCOPES.items():
        actions[scope, 'native'] = np.zeros(true_ce.shape[:2], dtype=np.uint8)
        actions[scope, 'oracle'] = true_ce[..., :size].argmin(-1).astype(np.uint8)
        actions[scope, 'peer_direct'] = peer_ce[..., :size].argmin(-1).astype(np.uint8)
        actions[scope, 'peer_displaced'] = f.displace(actions[scope, 'peer_RX'])
    return np.stack([[actions[scope, policy] for policy in POLICIES] for scope in SCOPES])


def verify_baseline(root, manifest, tag, identity, source, true_ce, actions):
    assert manifest['sources'][tag] == identity
    assert manifest['settings']['split_hashes'] == source['split_hashes']
    relative = f'{tag}/test_actions.npz'
    assert manifest['settings']['arrays'][relative] == manifest['files'][relative]
    test, docs = SPLITS['test'], source['docs']
    with np.load(route.report.member(root, manifest, relative), allow_pickle=False) as archived:
        for key, expected in (('scopes', tuple(SCOPES)), ('policies', f.POLICIES), ('rank_pairs', f.PAIRS),
                              ('rank_ce', true_ce), ('line', docs['line'][test]), ('index', docs['index'][test]),
                              ('donor', np.roll(np.arange(len(true_ce)), 1))):
            np.testing.assert_array_equal(archived[key], expected, err_msg=f'{tag}/{key}')
        choices = archived['actions']
    assert choices.dtype == np.uint8 and choices.shape == (len(SCOPES), len(f.POLICIES), *true_ce.shape[:2])
    for s, (scope, size) in enumerate(SCOPES.items()):
        assert (choices[s] < size).all()
        for policy in ('native', 'oracle', *FAMILIES):
            current = policy if policy in ('native', 'oracle') else f'actual_{policy}'
            np.testing.assert_array_equal(actions[scope, current], choices[s, f.POLICIES.index(policy)],
                                          err_msg=f'{tag}/{scope}/{current}')
        np.testing.assert_array_equal(f.displace(actions[scope, 'actual_RX']), choices[s, f.POLICIES.index('RX_displaced')])


def summary_rows(identity, sums, loads, counts, n_models):
    totals, chosen = sums.sum(axis=-3), loads.sum(axis=-3)
    support = counts.sum(axis=0)
    for s, scope in enumerate(SCOPES):
        for p, policy in enumerate(POLICIES):
            for b, bucket in enumerate(nr.BUCKETS):
                n = int(support[b])
                denom = n * n_models
                nll, switched, harmful, beneficial, harm, win = totals[s, p, b]
                delta = nll - totals[s, POLICIES.index('native'), b, 0]
                yield dict(**identity, scope=scope, policy=policy, bucket=bucket, n=n, n_models=n_models,
                           model_token_count=denom, nondeployable=policy in DIAGNOSTIC,
                           extra_teacher_models_at_test=3 if policy == 'peer_direct' else 0,
                           nll_sum=float(nll), nll=float(nll / denom) if denom else None,
                           delta_vs_native=float(delta / denom) if denom else None, switched=int(switched),
                           switch_fraction=float(switched / denom) if denom else None,
                           harmful=int(harmful), beneficial=int(beneficial), harm_total=float(harm), win_total=float(win),
                           **{f'chosen_{i}': int(load) for i, load in enumerate(chosen[s, p, b])})


def paired_rows(sums, counts, *, draws=f.DRAWS):
    pairs = dict.fromkeys([*((policy, ref) for ref in ('native', 'actual_RX') for policy in POLICIES if policy != ref),
                           *(('peer_RX', ref) for ref in ('mixed_RX', 'moved_RX', 'self_RX', 'peer_direct',
                                                         'peer_displaced', 'peer_R', 'peer_RD', 'peer_RZ'))])
    for s, scope in enumerate(SCOPES):
        pending = iter(pairs)
        while batch := list(islice(pending, 16)):
            delta = np.stack([sums[:, s, POLICIES.index(policy), ..., 0] - sums[:, s, POLICIES.index(ref), ..., 0]
                              for policy, ref in batch], axis=2)
            labels = (dict(scope=scope, policy=policy, reference_scope=scope, reference=ref, bucket=bucket)
                      for policy, ref in batch for bucket in nr.BUCKETS)
            stats = nr.bootstrap(delta, counts, seed=f.SEED, draws=draws)
            yield from (dict(**label, **stat) for label, stat in zip(labels, stats, strict=True))


def run(name, tags, baseline):
    import engine
    import probe_capture
    import universal as u

    names = (name, baseline, *tags)
    assert len(tags) == len(o.CAPTURES) and len(set(names)) == len(names)
    assert all(tag.isidentifier() and tag != 'pooled' for tag in names)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    code = o.snapshot_sources(u, out)
    for path in (Path(__file__).resolve(), Path(f.__file__).resolve(), Path(allocation.__file__).resolve(),
                 u.REPO / 'tools/check_assets.py'):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    prior_root, prior, baseline_binding = allocation.open_baseline(u, baseline, tags)

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert o.BATCH == capture.BATCH == route.BATCH == 16
    checked, opened, sources, arms, pools = {}, {}, {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    for tag in tags:
        source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
        provenance = source['provenance']
        fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
        capture_name = Path(provenance['path']).parent.name
        assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
        captures.add(capture_name)
        fingerprints.add(fingerprint)
        lms.add(lm)
        allocation.check_splits(source)
        pools[tag], vocab = o.verified_pools(u, source, checked)
        docs = source['docs']
        if not opened:
            reference_docs, split_hashes = docs, source['split_hashes']
        else:
            assert source['split_hashes'] == split_hashes
            for key, value in reference_docs.items():
                assert docs[key].dtype == value.dtype
                np.testing.assert_array_equal(docs[key], value, err_msg=f'{tag}/{key}')
        base = probe_capture.load_model(provenance['model'])
        assert engine.fingerprint(base) == fingerprint
        assert (base.dim, base.span, base.vocab) == (256, capture.nt.data.SPAN, vocab)
        arms[tag] = o.frozen_arm(base)
        assert engine.fingerprint(arms[tag].model) == fingerprint
        opened[tag] = source, arrays, rank_ce
        sources[tag] = identity
    assert captures == set(o.CAPTURES) and prior['upstream'] == checked

    test = SPLITS['test']
    masks = {key: reference_docs[key][test] for key in nr.BUCKETS}
    counts = np.stack([masks[key].sum(-1) for key in nr.BUCKETS], axis=-1)
    results, loads_by_model, model_rows, tuning, diagnostics = [], [], [], [], {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **fields):
            line = json.dumps(dict(event=event, **fields), allow_nan=False)
            progress.write(line + '\n')
            print(line, flush=True)

        for tag, (source, arrays, rank_ce) in opened.items():
            dest = out / tag
            dest.mkdir()
            teachers, diagnostics[tag] = capture_student(arms, tag, pools[tag], source, arrays, rank_ce, dest, device, emit)
            torch.cuda.reset_peak_memory_stats(device)
            actions, coefficients, rows = fit_policies(source, arrays, rank_ce, teachers['fit'], device)
            diagnostics[tag]['fit_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            diagnostics[tag]['fit_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
            test_ce = rank_ce[test]
            choices = assemble(actions, test_ce, teachers['test_peer'])
            verify_baseline(prior_root, prior, tag, sources[tag], source, test_ce, actions)
            sums, loads = f.document_results(test_ce, choices, masks)
            np.testing.assert_array_equal(loads.sum(-1), np.broadcast_to(counts, loads.shape[:-1]))
            identity = dict(run=tag, lm=source['provenance']['source']['lm'])
            model_rows.extend(summary_rows(identity, sums, loads, counts, 1))
            tuning.extend(dict(**identity, **row) for row in rows)
            results.append(sums)
            loads_by_model.append(loads)
            coordinates = dict(line=reference_docs['line'][test], index=reference_docs['index'][test],
                               scopes=tuple(SCOPES), policies=POLICIES, rank_pairs=f.PAIRS)
            np.savez_compressed(dest / 'test_actions.npz', actions=choices, donor=np.roll(np.arange(len(test_ce)), 1), **coordinates)
            np.savez_compressed(dest / 'document_sums.npz', sums=sums, loads=loads, counts=counts,
                                measures=f.MEASURES, buckets=nr.BUCKETS, **coordinates)
            np.savez_compressed(dest / 'ridge_coefficients.npz', alphas=f.ALPHAS, **coefficients)
            emit('model_complete', **identity, actual_actions_exact=True)
            del teachers, actions, choices, coefficients
        for tag, arm in arms.items():
            assert engine.fingerprint(arm.model) == sources[tag]['source']['source']['fingerprint']
            assert all(p.grad is None for p in arm.parameters())
        model_sums = np.stack(results)
        pooled = summary_rows(dict(run='pooled', lm='pooled'), model_sums.sum(0),
                              np.stack(loads_by_model).sum(0), counts, len(tags))
        for file, rows in (('model_summary', model_rows), ('pooled', list(pooled)), ('tune', tuning),
                           ('paired', list(paired_rows(model_sums, counts)))):
            nr.write_csv(out / f'{file}.csv', rows)
        emit('bootstrap_complete', seed=f.SEED, draws=f.DRAWS)

    u.save(out / 'diagnostics.json', diagnostics)
    bindings = [baseline_binding]
    for identity in sources.values():
        bindings.extend((identity, identity['source'], identity['source']['source']))
    for binding in bindings:
        path = Path(binding['path'])
        assert u.sha(path) == binding['sha256']
        u.check_files(path.parent, u.read(path)['files'])
        assert u.sha(path) == binding['sha256']
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    outputs = {path.relative_to(out).as_posix(): u.sha(path) for path in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, baseline=baseline_binding, arrays=outputs,
                    scopes=SCOPES, policies=POLICIES, diagnostic_policies=DIAGNOSTIC, families=FAMILIES,
                    rank_pairs=f.PAIRS, split_ranges=capture.SPLITS, split_hashes=split_hashes, batch=o.BATCH,
                    alphas=f.ALPHAS, teacher_axes=['document', 'position', 'rank_pair'],
                    action_axes=['scope', 'policy', 'document', 'position'],
                    document_sum_axes=['scope', 'policy', 'document', 'bucket', 'measure'],
                    fit='Use native-minus-alternate CE. Peer averages three other native distributions. Self uses the student native distribution. Moved rolls the peer by one document within each FIT batch. Mixed averages peer and archived true CE.',
                    selection='Minimum realized TUNE NLL over the original three alphas separately for each scope. Learned TEST choices use only the original prefix features.',
                    test='Peer-direct uses three additional native teacher reads and six candidate projections per position to score all pairs and applies the scope. Oracle uses true TEST outcomes. Displaced rolls peer RX decisions by one TEST document.',
                    precision='FP32 forward and probability distributions. FP64 vocabulary products, reductions and ridge fits.',
                    bootstrap=dict(seed=f.SEED, draws=f.DRAWS, contrast='Policy minus reference, paired documents and fixed models'),
                    self_native_atol=SELF_ATOL, tf32=False, deterministic=True, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_ffn_teacher', sources=sources, baseline=baseline_binding, upstream=checked,
                     code=code, access_sha256=receipt_sha, settings=settings))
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
