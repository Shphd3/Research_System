"""Predict anchored FFN swap direction with a vector dot product."""
import argparse
from itertools import islice
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import ffn_direction as d


f, teacher, route, nr, capture = d.f, d.teacher, d.route, d.nr, d.capture
o = teacher.o
SPLITS, SIZE, ALPHAS = d.SPLITS, d.SIZE, d.ALPHAS
DIM, RANK, RANDOM_SEED, ATOL = 256, 32, 121854, 5e-5
DEPLOY = ('vector_RX', 'actual_vector_RX', 'rank32', 'random32')
SUPPLIED = ('supplied_A', 'supplied_Z', 'exact_vector')
LEARNED = (*DEPLOY, *SUPPLIED)
ARCHIVED = ('native', 'oracle', 'peer_RX', 'peer_direct', 'split_RX', 'actual_split', 'exact_H')
POLICIES = (*ARCHIVED, *LEARNED, 'vector_RX_displaced')
DIAGNOSTIC = (*SUPPLIED, 'oracle', 'peer_direct', 'exact_H', 'vector_RX_displaced')


def anchor_ids(ranks):
    first = ranks[..., :1].expand_as(ranks[..., 1:])
    return o.pair_ids(torch.stack((first, ranks[..., 1:]), dim=-1))


def swap_vectors(read, ranks, normalize):
    ids = anchor_ids(ranks)
    contents = read['pair_contents'].gather(-2, ids.unsqueeze(-1).expand(*ids.shape, read['residual'].shape[-1]))
    states = normalize(read['residual'].unsqueeze(-2) + contents)
    return states[..., 1:, :] - states[..., :1, :]


def signal_vectors(logits, peer, weight, target):
    p = logits.softmax(-1)
    return (peer - p) @ weight, weight[target] - p @ weight


def dot(a, z):
    return (a.unsqueeze(-2) * z).sum(-1)


@torch.no_grad()
def capture_student(arms, tag, pools, source, arrays, rank_ce, losses, device):
    """Keep only four FP32 vectors per position, on the host for this student."""
    storage = np.empty((*rank_ce.shape[:2], 4, DIM), dtype=np.float32)
    model = arms[tag].model
    clocks = {}
    for split, span in SPLITS.items():
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        rows, _ = pools[split]
        ce = rank_ce[span, ..., :SIZE]
        _, peer_h, _ = d.components(losses[split]['peer'], losses[split]['self'])
        _, actual_h, _ = d.components(ce, losses[split]['self'])
        references = dict(peer=peer_h, actual=actual_h)
        maxima = dict.fromkeys(references, 0.)
        error_sums = dict.fromkeys(references, 0.)
        sums = dict.fromkeys(references, 0.)
        gpu_seconds, batches = 0., 0
        for part in route.parts(span):
            offset = local_part(part, span)
            words = capture.nt.ids(rows[offset], device)
            x, y = words[:, :-1], words[:, 1:]
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            peer = teacher.peer_probability(lambda other: arms[other].top1(arms[other].encode(x)), arms, tag)
            read = o.read_prefix(arms[tag], x)
            scores, chosen = read['feature_current'], read['chosen']
            ranks = o.rank_order(scores, chosen)
            logits = read.pop('logits')
            assert logits.dtype == peer.dtype == model.lm_head.weight.dtype == torch.float32
            a, actual = signal_vectors(logits, peer, model.lm_head.weight, y)
            z = swap_vectors(read, ranks, model.final_norm)
            native = capture.nt.per_position_ce(logits, y)
            end.record()
            end.synchronize()
            gpu_seconds += begin.elapsed_time(end) / 1000
            batches += 1
            np.testing.assert_array_equal(ranks.cpu(), arrays['ranks'][part], err_msg=f'{tag}/{split}/ranks')
            np.testing.assert_array_equal(o.pair_ids(chosen).cpu(), arrays['native_pair'][part])
            np.testing.assert_allclose(native.cpu(), source['arrays']['loss_native'][part], atol=o.CE_ATOL, rtol=0)
            for key, signal in (('peer', a), ('actual', actual)):
                measured = dot(signal.double(), z.double()).cpu().numpy()
                error = np.abs(measured - references[key][offset])
                largest = float(error.max())
                assert largest <= ATOL, (tag, split, part, key, largest, ATOL)
                maxima[key] = max(maxima[key], largest)
                error_sums[key] += float(error.sum())
                sums[key] += float(measured.sum())
            block = torch.cat((a.unsqueeze(-2), actual.unsqueeze(-2), z), dim=-2)
            assert block.dtype == torch.float32 and torch.isfinite(block).all()
            storage[part] = block.cpu().numpy()
            del logits, peer, read, a, actual, z, block
        n = ce[..., 0].size
        clocks[split] = dict(batches=batches, positions=n, gpu_seconds=gpu_seconds, wall_seconds=perf_counter() - started,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                             max_abs_error=maxima, mean_abs_error={key: value / (2 * n) for key, value in error_sums.items()},
                             direction_mean={key: value / (2 * n) for key, value in sums.items()},
                             vocabulary_projections=len(arms) * n, vocabulary_to_hidden_products=2 * n,
                             vocabulary_matrix_mac=(len(arms) + 2) * n * model.vocab * DIM)
    return storage, clocks


def local_part(part, span):
    return slice(part.start - span.start, part.stop - span.start)


def fit_ridge(read_x, read_y, span, device):
    """Accumulate the same FIT normalization and N*alpha penalty as v12_route."""
    origin = read_x(slice(span.start, span.start + 1))[0].clone()
    x_sum = torch.zeros_like(origin)
    y_sum = torch.zeros_like(read_y(slice(span.start, span.start + 1))[0])
    n = 0
    for part in route.parts(span):
        x, y = read_x(part), read_y(part)
        x_sum += (x - origin).sum(0)
        y_sum += y.sum(0)
        n += len(x)
    offset, intercept = x_sum / n, y_sum / n
    width = origin.numel()
    gram = origin.new_zeros(width, width)
    rhs = origin.new_zeros(width, intercept.numel())
    for part in route.parts(span):
        x = read_x(part).sub_(origin).sub_(offset)
        gram.addmm_(x.T, x)
        rhs.addmm_(x.T, read_y(part).sub_(intercept))
    sd = (gram.diagonal() / n).sqrt()
    constant = sd == 0
    scale = sd.masked_fill(constant, 1.)
    gram = gram / scale[:, None] / scale[None, :]
    rhs = rhs / scale[:, None]
    weights = [torch.cholesky_solve(rhs, torch.linalg.cholesky(gram + n * alpha * torch.eye(
        width, dtype=torch.float64, device=device))) for alpha in ALPHAS]
    return dict(origin=origin, centered_mean=offset, scale=scale, constant=constant,
                intercept=intercept, weights=torch.stack(weights))


def bases(moment, rank=RANK):
    _, axes = torch.linalg.eigh(moment.cpu())
    leading = axes[:, -rank:].flip(-1).contiguous()
    rng = torch.Generator(device='cpu').manual_seed(RANDOM_SEED)
    random = torch.linalg.qr(torch.randn((len(moment), rank), generator=rng, dtype=torch.float64)).Q
    return {'rank32': leading.to(moment.device), 'random32': random.to(moment.device)}


def components(raw, mass, dim):
    a, actual, z, cost = raw.split((dim, dim, 2 * dim, 2), dim=-1)
    z = z.unflatten(-1, (2, dim)) * mass.unsqueeze(-1)
    return a, actual, z, (cost * mass.square()).clamp_min(0.)


def direction_terms(policy, predicted, projections, exact=None):
    a, actual, z, _ = predicted
    if policy == 'actual_vector_RX':
        a = actual
    if policy in ('supplied_A', 'exact_vector'):
        a = exact[:, 0]
    if policy in ('supplied_Z', 'exact_vector'):
        z = exact[:, 2:]
    if policy in projections:
        basis = projections[policy]
        a, z = a @ basis, z @ basis
    return a, z, dot(a, z)


def gains(policy, predicted, projections, exact=None):
    return f.advantages(direction_terms(policy, predicted, projections, exact)[2] - predicted[-1])


class Predictability:
    """Streaming TEST cosine and R² about the per-coordinate TEST mean."""

    def __init__(self):
        self.n = 0
        self.total = self.square = self.error = self.cosine = 0.

    def add(self, estimate, target):
        self.n += len(target)
        self.total = self.total + target.sum(0)
        self.square += float(target.square().sum())
        self.error += float((estimate - target).square().sum())
        self.cosine += float(F.cosine_similarity(estimate, target, dim=-1).sum())

    def result(self):
        variance = self.square - float(self.total.square().sum()) / self.n
        return dict(n=self.n, cosine=self.cosine / self.n, r2=1 - self.error / variance if variance > 0 else None)


def evaluate(read, vectors, rank_ce, mass, kl, device, f07):
    width = f.R_WIDTH + DIM
    started = perf_counter()
    moment = torch.zeros((DIM, DIM), dtype=torch.float64, device=device)

    def read_vectors(part):
        return torch.as_tensor(vectors[part], device=device, dtype=torch.float64).flatten(0, 1)

    def labels(part):
        data = read_vectors(part)
        w = torch.as_tensor(mass[part], device=device).flatten(0, 1)
        c = torch.as_tensor(kl[part], device=device).flatten(0, 1)
        z = (data[:, 2:] / w.unsqueeze(-1)).flatten(1)
        return torch.cat((data[:, 0], data[:, 1], z, c / w.square()), dim=-1)

    for part in route.parts(SPLITS['fit']):
        a = read_vectors(part)[:, 0].contiguous()
        moment.addmm_(a.T, a)
    projections = bases(moment)
    bank = fit_ridge(read, labels, SPLITS['fit'], device)
    torch.cuda.synchronize(device)
    fitted = perf_counter()
    totals = bank['weights'].new_zeros(len(LEARNED), len(ALPHAS))
    tune = SPLITS['tune']
    for part in route.parts(tune):
        w = torch.as_tensor(mass[part], device=device).flatten(0, 1)
        predicted = components(d.predicted_heads(read, bank, part), w, DIM)
        exact = read_vectors(part)
        ce = torch.as_tensor(rank_ce[part], dtype=torch.float64, device=device).flatten(0, 1)
        for i, policy in enumerate(LEARNED):
            advantage = gains(policy, predicted, projections, exact if policy in SUPPLIED else None)
            action = f.choose(advantage, SIZE)
            totals[i] += ce.expand(len(ALPHAS), -1, -1).gather(-1, action.unsqueeze(-1)).sum((1, 2))
    nll = totals.cpu().numpy() / rank_ce[tune, ..., 0].size
    selected = dict(zip(LEARNED, nll.argmin(axis=1), strict=True))
    tuned = perf_counter()
    test = SPLITS['test']
    shape = rank_ce[test].shape[:2]
    actions = {policy: np.empty(shape, dtype=np.uint8) for policy in LEARNED}
    scores = np.empty((*shape, SIZE), dtype=np.float64)
    metrics = {p: {key: Predictability() for key in ('A', 'Z', 'H')} for p in LEARNED}
    old_alpha, old_fit, old_h, old_actions = f07
    max_exact_delta = 0.
    matched_actions = 0
    for part in route.parts(test):
        local = local_part(part, test)
        w = torch.as_tensor(mass[part], device=device).flatten(0, 1)
        predictions = components(d.predicted_heads(read, bank, part), w, DIM)
        exact = read_vectors(part)
        exact_z = exact[:, 2:]
        for policy, alpha in selected.items():
            predicted = tuple(value[alpha] for value in predictions)
            a, z, h = direction_terms(policy, predicted, projections, exact if policy in SUPPLIED else None)
            advantage = f.advantages(h - predicted[-1])
            actions[policy][local] = f.choose(advantage, SIZE).reshape(-1, shape[1]).cpu().numpy()
            if policy == 'vector_RX':
                scores[local] = advantage.reshape(-1, shape[1], SIZE).cpu().numpy()
            target_a = exact[:, int(policy == 'actual_vector_RX')]
            if policy in projections:
                basis = projections[policy]
                a, z = a @ basis.T, z @ basis.T
            for key, estimate, target in (('A', a, target_a), ('Z', z, exact_z), ('H', h, dot(target_a, exact_z))):
                metrics[policy][key].add(estimate.flatten(0, -2), target.flatten(0, -2))
        # Compare the exact-direction scores at F07's alpha, independently of F08 selection.
        _, _, old_cost = d.batch_components(d.predicted_heads(read, old_fit, part)[0], w, 'split')
        scalar_h = torch.as_tensor(old_h[local], device=device).flatten(0, 1)
        old_scores = f.advantages(scalar_h - old_cost)
        archived = torch.as_tensor(old_actions[local], device=device, dtype=torch.long).reshape(-1, 1)
        assert float((old_scores.amax(-1, keepdim=True) - old_scores.gather(-1, archived)).max()) <= 1e-10
        new_scores = f.advantages(dot(exact[:, 0], exact_z) - predictions[-1][old_alpha])
        error = float((new_scores - old_scores).abs().max())
        assert error <= ATOL, ('F07 exact_H score audit', part, error)
        max_exact_delta = max(max_exact_delta, error)
        matched_actions += int((new_scores.argmax(-1) == archived.squeeze(-1)).sum())
    actions['vector_RX_displaced'] = f.displace(actions['vector_RX'])
    diagnostics = []
    for policy in LEARNED:
        dim = projections[policy].shape[1] if policy in projections else DIM
        mac = width * (3 * dim + 2) + 2 * dim if policy in DEPLOY else None
        for term, metric in metrics[policy].items():
            diagnostics.append(dict(policy=policy, term=term, switched=int(np.count_nonzero(actions[policy])),
                                    dimension=dim, readout_mac_per_position=mac, **metric.result()))
    tuning = [dict(policy=policy, alpha=alpha, selected=j == selected[policy], tune_nll=float(nll[i, j]))
              for i, policy in enumerate(LEARNED) for j, alpha in enumerate(ALPHAS)]
    coefficients = {key: value.cpu().numpy() for key, value in bank.items()}
    coefficients.update({key + '_basis': value.cpu().numpy() for key, value in projections.items()})
    coefficients.update(alphas=ALPHAS, policies=LEARNED, alpha_index=list(selected.values()))
    timing = dict(fit_seconds=fitted - started, tune_seconds=tuned - fitted, test_seconds=perf_counter() - tuned,
                  f07_exact_h_alpha_index=old_alpha, f07_exact_h_max_abs_score_delta=max_exact_delta,
                  f07_exact_h_same_alpha_action_matches=matched_actions, test_positions=int(np.prod(shape)))
    return actions, scores, coefficients, tuning, diagnostics, timing


def open_direction(u, tag, tags, teacher_binding):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    sha, manifest = u.sha(path), u.read(path)
    assert manifest['kind'] == 'v5_ffn_direction'
    u.check_files(root, manifest['files'])
    settings = manifest['settings']
    assert u.read(root / 'settings.json') == settings
    assert manifest['baseline'] == settings['baseline'] == teacher_binding
    assert settings['scope'] == 'anchor' and set(settings['runs']) == manifest['sources'].keys() == set(tags)
    assert settings['policies'] == list(d.POLICIES) and settings['rank_pairs'] == [list(pair) for pair in d.PAIRS]
    assert settings['split_ranges'] == {key: list(span) for key, span in capture.SPLITS.items()}
    assert settings['alphas'] == list(ALPHAS) and settings['mass_floor'] == d.MASS_FLOOR
    assert manifest['files']['access.json'] == manifest['access_sha256']
    for name, digest in manifest['code'].items():
        assert manifest['files']['src/' + Path(name).name] == digest
    assert u.sha(path) == sha
    return root, manifest, dict(path=str(path), sha256=sha)


def aligned_direction(root, manifest, tag, coords, ce, ranks, mass, original, device):
    def member(name):
        relative = f'{tag}/{name}.npz'
        assert manifest['settings']['arrays'][relative] == manifest['files'][relative]
        return np.load(route.report.member(root, manifest, relative), allow_pickle=False)

    with member('test_actions') as archive:
        for key, value in dict(**coords, policies=d.POLICIES, rank_ce=ce, ranks=ranks, mass=mass,
                               donor=np.roll(np.arange(len(ce)), 1)).items():
            np.testing.assert_array_equal(archive[key], value, err_msg=f'{tag}/{key}')
        actions = archive['actions']
        assert actions.dtype == np.uint8 and actions.shape == (len(d.POLICIES), *ce.shape[:2])
        assert (actions < SIZE).all()
        chosen = {policy: actions[d.POLICIES.index(policy)] for policy in ARCHIVED}
        for policy in ('native', 'oracle', 'peer_RX', 'peer_direct'):
            np.testing.assert_array_equal(chosen[policy], original[policy], err_msg=f'{tag}/{policy}')
        split_gain = archive['predicted_H'] - archive['predicted_C']
        np.testing.assert_array_equal(chosen['split_RX'], np.concatenate((np.zeros_like(split_gain[..., :1]), split_gain), -1).argmax(-1))
    with member('ridge_coefficients') as archive:
        np.testing.assert_array_equal(archive['alphas'], ALPHAS)
        alpha = int(archive['exact_H/alpha_index'])
        assert 0 <= alpha < len(ALPHAS)
        fit = {key: torch.as_tensor(archive[f'split_RX/{key}'], device=device)
               for key in ('weights', 'intercept', 'origin', 'centered_mean', 'scale', 'constant')}
        fit['weights'] = fit['weights'][alpha:alpha + 1]
    return chosen, alpha, fit


def summary_rows(label, sums, loads, counts, models):
    totals, chosen = sums.sum(axis=1), loads.sum(axis=1)
    for i, policy in enumerate(POLICIES):
        for b, bucket in enumerate(nr.BUCKETS):
            n = int(counts[:, b].sum())
            denom = models * n
            loss, switched, harmful, beneficial, harm, win = totals[i, b]
            yield dict(**label, scope='anchor', policy=policy, bucket=bucket, n=n, n_models=models,
                       model_token_count=denom, nondeployable=policy in DIAGNOSTIC, nll_sum=float(loss),
                       nll=float(loss / denom) if denom else None,
                       delta_vs_native=float((loss - totals[0, b, 0]) / denom) if denom else None,
                       switched=int(switched), switch_fraction=float(switched / denom) if denom else None,
                       harmful=int(harmful), beneficial=int(beneficial), harm_total=float(harm), win_total=float(win),
                       **{f'chosen_{j}': int(value) for j, value in enumerate(chosen[i, b])})


def paired_rows(sums, counts):
    pairs = dict.fromkeys([*((p, 'native') for p in POLICIES if p != 'native'),
                           *(('vector_RX', p) for p in POLICIES if p != 'vector_RX')])
    pending = iter(pairs)
    while batch := list(islice(pending, 16)):
        delta = np.stack([sums[:, POLICIES.index(p), ..., 0] - sums[:, POLICIES.index(r), ..., 0] for p, r in batch], axis=2)
        labels = (dict(scope='anchor', reference_scope='anchor', policy=p, reference=r, bucket=b)
                  for p, r in batch for b in nr.BUCKETS)
        stats = nr.bootstrap(delta, counts, seed=f.SEED, draws=f.DRAWS)
        yield from (dict(**label, **stat) for label, stat in zip(labels, stats, strict=True))


def run(name, tags, teacher_tag, baseline):
    import engine
    import probe_capture
    import universal as u

    names = (name, teacher_tag, baseline, *tags)
    assert len(tags) == 4 and set(tags) == set(d.anchor.TAGS)
    assert len(set(names)) == len(names) and all(tag.isidentifier() and tag != 'pooled' for tag in names)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = o.snapshot_sources(u, out)
    extra = (d, d.anchor, teacher, teacher.allocation, f)
    for path in (Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in extra), u.REPO / 'tools/check_assets.py'):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    teacher_root, teacher_manifest, teacher_binding = d.open_baseline(u, teacher_tag, tags)
    baseline_root, prior, baseline_binding = open_direction(u, baseline, tags, teacher_binding)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    assert o.BATCH == capture.BATCH == route.BATCH == 16
    checked, opened, arms, sources = {}, {}, {}, {}
    captures, fingerprints, lms = set(), set(), set()
    for tag in tags:
        source, arrays, rank_ce, identity = f.open_run(u, tag, checked)
        teacher.allocation.check_splits(source)
        assert prior['sources'][tag] == teacher_manifest['sources'][tag] == identity
        assert prior['settings']['split_hashes'] == source['split_hashes']
        provenance = source['provenance']
        capture_name = Path(provenance['path']).parent.name
        fingerprint, lm = (provenance['source'][key] for key in ('fingerprint', 'lm'))
        assert capture_name not in captures and fingerprint not in fingerprints and lm not in lms
        captures.add(capture_name)
        fingerprints.add(fingerprint)
        lms.add(lm)
        pools, vocab = o.verified_pools(u, source, checked)
        docs = source['docs']
        if not opened:
            reference = docs
        else:
            for key, value in reference.items():
                assert docs[key].dtype == value.dtype
                np.testing.assert_array_equal(docs[key], value, err_msg=f'{tag}/{key}')
        base = probe_capture.load_model(provenance['model'])
        assert engine.fingerprint(base) == fingerprint
        assert (base.dim, base.span, base.vocab) == (DIM, capture.nt.data.SPAN, vocab)
        arms[tag] = o.frozen_arm(base)
        sources[tag] = identity
        opened[tag] = source, arrays, rank_ce, pools, dict(run=tag, capture=capture_name, lm=lm)
    assert captures == set(o.CAPTURES) and prior['upstream'] == teacher_manifest['upstream'] == checked
    assert all(engine.fingerprint(arms[tag].model) == sources[tag]['source']['source']['fingerprint'] for tag in tags)

    test = SPLITS['test']
    assert test.stop - test.start == 512
    masks = {key: reference[key][test] for key in nr.BUCKETS}
    counts = np.stack([mask.sum(-1) for mask in masks.values()], axis=-1)
    results, loads_by_model, summaries, tuning, diagnostics, timing = [], [], [], [], [], {}
    for tag, (source, arrays, rank_ce, pools, label) in opened.items():
        losses, original = d.load_teacher(teacher_root, teacher_manifest, tag, source, rank_ce, sources[tag])
        mass = d.runner_up_mass(arrays['feature_current'], arrays['ranks'])
        ce = rank_ce[..., :SIZE]
        coords = dict(line=reference['line'][test], index=reference['index'][test], rank_pairs=d.PAIRS)
        old, alpha, bank = aligned_direction(baseline_root, prior, tag, coords, ce[test], arrays['ranks'][test],
                                             mass[test], original, device)
        kl = np.empty((*ce.shape[:2], 2), dtype=np.float64)
        for split, span in SPLITS.items():
            _, h, kl[span] = d.components(losses[split]['peer'], losses[split]['self'])
            if split == 'test':
                old_h = h
        vectors, clocks = capture_student(arms, tag, pools, source, arrays, rank_ce, losses, device)

        def read(part):
            return f.features(source, arrays, 'RX', part, device)

        actions, scores, coefficients, tune, predictability, fit_time = evaluate(
            read, vectors, ce, mass, kl, device, (alpha, bank, old_h, old['exact_H']))
        timing[tag] = dict(capture=clocks, **fit_time)
        choices = np.stack([(old | actions)[policy] for policy in POLICIES])
        assert choices.dtype == np.uint8 and choices.shape == (len(POLICIES), *ce[test].shape[:2])
        assert (choices < SIZE).all()
        sums, loads = f.document_results(ce[test], choices, masks)
        assert not loads[..., SIZE:].any()
        loads = loads[..., :SIZE]
        np.testing.assert_array_equal(loads.sum(-1), np.broadcast_to(counts, loads.shape[:-1]))
        results.append(sums)
        loads_by_model.append(loads)
        summaries.extend(summary_rows(label, sums, loads, counts, 1))
        tuning.extend(dict(**label, **row) for row in tune)
        diagnostics.extend(dict(**label, **row) for row in predictability)
        dest = out / tag
        dest.mkdir()
        np.savez_compressed(dest / 'test_actions.npz', **coords, policies=POLICIES, actions=choices,
                            rank_ce=ce[test], ranks=arrays['ranks'][test], vector_RX_scores=scores,
                            donor=np.roll(np.arange(len(choices[0])), 1))
        np.savez_compressed(dest / 'document_sums.npz', **coords, policies=POLICIES, buckets=nr.BUCKETS,
                            measures=f.MEASURES, counts=counts, sums=sums, loads=loads)
        np.savez_compressed(dest / 'ridge_coefficients.npz', **coefficients)
        del vectors, losses
        print(f'{tag} complete', flush=True)

    for tag, arm in arms.items():
        assert engine.fingerprint(arm.model) == sources[tag]['source']['source']['fingerprint']
        assert all(p.grad is None for p in arm.parameters())
    sums = np.stack(results)
    pooled = summary_rows(dict(run='pooled', capture='pooled', lm='pooled'), sums.sum(0),
                          np.stack(loads_by_model).sum(0), counts, len(tags))
    for filename, rows in (('model_summary', summaries), ('pooled', list(pooled)), ('tune', tuning),
                           ('predictability', diagnostics), ('paired', list(paired_rows(sums, counts)))):
        nr.write_csv(out / f'{filename}.csv', rows)
    inputs = [teacher_binding, baseline_binding, teacher_manifest['baseline']]
    for identity in sources.values():
        inputs.extend((identity, identity['source'], identity['source']['source']))
    for binding in inputs:
        path = Path(binding['path'])
        assert u.sha(path) == binding['sha256']
        u.check_files(path.parent, u.read(path)['files'])
        assert u.sha(path) == binding['sha256']
    nr.verify_upstream(u, checked, {})
    assert u.sha(receipt) == access
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    arrays = {path.relative_to(out).as_posix(): u.sha(path) for path in sorted(out.glob('*/*.npz'))}
    settings = dict(command=[sys.executable, *sys.argv], runs=tags, scope='anchor', rank_pairs=d.PAIRS,
                    split_ranges=capture.SPLITS, split_hashes=prior['settings']['split_hashes'], timing=timing,
                    arrays=arrays, policies=POLICIES, archived_policies=ARCHIVED, diagnostic_policies=DIAGNOSTIC,
                    alphas=ALPHAS, identity_atol=ATOL, mass_floor=d.MASS_FLOOR, random_seed=RANDOM_SEED,
                    target_columns=['A', 'Atrue', 'Z0/w', 'Z1/w', 'C0/w^2', 'C1/w^2'],
                    fit='One multi-output FIT ridge bank with FIT-standardized RX, an unpenalized intercept and N*alpha.',
                    selection='First alpha minimizing realized TUNE NLL per policy. Frozen TEST decisions use zero native gain.',
                    projection='Leading FIT uncentered peer A axes or seeded Gaussian QR. Both operands use the same basis.',
                    predictability='Mean TEST cosine and pooled coordinate R squared about the per-coordinate TEST mean. Compressed vectors are lifted for comparison to full targets.',
                    mac='Deployment estimates fold a basis into each affine vector head. Count three vector readouts, two scalar cost readouts and two dot products. Exclude RX extraction and scalar scaling.',
                    bootstrap=dict(seed=f.SEED, draws=f.DRAWS, unit='paired document with fixed models'),
                    device=str(device), gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                    torch=str(torch.__version__), numpy=np.__version__, deterministic=True, tf32=False,
                    capture_dtype='float32', fit_dtype='float64', cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_ffn_vectors', sources=sources, upstream=checked, teacher=teacher_binding,
                     baseline=baseline_binding, code=code, access_sha256=access, settings=settings))
    sealed = u.read(out / 'manifest.json')['files']
    assert all(sealed[key] == value for key, value in arrays.items())
    u.check_files(out, sealed)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--teacher', required=True)
    parser.add_argument('--baseline', required=True)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.teacher, args.baseline)


if __name__ == '__main__':
    main()
