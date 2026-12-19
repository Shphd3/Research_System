"""Route frozen QK experts using capped transfer of observed-answer credit."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import qk_scope as s


profile, base, data, qr = s.profile, s.base, s.data, s.qr
WORDS, ROUTES, WIDTH = s.WORDS, s.ROUTES, s.WIDTH
PAIR_COUNT = WORDS ** 2
FEATURES = ('hidden', 'shuffled_hidden', 'function')
NEIGHBOR_CONTROLS = dict(
    unit_vote='Base plus the dense K-weighted sum of observed pair means U.',
    sqrt_count='Base plus the dense K-weighted sum of total / sqrt(1 + count).',
    nearest='Use the mean U of the highest-K neighbor.',
    nearest2='Use up to two neighbors ranked by K and average their U with normalized K weights.',
    rare_neighbor='Use the mean U of the neighbor ranked first by K / (1 + count).',
    two_vote='Base plus the unnormalized sum of K * U over up to two neighbors ranked by K.',
    nearest_hidden='Use the mean U of the highest positive hidden-cosine neighbor.',
    vote_agree='Use a one-hot route score when both highest-K neighbors agree on argmax(U).',
)
ARMS = ('capped', 'prior_only', 'local', 'uncapped', 'no_old_role', 'role_only', 'shuffled', 'functional',
        'signed', 'no_local', 'prior_025', 'prior_100', 'no_prior', 'linear_compressed', *NEIGHBOR_CONTROLS)


def pair_ids(x):
    a, b = profile.cue_ids(x)
    return a * WORDS + b


class CreditState:
    """Retain only an expert responsibility sum and exposure count per visible pair."""

    def __init__(self, pairs):
        self.total = torch.zeros(pairs, ROUTES, dtype=torch.float64)
        self.count = torch.zeros(pairs, dtype=torch.int64)

    @torch.no_grad()
    def update(self, ids, branches, observed):
        credit = base.teacher_targets(branches, observed, 'likelihood')
        self.total.index_add_(0, ids, credit.double())
        self.count.index_add_(0, ids, torch.ones_like(ids))

    def digest(self, digest):
        return digest(self.total.numpy(), self.count.numpy())


def rank_neighbors(kernel, k):
    # Observed columns are in ascending pair ID order. Stability preserves that order on ties.
    indices = kernel.argsort(dim=1, descending=True, stable=True)[:, :k]
    return kernel.gather(1, indices), indices


def nearest_one(base_score, unseen, means, weights, indices):
    return torch.where((unseen & weights[:, 0].gt(0))[:, None], means[indices[:, 0]], base_score)


class Geometry:
    """Fixed prefix features, raw gate probabilities and off-diagonal kernels."""

    @torch.no_grad()
    def __init__(self, pi, features):
        self.pi = pi.detach()
        self.features = {name: value.detach() for name, value in features.items()}
        h = self.features['hidden']
        similarity = h @ h.T
        role = self.pi @ self.pi.T
        nonnegative = similarity.clamp_min(0)
        self.kernel = dict(capped=nonnegative * role, no_old_role=nonnegative, role_only=role,
                           signed=similarity * role)
        for arm, name in (('shuffled', 'shuffled_hidden'), ('functional', 'function')):
            phi = self.features[name]
            self.kernel[arm] = (phi @ phi.T).clamp_min_(0) * role
        for matrix in self.kernel.values():
            matrix.fill_diagonal_(0)
        self.hidden_norm2 = h.square().sum(-1)

    @torch.no_grad()
    def compile(self, state):
        """Produce dense route scores once per mark without consulting held inputs."""
        observed = state.count.nonzero(as_tuple=True)[0]
        total = state.total[observed]
        capped = total / (1 + state.count[observed, None])
        transfer = {name: kernel[:, observed] @ capped for name, kernel in self.kernel.items()}
        main = transfer['capped']
        prior = .5 * self.pi
        local = state.total
        base_score = prior + local
        evidence = local + main
        h = self.features['hidden']
        linear = h @ (h[observed].T @ capped)
        # Remove each query's own capped contribution from the factorized product.
        linear[observed] -= self.hidden_norm2[observed, None] * capped
        return dict(capped=base_score + main, prior_only=prior, local=base_score,
                    uncapped=base_score + self.kernel['capped'][:, observed] @ total,
                    no_old_role=base_score + transfer['no_old_role'], role_only=base_score + transfer['role_only'],
                    shuffled=base_score + transfer['shuffled'], functional=base_score + transfer['functional'],
                    signed=base_score + transfer['signed'], no_local=prior + main,
                    prior_025=.25 * self.pi + evidence, prior_100=self.pi + evidence,
                    no_prior=torch.where(evidence.gt(0).any(-1, keepdim=True), evidence, self.pi),
                    linear_compressed=base_score + linear,
                    **self.neighbor_scores(state, observed, total, base_score))

    def neighbor_scores(self, state, observed, total, base_score):
        if observed.numel() == 0:
            return dict.fromkeys(NEIGHBOR_CONTROLS, base_score)

        counts = state.count[observed, None]
        means = total / counts
        kernel = self.kernel['capped'][:, observed]
        unseen = state.count.eq(0)
        weights, indices = rank_neighbors(kernel, 2)
        # Capped K is nonnegative and diagonal-free. A zero-ranked slot adds no vote.
        votes = means[indices]
        two_vote = base_score + (weights[..., None] * votes).sum(dim=1)
        nearest = nearest_one(base_score, unseen, means, weights, indices)

        supported = unseen & weights[:, 0].gt(0)
        nearest2 = base_score.clone()
        positive_rows = weights[supported]
        normalized = positive_rows / positive_rows.sum(dim=1, keepdim=True)
        nearest2[supported] = (normalized[..., None] * votes[supported]).sum(dim=1)

        vote_agree = base_score.clone()
        if weights.shape[1] == 2:
            first, second = votes.argmax(dim=-1).unbind(dim=1)
            agree = supported & weights[:, 1].gt(0) & first.eq(second)
            vote_agree[agree] = F.one_hot(first[agree], num_classes=ROUTES).to(base_score.dtype)

        rare = rank_neighbors(kernel / (1 + counts.T), 1)
        hidden = rank_neighbors(self.kernel['no_old_role'][:, observed], 1)
        return dict(unit_vote=base_score + kernel @ means,
                    sqrt_count=base_score + kernel @ (total / (1 + counts).to(total.dtype).sqrt()),
                    nearest=nearest, nearest2=nearest2,
                    rare_neighbor=nearest_one(base_score, unseen, means, *rare), two_vote=two_vote,
                    nearest_hidden=nearest_one(base_score, unseen, means, *hidden), vote_agree=vote_agree)

    def cached_tensors(self):
        return {'pi': self.pi, **self.features, 'hidden_norm2': self.hidden_norm2,
                **{'kernel_' + name: matrix for name, matrix in self.kernel.items()}}


@torch.no_grad()
def prepare_geometry(model, tables):
    ids = torch.arange(PAIR_COUNT)
    x = torch.zeros((PAIR_COUNT, 45), dtype=torch.long)
    base.set_cues(x.numpy(), ids.numpy())
    prior = profile.old_gate(model, *profile.cue_ids(x))
    features = {name: F.normalize(profile.features(model, tables, x, prior, name), dim=-1).double()
                for name in FEATURES}
    return prior, Geometry(prior.double().exp(), features)


@torch.no_grad()
def evaluation_cache(model, views, old_prior):
    cache = {}
    for key, words in views.items():
        x = torch.from_numpy(words)
        ids = pair_ids(x)
        prior, branches = profile.read_branches(model, x)
        _, hard, _, pick = profile.agg._read(model, x, 'hard', 'k', 'native')
        torch.testing.assert_close(prior, old_prior[ids])
        torch.testing.assert_close(pick, prior.argmax(-1), atol=0, rtol=0)
        torch.testing.assert_close(hard.argmax(-1), branches[torch.arange(len(x)), pick].argmax(-1), atol=0, rtol=0)
        cache[key] = prior, branches, None, ids, None
    return cache


class CompiledPolicy:
    """Adapt the compiled score table to qk_scope.measure."""

    def __init__(self, scores):
        self.scores = scores

    def policies(self, prior, calibrated, ids, selectors):
        for arm in ARMS:
            yield arm, self.scores[arm][ids], None, None


@torch.no_grad()
def paired_trial(model, geometry, old_prior, x, outcomes, cache, targets, identity, digest):
    states = [CreditState(len(geometry.pi)) for _ in outcomes]
    keys = [dict(identity, orientation=i) for i in range(len(states))]
    identical = torch.equal(*outcomes)
    curves, updates, compilation = [], [], []

    def checkpoint(step):
        for state, target, key in zip(states, targets, keys, strict=True):
            started = perf_counter()
            scores = geometry.compile(state)
            elapsed = perf_counter() - started
            observed_pairs = int(state.count.count_nonzero())
            compilation.append(dict(**key, update=step, observed_pairs=observed_pairs, seconds=elapsed,
                                    matrix_mac=compile_mac(len(geometry.pi), observed_pairs, geometry.features['hidden'].shape[1])))
            curves.extend(s.measure(CompiledPolicy(scores), cache, target, step, key, digest))

    checkpoint(0)
    for step, (words, *answers) in enumerate(zip(x, *outcomes, strict=True), 1):
        started = perf_counter()
        ids = pair_ids(words)
        prior, branches = profile.read_branches(model, words)
        cache_seconds = perf_counter() - started
        torch.testing.assert_close(prior, old_prior[ids])
        input_sha = digest(words.numpy())
        for y, state, key in zip(answers, states, keys, strict=True):
            started = perf_counter()
            state.update(ids, branches, y)
            update_seconds = perf_counter() - started
            assert state.count.sum().item() == step * len(words)
            updates.append(dict(**key, update=step, n=len(words), cache_seconds=cache_seconds,
                                update_seconds=update_seconds, batch_input_sha256=input_sha,
                                observed_sha256=digest(y.numpy()), state_sha256=state.digest(digest)))
        if identical:
            assert updates[-2]['state_sha256'] == updates[-1]['state_sha256']
        if step in s.MARKS:
            checkpoint(step)
    return curves, updates, compilation


def compile_mac(pairs, observed, width):
    # Six capped products, uncapped, unit_vote and sqrt_count, plus two linear products.
    dense = 9 * pairs * observed * ROUTES
    linear = width * ROUTES * (pairs + observed)
    # Upper bound for the two weighted top-two reductions across all queries.
    top_two = 2 * pairs * min(2, observed) * ROUTES
    return dense + linear + top_two


def budget(model, geometry, old_prior, history, cache):
    hard = profile.ar.forward_mac(model, 'hard', diagnostic=False)
    four = profile.ar.forward_mac(model, 'probability', diagnostic=False)
    gate = model.gate.head.weight.numel()
    pairs = len(old_prior)
    cached = dict(geometry.cached_tensors(), old_log_prior=old_prior)
    state = CreditState(pairs)
    describe = lambda value: dict(shape=list(value.shape), elements=value.numel(),
                                  dtype=str(value.dtype), bytes=value.numel() * value.element_size())
    return dict(fitted_parameters=0, state_per_orientation={'sum': describe(state.total), 'count': describe(state.count)},
                immutable_geometry={name: describe(value) for name, value in cached.items()},
                evaluation_cache_bytes=sum(value.numel() * value.element_size() for entry in cache.values()
                                           for value in entry if value is not None),
                compiled_scores_per_orientation={name: describe(state.total) for name in ARMS},
                neighbor_additional_persistent_credit_elements=0,
                neighbor_rank_matrix_max_shape=[pairs, pairs], neighbor_vote_tensor_max_shape=[pairs, 2, ROUTES],
                history_gate_mac=history['history_gate_mac'], full_cue_vocabulary_old_gate_mac=pairs * gate,
                full_cue_vocabulary_kernel_mac=pairs ** 2 * (len(FEATURES) * WIDTH + ROUTES),
                train_four_branch_mac_per_example=four, train_per_orientation_scalar_adds_per_example=ROUTES + 1,
                eval_four_branch_plus_native_check_mac_per_example=four + hard,
                uncached_one_query_mac=dict(prior_only=hard, local=hard, hidden_and_role_per_other_observed=WIDTH + 2 * ROUTES,
                                            hidden_only_per_other_observed=WIDTH + ROUTES,
                                            role_only_per_other_observed=2 * ROUTES),
                uncached_transfer_base_hard_read_mac=hard,
                compiled_one_query_hard_read_mac=hard - gate,
                compiled_lookup_elements=ROUTES, compiled_argmax_comparisons=ROUTES - 1,
                frozen_expert_elements=sum(p.numel() for p in model.state_dict().values()))


def study_world(model, training_x, panels, pairs, aliases, world, doses, digest, *, concordant, same_action):
    model.requires_grad_(False)
    fingerprint = qr.weights_hash(model)
    original, old_eval, offline = profile.make_task(training_x, panels, pairs, aliases, world)
    original_sha = digest(*(part.numpy() for part in original))
    witnesses, tests = s.witness_pairs(old_eval, offline)
    assert not np.isin(data.pair_ids(training_x.numpy()), tests).any()
    views = s.evaluation_inputs(training_x, old_eval, offline, tests)
    targets = [s.evaluation_targets(views, old_eval, offline['rules'], aliases, orientation,
                                    concordant=concordant, same_action=same_action) for orientation in range(2)]
    mask, redraw = s.noise_draw(offline)
    np.testing.assert_array_equal(np.where(mask, redraw, offline['clean']), original[1].numpy())
    zero_stream = s.remap_taught(original, offline, aliases, mask, redraw)[0] if same_action else original
    tables, history = s.selection_tables(model, training_x[:qr.JOINT], world, digest)
    old_prior, geometry = prepare_geometry(model, tables)
    cache = evaluation_cache(model, views, old_prior)
    table_sha = digest(data.table_keys(original[0].numpy()))
    audit = dict(world=world, joint_weights_sha256=fingerprint, history=history,
                 budget=budget(model, geometry, old_prior, history, cache),
                 geometry_sha256=digest(*(value.numpy() for value in geometry.cached_tensors().values())),
                 original_stream_sha256=original_sha, zero_dose_stream_sha256=digest(*(part.numpy() for part in zero_stream)),
                 historical_input_sha256=digest(training_x[:qr.JOINT].numpy()), review_tables_sha256=table_sha,
                 redraw_mask_sha256=digest(mask), redraw_values_sha256=digest(redraw), redraw_count=int(mask.sum()),
                 taught_slots=offline['slots'].tolist(), doses=[])
    audit['evaluation'] = [{f'{panel}/{group}': dict(panel=name, rule=rule, n=len(clean),
                            input_sha256=digest(views[panel, group]), table_sha256=digest(data.table_keys(views[panel, group])),
                            target_sha256=digest(clean))
                            for (panel, group), (name, rule, clean) in target.items()} for target in targets]
    rows = dict(curves=[], updates=[], mappings=[], compilation=[])
    actions = s.actual_rules(offline['rules'], same_action)
    for i, rule in enumerate(offline['rules']):
        rows['mappings'].append(dict(world=world, group=i, rule=rule, actual_rule=actions[i],
                                     taught_pair=offline['taught'][i], witness_pair=witnesses[i], test_pair=tests[i],
                                     witness_historical_count=int(offline['historical_counts'][witnesses[i]]),
                                     test_historical_count=int(offline['historical_counts'][tests[i]])))
    for dose in doses:
        x, outcomes, steps, slots = s.make_stream(original, offline, witnesses, tests, aliases, dose, mask, redraw,
                                                  concordant=concordant, same_action=same_action)
        words = x.numpy()
        assert digest(data.table_keys(words)) == table_sha
        ys = [entry[0] for entry in outcomes]
        streams = []
        for orientation, (y, clean, rules) in enumerate(outcomes):
            np.testing.assert_array_equal(y.numpy()[mask], redraw[mask])
            sha = digest(words, y.numpy())
            if dose == 0:
                assert sha == audit['zero_dose_stream_sha256']
            streams.append(dict(orientation=orientation, sha256=sha, clean_sha256=digest(clean), rule_sha256=digest(rules)))
        identity = dict(world=world, dose=dose, task='credit')
        curves, updates, compilation = paired_trial(model, geometry, old_prior, x, ys, cache, targets, identity, digest)
        slot_by_step = {int(step) + 1: row.tolist() for step, row in zip(steps, slots, strict=True)}
        for row in updates:
            step = row['update']
            row.update(witness_slots=json.dumps(slot_by_step.get(step, [])),
                       taught_slots=json.dumps(offline['slots'][step - 1].tolist()),
                       redraw_slots=json.dumps(np.flatnonzero(mask[step - 1]).tolist()))
        rows['curves'].extend(curves)
        rows['updates'].extend(updates)
        rows['compilation'].extend(compilation)
        audit['doses'].append(dict(dose=dose, witness_steps=(steps + 1).tolist(), witness_slots=slots.tolist(),
                                   witness_redraw_counts=mask[steps[:, None], slots].sum(0).tolist(),
                                   input_sha256=digest(words), table_sha256=table_sha, streams=streams,
                                   pair_counts=np.bincount(data.pair_ids(words).ravel(), minlength=PAIR_COUNT).tolist()))
    assert digest(*(part.numpy() for part in original)) == original_sha
    assert qr.weights_hash(model) == fingerprint and all(p.grad is None for p in model.parameters())
    return rows, audit


def process_world(tag, expected, cfg, record, item, points, primary, doses, concordant, same_action):
    import universal as u

    source_tag, dataset_tag = base.ARCHIVES[tag]
    source, dataset = base.dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = base.AnalysisArchive(u, tag)
    assert (archive.sha, source.sha, dataset.sha) == expected
    model, _, training, panels, path, joint_sha = base.load_joint(archive, source, dataset, cfg, record, item, points, primary)
    with np.load(path, allow_pickle=False) as raw:
        fields = ('class_a', 'class_b', 'pair_e', 'pair_held', 'pair_perm')
        rows, audit = study_world(model, training[0], panels, {key: raw[key] for key in fields}, raw['alias_to_place'],
                                  record['world'], doses, u.digest, concordant=concordant, same_action=same_action)
    audit['joint_file_sha256'] = joint_sha
    return rows, audit, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive
    assert args.workers > 0 and len(args.worlds) == len(set(args.worlds)) and len(args.doses) == len(set(args.doses))
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, cfg, records, items, points, primary, receipt_sha = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    st = base.st
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = base.sc.copy_sources(out, u, (sys.modules[__name__], s, profile, base, profile.ar, profile.agg,
                                                  base.dose, st, qr, profile.report, data, st.core, st.gain,
                                                  st.latent, st.prior, prefix, prefix.learn,
                                                  sys.modules[st.TopKSAE.__module__], u, util))
    expected = archive.sha, source.sha, dataset.sha
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    tables, audits = defaultdict(list), []
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'), initializer=qr.cpu_setup) as pool:
        jobs = [pool.submit(process_world, args.archive, expected, cfg, records[w], items[w], points[w], primary[w],
                            args.doses, args.concordant, args.same_action) for w in args.worlds]
        for world, job in zip(args.worlds, jobs, strict=True):
            rows, audit, inputs = job.result()
            audits.append(audit)
            for name, values in rows.items():
                tables[name].extend(values)
            for role, checked in inputs.items():
                parent = upstream[role]
                assert (checked['path'], checked['sha256']) == (str(parent.path), parent.sha)
                for name, digest in checked['files'].items():
                    assert digest == parent.manifest['files'][name]
                    if role != 'analysis':
                        assert digest == archive.manifest['inputs'][role]['files'][name]
                    parent.used[name] = digest
            progress.write(json.dumps(dict(world=world, status='complete')) + '\n')
    for name, values in tables.items():
        profile.report.write_csv(out / f'{name}.csv', values)
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], arms=ARMS, updates=s.MARKS,
                    witness_steps=s.WITNESS_STEPS, data_seed_offset=profile.DATA_SEED, shuffle_offset=s.SHUFFLE_OFFSET,
                    torch=str(torch.__version__), numpy=np.__version__, device='cpu', threads_per_worker=1,
                    teacher='Uniform-prior answer posterior across all four frozen experts. Only sums and counts survive each update.',
                    score='Half an observation of raw old probabilities plus uncapped local credit plus off-diagonal transfer. '
                          'Capped transfer divides each source sum by one plus its count. The routing kernel is positive hidden cosine '
                          'times raw old probability inner product. Signed keeps negative cosine, and linear_compressed also removes the role term.',
                    fallback='No-prior uses raw old probabilities where evidence has no positive route. Hard ties select the first route.',
                    neighbor_controls=dict(arms=NEIGHBOR_CONTROLS,
                                           base='Base = .5 * raw old probabilities + local total. U = total / count for observed sources.',
                                           support='Rank strictly positive off-diagonal scores from observed sources only. '
                                                   'Sort descending and break score ties by ascending pair ID.',
                                           override='Nearest variants and vote_agree fall back to base for observed queries '
                                                    'or insufficient support. Successful overrides use only neighbor scores.'),
                    metrics='Frozen single-route prediction chosen by score argmax. Accuracy and expected NLL follow qk_profile.score. '
                            'Its prior_* diagnostics apply a softmax to supplied scores and do not enter routing.',
                    accounting='Forward matrix MACs exclude ranking, sorting, pointwise scalar work, posterior normalization and hashing. '
                               'Four training reads are shared across orientations. Compilation.csv reports the per-mark, per-orientation '
                               'matrix MAC bound including two additional dense products and both top-two weighted reductions. '
                               'The top-two bound charges up to two terms for each query in nearest2 and two_vote. Uncached transfer adds '
                               'the listed per-source costs to one hard read. Compiled deployment pays for the table refresh and one '
                               'selected expert read per query, without re-running the gate. Offline evaluation caches all four expert reads '
                               'and independently checks the old hard read.',
                    per_world_budget={str(audit['world']): audit['budget'] for audit in audits})
    for name, value in (('inputs', inputs), ('settings', settings), ('world_audit', audits)):
        u.save(out / f'{name}.json', value)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_credit', settings=settings, inputs=inputs, sources=hashes, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=base.ARCHIVES, default='q30cheap')
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--doses', type=int, choices=range(len(s.WITNESS_STEPS) + 1), nargs='+', default=s.DOSES)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--concordant', action='store_true')
    parser.add_argument('--same-action', action='store_true')
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
