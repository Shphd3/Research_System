"""Fit cue-to-cue credit transfer and score it on disjoint synthetic worlds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from math import expm1, log
import multiprocessing as mp
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import qk_credit as credit
import qk_cue_cache as cue_cache


s, base, data, qr = credit.s, credit.base, credit.data, credit.qr
PAIRS, ROUTES, WIDTH = credit.PAIR_COUNT, credit.ROUTES, credit.WIDTH
CONDITIONS, MARKS = cue_cache.CONDITIONS, s.MARKS
FIT_MARKS = (16, 32, 64, 128)
FIT_INDICES = [MARKS.index(mark) for mark in FIT_MARKS]
SEED, UPDATES, BATCH_SIZE, LR = 121856, 360, 64, .055
TRACE_STEPS = (0, 30, 90, 180, 360)
QUERIES = 16
PANELS = (('taught', 0), ('taught', 1), ('witness', 0), ('witness', 1),
          ('test', 0), ('test', 1), ('stable', 0), ('old_tail', 1), ('old_tail', 2), ('old_tail', 3))
FIXED_ARMS = ('capped', 'prior_only', 'local', 'uncapped', 'no_old_role', 'role_only',
              'shuffled', 'functional', 'unit_vote', 'nearest', 'rare_neighbor', 'two_vote', 'vote_agree')
FITTED_ARMS = ('learned', 'learned_no_hidden', 'learned_no_role')
ARMS = (*FIXED_ARMS, 'rare_prior', 'frequency', *FITTED_ARMS, 'learned_permuted')
PARAMETERS = ('a', 'b0', 'bh', 'bp', 'bhp', 'delta', 'temperature')
RAW_PARAMETERS = ('u', 'b0', 'bh', 'bp', 'bhp', 'delta', 'v')
CACHE_KIND, FIT_KIND, EVAL_KIND = 'v5_qk_cue_cache', 'v5_qk_cue_router_fit', 'v5_qk_cue_router_eval'
C, M, L = len(CONDITIONS), len(MARKS), len(PANELS)
SUPPORT_SHAPES = dict(pi=(PAIRS, ROUTES), hidden=(PAIRS, WIDTH), count=(M, PAIRS), total=(C, M, PAIRS, ROUTES))
FIT_SHAPES = dict(**SUPPORT_SHAPES, query_ids=(L, QUERIES), query_logp=(C, L, QUERIES, ROUTES))
SCORE_SHAPES = dict(**SUPPORT_SHAPES, shuffled_hidden=(PAIRS, WIDTH), function=(PAIRS, WIDTH))
OUTCOME_SHAPES = dict(correct=(C, L, PAIRS, ROUTES), nll_sum=(C, L, PAIRS, ROUTES), eval_n=(L, PAIRS))


def read_fields(archive, shapes):
    fields = {key: archive[key] for key in shapes}
    assert all(fields[key].shape == shape for key, shape in shapes.items())
    return fields


def effective(raw):
    u, b0, bh, bp, bhp, delta, v = raw.unbind()
    return torch.stack((F.softplus(u), b0, bh, bp, bhp, delta, F.softplus(v)))


def learned_scores(prior, local, hidden, role, exposure, means, eligible, parameters, arm):
    a, b0, bh, bp, bhp, delta, _ = parameters.unbind()
    if arm == 'learned_no_hidden':
        hidden = torch.zeros_like(hidden)
    if arm == 'learned_no_role':
        role = torch.zeros_like(role)
    weight = F.softplus(b0 + bh * hidden + bp * role + bhp * hidden * role)
    weight = (weight * exposure.pow(delta)).masked_fill(~eligible, 0.)
    return a * prior + local + weight @ means


class FitBatches:
    """Index the four fit marks and cache two static pairwise similarities per world."""

    def __init__(self, fields):
        def stack(key):
            return torch.from_numpy(np.stack([world[key] for world in fields]))

        self.pi = stack('pi').double()
        hidden = stack('hidden').double()
        self.hidden = hidden @ hidden.transpose(-1, -2)
        self.role = self.pi @ self.pi.transpose(-1, -2)
        self.count = stack('count')
        self.total = stack('total').double()
        self.query = stack('query_ids').long().flatten(1)
        self.logp = stack('query_logp').double().flatten(2, 3)

        observed = [[torch.nonzero(count, as_tuple=True)[0] for count in world] for world in self.count]
        self.columns = max(len(ids) for world in observed for ids in world)
        self.sources = torch.zeros((*self.count.shape[:2], self.columns), dtype=torch.long)
        self.valid = torch.zeros_like(self.sources, dtype=torch.bool)
        for w, world in enumerate(observed):
            for mark, ids in enumerate(world):
                self.sources[w, mark, :len(ids)] = ids
                self.valid[w, mark, :len(ids)] = True

    def sample(self, generator, batch_size):
        w = torch.randint(len(self.pi), (batch_size,), generator=generator)
        condition = torch.randint(C, (batch_size,), generator=generator)
        mark = torch.randint(len(FIT_MARKS), (batch_size,), generator=generator)
        queries = self.query[w]
        sources = self.sources[w, mark]
        valid = self.valid[w, mark]
        exposure = self.count[w[:, None], mark[:, None], sources].masked_fill(~valid, 1).double()
        totals = self.total[w, condition, mark]
        rows = torch.arange(batch_size)[:, None]
        means = totals[rows, sources] / exposure[..., None]
        similarity_index = w[:, None, None], queries[..., None], sources[:, None, :]
        eligible = valid[:, None, :] & queries[..., None].ne(sources[:, None, :])
        features = (self.pi[w[:, None], queries], totals[rows, queries], self.hidden[similarity_index],
                    self.role[similarity_index], exposure[:, None, :], means, eligible)
        return features, self.logp[w, condition]


def query_loss(raw, arm, batch):
    features, logp = batch
    parameters = effective(raw)
    scores = learned_scores(*features, parameters, arm)
    return -(F.log_softmax(parameters[-1] * scores, dim=-1) + logp).logsumexp(-1).mean()


def fit_arm(batches, arm, updates=UPDATES, trace_steps=TRACE_STEPS, batch_size=BATCH_SIZE):
    generator = torch.Generator(device='cpu').manual_seed(SEED)
    raw = torch.nn.Parameter(torch.tensor([log(expm1(.5)), -2., 0., 0., 0., .5, log(expm1(6.))],
                                         dtype=torch.float64))
    adam = torch.optim.Adam([raw], lr=LR, foreach=False)
    trace = []

    @torch.no_grad()
    def checkpoint(step, batch):
        trace.append(dict(step=step, batch_nll=float(query_loss(raw, arm, batch)),
                          raw=raw.tolist(), effective=effective(raw).tolist()))

    first = batches.sample(generator, batch_size)
    checkpoint(0, first)
    for step in range(1, updates + 1):
        batch = first if step == 1 else batches.sample(generator, batch_size)
        adam.zero_grad(set_to_none=True)
        loss = query_loss(raw, arm, batch)
        loss.backward()
        adam.step()
        with torch.no_grad():
            raw[5].clamp_(-1., 1.1)
        if step in trace_steps:
            checkpoint(step, batch)
    return effective(raw.detach()).tolist(), trace


@torch.no_grad()
def route_decisions(fields, fitted):
    """Score all visible pairs using only frozen prefix geometry and current support."""
    pi = torch.from_numpy(fields['pi']).double()
    features = {key: torch.from_numpy(fields[key]).double() for key in credit.FEATURES}
    geometry = credit.Geometry(pi, features)
    h = features['hidden'] @ features['hidden'].T
    shuffled = features['shuffled_hidden'] @ features['shuffled_hidden'].T
    p = pi @ pi.T
    parameters = {arm: torch.tensor(fitted[arm], dtype=torch.float64) for arm in FITTED_ARMS}
    parameters['learned_permuted'] = parameters['learned']
    counts, totals = (torch.from_numpy(fields[key]) for key in ('count', 'total'))
    queries = torch.arange(PAIRS)[:, None]
    routes = np.empty((len(ARMS), C, M, PAIRS), dtype=np.uint8)
    for mark, count in enumerate(counts):
        observed = count.nonzero(as_tuple=True)[0]
        exposure = count[observed].double()
        eligible = queries.ne(observed)
        similarities = dict(hidden=h[:, observed], shuffled=shuffled[:, observed], role=p[:, observed])
        kernel = geometry.kernel['capped'][:, observed]
        if observed.numel():
            _, first = credit.rank_neighbors(kernel / (1 + exposure), 1)
            first = first.squeeze(-1)
            top_kernel = kernel.gather(1, first[:, None])
        state = credit.CreditState(PAIRS)
        state.count = count
        for condition, total in enumerate(totals[:, mark]):
            state.total = total.double()
            fixed = geometry.compile(state)
            local = fixed['local']
            means = state.total[observed] / exposure[:, None]
            rare_prior = local + top_kernel * means[first] if observed.numel() else local
            scores = {**fixed, 'rare_prior': rare_prior, 'frequency': local + eligible.double() @ means}
            for arm, values in parameters.items():
                similarity = similarities['shuffled' if arm == 'learned_permuted' else 'hidden']
                scores[arm] = learned_scores(pi, state.total, similarity, similarities['role'],
                                             exposure, means, eligible, values, arm)
            routes[:, condition, mark] = torch.stack([scores[arm].argmax(-1) for arm in ARMS]).numpy()
    return routes


def gather_outcomes(routes, outcomes):
    """Reduce held-table statistics after every route decision is fixed."""
    def gather(values):
        return np.stack([np.take_along_axis(values[:, None], picks[:, :, None, :, None], axis=-1)
                         .sum(axis=(-2, -1), dtype=np.float64) for picks in routes])

    return dict(correct=gather(outcomes['correct']), nll_sum=gather(outcomes['nll_sum']),
                n=outcomes['eval_n'].sum(-1))


def evaluate_cache(archive, fitted):
    start = perf_counter()
    support = read_fields(archive, SCORE_SHAPES)
    routes = route_decisions(support, fitted)
    scoring = perf_counter() - start
    start = perf_counter()
    outcomes = read_fields(archive, OUTCOME_SHAPES)
    results = gather_outcomes(routes, outcomes)
    assert (results['n'] == data.EVAL_ROWS).all()
    accounting = dict(scoring_seconds=scoring, outcome_seconds=perf_counter() - start,
                      route_decisions=routes.size, evaluation_rows=int(results['n'].sum()),
                      observed_sources_by_mark=np.count_nonzero(support['count'], axis=-1).tolist())
    return dict(routes=routes, **results), accounting


def summarize(correct, nll_sum, n, n_worlds):
    statuses = tuple(dict.fromkeys(status for _, status0, status1 in CONDITIONS for status in (status0, status1)))
    for panel_slot, (panel, group) in enumerate(PANELS):
        groups = ({status: [i for i, condition in enumerate(CONDITIONS) if condition[1 + group] == status]
                   for status in statuses} if panel in ('taught', 'witness', 'test')
                  else {'overall': list(range(C))})
        for status, indices in groups.items():
            denominator = int(n[panel_slot]) * len(indices)
            for a, arm in enumerate(ARMS):
                for m, mark in enumerate(MARKS):
                    hits = int(correct[a, indices, m, panel_slot].sum())
                    loss = float(nll_sum[a, indices, m, panel_slot].sum())
                    yield dict(arm=arm, mark=mark, panel=panel, group=group, panel_slot=panel_slot, status=status,
                               worlds=n_worlds, conditions=len(indices), correct=hits, nll_sum=loss, n=denominator,
                               accuracy=hits / denominator, nll=loss / denominator)


def manifest(folder, kind):
    raw = (folder / 'manifest.json').read_bytes()
    content = json.loads(raw)
    assert content['kind'] == kind, folder
    return content, sha256(raw).hexdigest()


def checked_member(folder, files, name):
    raw = (folder / name).read_bytes()
    assert sha256(raw).hexdigest() == files[name], (folder, name)
    return raw


def open_cache(folder):
    meta, fingerprint = manifest(folder, CACHE_KIND)
    files = meta['files']
    settings = json.loads(checked_member(folder, files, 'settings.json'))
    assert settings == meta['settings']
    assert settings['condition'] == [list(condition) for condition in CONDITIONS]
    assert settings['marks'] == list(MARKS)
    assert settings['panels'] == [list(panel) for panel in PANELS]
    audit = json.loads(checked_member(folder, files, 'world_audit.json'))
    worlds = [record['world'] for record in audit]
    assert worlds and len(worlds) == len(set(worlds))
    members = [f'w{world}.npz' for world in worlds]
    assert set(members) == {name for name in files if name.endswith('.npz')}
    binding = dict(path=str(folder / 'manifest.json'), sha256=fingerprint, worlds=worlds,
                   files={name: files[name] for name in ('settings.json', 'world_audit.json', *members)})
    return settings, binding


def load_fit_world(folder, files, world):
    raw = checked_member(folder, files, f'w{world}.npz')
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        fields = read_fields(archive, FIT_SHAPES)
    fields['count'] = fields['count'][FIT_INDICES]
    fields['total'] = fields['total'][:, FIT_INDICES]
    return fields


def evaluate_world(folder, expected, world, fitted, out):
    name = f'w{world}.npz'
    start = perf_counter()
    raw = checked_member(folder, {name: expected}, name)
    read_seconds = perf_counter() - start
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        arrays, accounting = evaluate_cache(archive, fitted)
    start = perf_counter()
    with (out / name).open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    accounting.update(world=world, input_file=name, input_sha256=expected, read_seconds=read_seconds,
                      write_seconds=perf_counter() - start)
    return {key: arrays[key] for key in ('correct', 'nll_sum', 'n')}, accounting


def open_fitted(folder, cache_axes, eval_worlds):
    meta, fingerprint = manifest(folder, FIT_KIND)
    files = meta['files']
    settings = json.loads(checked_member(folder, files, 'settings.json'))
    assert settings == meta['settings'] and settings['cache_axes'] == cache_axes
    assert settings['worlds'] == meta['inputs']['cache']['worlds']
    assert set(settings['worlds']).isdisjoint(eval_worlds), 'Fit and evaluation worlds overlap'
    assert settings['parameters'] == list(PARAMETERS) and settings['fitted_arms'] == list(FITTED_ARMS)
    assert settings['updates'] == UPDATES and settings['fit_marks'] == list(FIT_MARKS)
    fitted = json.loads(checked_member(folder, files, 'parameters.json'))
    assert fitted.keys() == set(FITTED_ARMS) and all(len(values) == len(PARAMETERS) for values in fitted.values())
    binding = dict(path=str(folder / 'manifest.json'), sha256=fingerprint, worlds=settings['worlds'],
                   files={name: files[name] for name in ('settings.json', 'parameters.json')},
                   fit_cache_sha256=meta['inputs']['cache']['sha256'])
    return fitted, binding


def fit_run(u, out, source, binding, settings):
    start = perf_counter()
    batches = FitBatches([load_fit_world(source, binding['files'], w) for w in binding['worlds']])
    prep = perf_counter() - start
    fitted, traces, timing = {}, {}, {}
    for arm in FITTED_ARMS:
        start = perf_counter()
        fitted[arm], traces[arm] = fit_arm(batches, arm)
        timing[arm] = perf_counter() - start
    settings.update(parameters=PARAMETERS, raw_parameters=RAW_PARAMETERS, fitted_arms=FITTED_ARMS,
                    fit_marks=FIT_MARKS, trace_steps=TRACE_STEPS, seed=SEED, optimizer='Adam', learning_rate=LR,
                    updates=UPDATES, batch_size=BATCH_SIZE, sampled_query_rows_per_update=BATCH_SIZE * L * QUERIES,
                    padded_source_columns=batches.columns, logical_parameters={arm: len(PARAMETERS) for arm in FITTED_ARMS},
                    active_parameters=dict(learned=7, learned_no_hidden=5, learned_no_role=5),
                    training_objective='Mean noisy-answer mixture NLL over all queries in uniformly sampled world-condition-mark triples.',
                    trace_loss='Post-update loss on the current sampled batch. Step zero uses the first update batch.')
    u.save(out / 'parameters.json', fitted)
    u.save(out / 'trace.json', traces)
    u.save(out / 'timing.json', dict(preparation_seconds=prep, fit_seconds=timing))


def eval_run(u, out, source, binding, settings, fitted, workers):
    worlds = binding['worlds']
    shape = (len(ARMS), C, M, L)
    correct, nll_sum = np.zeros(shape), np.zeros(shape)
    n = np.zeros(L, dtype=np.int64)
    start = perf_counter()
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(workers, len(worlds)), mp_context=mp.get_context('spawn'), initializer=qr.cpu_setup) as pool:
        jobs = [pool.submit(evaluate_world, source, binding['files'][f'w{world}.npz'], world, fitted, out)
                for world in worlds]
        for completed, (world, job) in enumerate(zip(worlds, jobs, strict=True), 1):
            arrays, accounting = job.result()
            assert accounting['world'] == world
            correct += arrays['correct']
            nll_sum += arrays['nll_sum']
            n += arrays['n']
            elapsed = perf_counter() - start
            progress.write(json.dumps(dict(**accounting, completed=completed, elapsed_seconds=elapsed,
                                           worlds_per_second=completed / elapsed)) + '\n')
    credit.profile.report.write_csv(out / 'summary.csv', list(summarize(correct, nll_sum, n, len(worlds))))
    settings.update(arms=ARMS, panels=PANELS, condition=CONDITIONS, marks=MARKS,
                    axes=dict(correct=('arm', 'condition', 'mark', 'panel'), nll_sum=('arm', 'condition', 'mark', 'panel'),
                              routes=('arm', 'condition', 'mark', 'pair'), n=('panel',)),
                    shapes=dict(correct=shape, nll_sum=shape, routes=(len(ARMS), C, M, PAIRS), n=(L,)),
                    route_dtype='uint8', tie_rule='First route or source in ascending ID order.',
                    aggregation='Every world-condition cell has the same panel size. Group statuses pool both action arrangements. Stable and old-tail slots pool every condition.',
                    metrics='Clean correct count and expected NLL under the original redraw distribution.',
                    rare_prior='Add K times the mean of the source ranked first by K/(1+n) to the local baseline. K is positive hidden cosine times prior overlap with zero diagonal.',
                    frequency='Add all off-diagonal observed cue means to the local baseline.',
                    learned_permuted='Use final full-fit parameters with shuffled hidden cosine.',
                    parameter_checkpoint=UPDATES)
    u.save(out / 'timing.json', dict(evaluation_seconds=perf_counter() - start))


def run(args):
    import universal as u
    import util

    names = (args.name, args.source) if args.mode == 'fit' else (args.name, args.source, args.fitted)
    assert all(name.isidentifier() for name in names) and len(names) == len(set(names))
    qr.cpu_setup()
    analysis = u.ROOT / 'analysis'
    out, source = analysis / args.name, analysis / args.source
    source_settings, cache = open_cache(source)
    axes = {key: source_settings[key] for key in ('condition', 'marks', 'panels')}
    inputs = dict(cache=cache)
    if args.mode == 'eval':
        assert args.workers > 0
        fitted_folder = analysis / args.fitted
        fitted, inputs['fitted'] = open_fitted(fitted_folder, axes, cache['worlds'])
    out.mkdir(exist_ok=False)
    profile, st = credit.profile, base.st
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = base.sc.copy_sources(out, u, (sys.modules[__name__], cue_cache, credit, s, profile, base,
                                                  profile.ar, profile.agg, base.dose, st, qr, profile.report,
                                                  data, st.core, st.gain, st.latent, st.prior, prefix, prefix.learn,
                                                  sys.modules[st.TopKSAE.__module__], u, util))
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], worlds=cache['worlds'], cache_axes=axes,
                    device='cpu', threads_per_worker=1, torch=str(torch.__version__), numpy=np.__version__,
                    python=sys.version.split()[0])
    if args.mode == 'fit':
        fit_run(u, out, source, cache, settings)
        kind = FIT_KIND
    else:
        eval_run(u, out, source, cache, settings, fitted, args.workers)
        kind = EVAL_KIND
        assert u.sha(fitted_folder / 'manifest.json') == inputs['fitted']['sha256']
    assert u.sha(source / 'manifest.json') == cache['sha256']
    u.save(out / 'inputs.json', inputs)
    u.save(out / 'settings.json', settings)
    base.sc.verify_sources(out, u, paths, hashes)
    u.seal(out, dict(kind=kind, settings=settings, inputs=inputs, sources=hashes))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('fit', 'eval'):
        sub = modes.add_parser(mode)
        sub.add_argument('name')
        sub.add_argument('--source', required=True)
        if mode == 'eval':
            sub.add_argument('--fitted', required=True)
            sub.add_argument('--workers', type=int, default=2)
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
