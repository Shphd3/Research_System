"""Compare local and broad routing corrections with paired witness exposure."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import sqrt
import multiprocessing as mp
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import qk_profile as profile


base, data, qr = profile.base, profile.data, profile.qr
WIDTH, ROUTES, WORDS = profile.WIDTH, profile.ROUTES, profile.WORDS
MARKS = profile.MARKS
DOSES = (0, 1, 4, 16)
WITNESS_STEPS = tuple(range(9, 70, 4))
SHUFFLE_OFFSET = 121842
LR = .3
HEADS = {'hidden__blend': WIDTH, 'identity__blend': WIDTH, 'concat__blend': 2 * WIDTH}
HIDDEN, IDENTITY, CONCAT = HEADS
SELECTORS = ('hidden', 'shuffled_hidden', 'global', 'identity', 'function')


def witness_pairs(novel, offline):
    witnesses, tests = [], []
    for rule in offline['rules']:
        words, _ = novel['novel', rule]
        ids = np.unique(data.pair_ids(words))
        assert len(ids) == 4
        # The held pairs form a matching on the original 3 by 3 group. The
        # taught pair is observed, so deleting its row and column leaves one held pair.
        test, = ids[offline['held'][ids]]
        a, b = np.divmod(ids, WORDS)
        test_a, test_b = divmod(int(test), WORDS)
        witness, = ids[(a != test_a) & (b != test_b)]
        assert not offline['held'][witness] and offline['historical_counts'][witness] > 0
        assert offline['historical_counts'][test] == 0
        witnesses.append(int(witness))
        tests.append(int(test))
    all_pairs = np.asarray([*offline['taught'], *witnesses, *tests])
    assert all(np.unique(side).size == all_pairs.size for side in np.divmod(all_pairs, WORDS))
    return witnesses, tests


def noise_draw(offline):
    rng = np.random.default_rng(0)
    rng.bit_generator.state = offline['noise_state']
    shape = offline['clean'].shape
    redraw_mask = rng.random(shape) < data.NOISE
    redraw = rng.integers(data.COLORS, size=shape, dtype=np.uint8)
    np.testing.assert_array_equal(redraw_mask, offline['redrawn'])
    return redraw_mask, redraw


def evaluation_inputs(original, old_eval, offline, test_pairs):
    # Test keys identify a group for reporting only. They are never used as features.
    views = {key: words for key, (words, _) in old_eval.items() if key[0] in ('taught', 'stable', 'old_tail')}
    for rule, pair in zip(offline['rules'], test_pairs, strict=True):
        words = old_eval['novel', rule][0].copy()
        base.set_cues(words, pair)
        assert (data.pair_ids(words) == pair).all()
        views['test', rule] = words
    base.check_table_disjoint(original.numpy(), {key: (words, None) for key, words in views.items()})
    return views


def actual_rules(rules, same_action):
    return (rules[0], rules[0]) if same_action else tuple(rules)


def scope_rules(rules, orientation, concordant):
    return tuple(rule if orientation == (0 if concordant else group) else 0
                 for group, rule in enumerate(rules))


def remap_taught(original, offline, aliases, redraw_mask, redraw):
    x, y = original
    rules = offline['rule'].copy()
    rules[np.arange(data.REVIEW)[:, None], offline['slots']] = actual_rules(offline['rules'], True)
    clean = data.select_rows(x.numpy(), aliases, rules)[1]
    observed = torch.from_numpy(np.where(redraw_mask, redraw, clean)).to(y.dtype)
    return (x, observed), dict(offline, rule=rules, clean=clean)


def evaluation_targets(views, old_eval, rules, aliases, orientation, *, concordant=False, same_action=False):
    actual = actual_rules(rules, same_action)
    taught_rules = dict(zip(rules, actual, strict=True))
    test_rules = dict(zip(rules, scope_rules(actual, orientation, concordant), strict=True))
    targets = {}
    for key, words in views.items():
        panel, group_rule = key
        if panel == 'test':
            rule = test_rules[group_rule]
            panel = 'broad' if rule else 'local'
            clean = data.select_rows(words, aliases, rule)[1]
        elif same_action and panel == 'taught':
            rule = taught_rules[group_rule]
            clean = data.select_rows(words, aliases, rule)[1]
        else:
            rule = group_rule
            clean = old_eval[key][1]
        targets[key] = panel, rule, clean
    return targets


def make_stream(original, offline, witnesses, tests, aliases, dose, redraw_mask, redraw, *,
                concordant=False, same_action=False):
    if same_action:
        original, offline = remap_taught(original, offline, aliases, redraw_mask, redraw)
    x0, y0 = (part.numpy() for part in original)
    rows = np.asarray(WITNESS_STEPS[:dose], dtype=np.int64) - 1
    slots = np.asarray([np.setdiff1d(np.arange(data.BATCH), offline['slots'][row])[:2]
                        for row in rows], dtype=np.int64).reshape(dose, 2)
    where = rows[:, None], slots
    x = x0.copy()
    changed = x[where]
    assert (offline['rule'][where] == 0).all()
    assert np.isin(offline['pair'][where], offline['background']).all()
    base.set_cues(changed, np.asarray(witnesses))
    x[where] = changed
    ids = data.pair_ids(x)
    np.testing.assert_array_equal(ids[where], np.broadcast_to(witnesses, slots.shape))
    assert not np.isin(ids, tests).any()
    assert all(np.count_nonzero(ids == pair) == dose for pair in witnesses)
    taught = np.arange(data.REVIEW)[:, None], offline['slots']
    np.testing.assert_array_equal(x[taught], x0[taught])
    np.testing.assert_array_equal(ids[taught], np.broadcast_to(offline['taught'], (data.REVIEW, 2)))
    mask = np.zeros(ids.shape, dtype=bool)
    mask[where] = True
    np.testing.assert_array_equal(x[~mask], x0[~mask])
    outcomes = []
    actions = actual_rules(offline['rules'], same_action)
    for orientation in range(2):
        rules = offline['rule'].copy()
        rules[where] = scope_rules(actions, orientation, concordant)
        clean = data.select_rows(x, aliases, rules)[1]
        y = np.where(redraw_mask, redraw, clean).astype(y0.dtype)
        np.testing.assert_array_equal(y[~mask], y0[~mask])
        outcomes.append((torch.from_numpy(y), clean, rules))
    assert (outcomes[0][1][where] != outcomes[1][1][where]).all()
    if dose == 0:
        np.testing.assert_array_equal(x, x0)
        for y, clean, _ in outcomes:
            np.testing.assert_array_equal(y.numpy(), y0)
            np.testing.assert_array_equal(clean, offline['clean'])
    return torch.from_numpy(x), outcomes, rows, slots


@torch.no_grad()
def selection_tables(model, past_x, world, digest):
    counts, tables, audit = profile.history_profiles(model, past_x, world, ('hidden', 'identity', 'function'))
    rng = torch.Generator(device='cpu').manual_seed(world + SHUFFLE_OFFSET)
    orders = [torch.randperm(WORDS, generator=rng) for _ in range(2)]
    tables['shuffled_hidden'] = tuple(side[order] for side, order in zip(tables['hidden'], orders, strict=True))
    audit.update(shuffle_seed=world + SHUFFLE_OFFSET, shuffle_orders=[order.tolist() for order in orders],
                 table_order=list(tables), table_sha256=digest(counts.numpy(), *(side.numpy()
                 for pair in tables.values() for side in pair)))
    return tables, audit


@torch.no_grad()
def batch_features(model, tables, x, prior):
    raw = {name: profile.features(model, tables, x, prior, name) for name in tables}
    selector = {name: F.normalize(phi, dim=-1) for name, phi in raw.items()}
    concat = torch.cat((selector['hidden'], selector['identity']), dim=-1) / sqrt(2)
    return {HIDDEN: raw['hidden'], IDENTITY: raw['identity'], CONCAT: concat}, selector


@torch.no_grad()
def preupdate_credit(hidden, identity, branches, y):
    picks = torch.stack((hidden.argmax(-1), identity.argmax(-1)), dim=1)
    selected = branches[torch.arange(len(y))[:, None], picks]
    answers = selected.log_softmax(-1).gather(-1, y[:, None, None].expand(-1, 2, 1)).squeeze(-1)
    disagree = picks[:, 0].ne(picks[:, 1])
    credit = ((answers[:, 0] - answers[:, 1]) / 2).tanh().masked_fill(~disagree, 0.)
    return credit, disagree, picks


@torch.no_grad()
def accumulate(state, selectors, credit):
    for name, weight in state.items():
        if name == 'global':
            weight.add_(credit.sum())
        else:
            weight.add_(credit @ selectors[name])


def dispatch(hidden, identity, scope):
    use_hidden = scope.gt(0)
    return torch.where(use_hidden[:, None], hidden, identity), use_hidden


def signed_relu(hidden):
    return torch.cat((hidden.relu(), (-hidden).relu()), dim=-1)


class RoutedCredit:
    """Selector state driven by detached pre-update picks and signed credit."""

    def __init__(self, like):
        self.action = like.new_zeros(ROUTES)
        self.action_hidden = like.new_zeros((ROUTES, WIDTH))
        self.relu = like.new_zeros(2 * WIDTH)
        self.action_relu = like.new_zeros((ROUTES, 2 * WIDTH))
        self.gram = torch.eye(WIDTH, device=like.device, dtype=torch.float64)
        self.rhs = like.new_zeros(WIDTH, dtype=torch.float64)
        self.ridge = torch.zeros_like(self.rhs)

    @torch.no_grad()
    def update(self, hidden, action, credit, disagree):
        phi = signed_relu(hidden)
        self.action.index_add_(0, action, credit)
        self.action_hidden.index_add_(0, action, credit[:, None] * hidden)
        self.relu.addmv_(phi.T, credit)
        self.action_relu.index_add_(0, action, credit[:, None] * phi)
        rows = hidden[disagree].double()
        self.gram.addmm_(rows.T, rows)
        self.rhs.addmv_(rows.T, credit[disagree].double())
        started = perf_counter()
        factor = torch.linalg.cholesky(self.gram)
        self.ridge.copy_(torch.cholesky_solve(self.rhs[:, None], factor).squeeze(-1))
        return perf_counter() - started

    @torch.no_grad()
    def scores(self, hidden, action):
        phi = signed_relu(hidden)
        return dict(scope_action=self.action[action],
                    scope_action_hidden=(self.action_hidden[action] * hidden).sum(-1),
                    scope_relu=phi @ self.relu,
                    scope_action_relu=(self.action_relu[action] * phi).sum(-1),
                    scope_ridge=hidden.double() @ self.ridge)

    def digest(self, digest):
        return digest(*(value.numpy() for value in (self.action, self.action_hidden, self.relu,
                                                    self.action_relu, self.gram, self.rhs, self.ridge)))


class Learner:
    """Receives only frozen tensors for current inputs and observed answers."""

    def __init__(self, model, *, routed_credit=False):
        self.weights = {name: torch.nn.Parameter(model.A.new_zeros(ROUTES, width)) for name, width in HEADS.items()}
        self.optimizers = {name: torch.optim.Adam([weight], lr=LR, betas=profile.BETAS, eps=profile.EPS,
                                                 foreach=False) for name, weight in self.weights.items()}
        self.scope = {name: model.A.new_zeros(()) if name == 'global' else model.A.new_zeros(WIDTH)
                      for name in SELECTORS}
        self.routed = RoutedCredit(model.A) if routed_credit else None

    def scores(self, prior, calibrated, features):
        return {name: profile.gate_scores(prior, features[name], weight, name, calibrated=calibrated)
                for name, weight in self.weights.items()}

    def update(self, model, prior, calibrated, heads, selectors, branches, inputs, y):
        ce, seconds, clock, scores = {}, {}, {}, {}
        for name, weight in self.weights.items():
            started = perf_counter()
            scores[name] = profile.gate_scores(prior, heads[name], weight, name, calibrated=calibrated)
            seconds[name] = perf_counter() - started
        started = perf_counter()
        credit, disagree, picks = preupdate_credit(scores[HIDDEN], scores[IDENTITY], branches, y)
        accumulate(self.scope, selectors, credit)
        scope_seconds = perf_counter() - started
        for name, optimizer in self.optimizers.items():
            started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = profile.blended_logits(model, inputs, scores[name].log_softmax(-1))
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            seconds[name] += perf_counter() - started
            ce[name] = float(loss.detach())
            clock[name] = int(optimizer.state[self.weights[name]]['step'].item())
            assert np.isfinite(ce[name])
        return credit, disagree, picks, ce, seconds, clock, scope_seconds

    def digest(self, digest):
        return digest(*(value.detach().numpy() for value in (*self.weights.values(), *self.scope.values())))

    @torch.no_grad()
    def policies(self, prior, calibrated, heads, selectors):
        current = self.scores(prior, calibrated, heads)
        hidden, identity = current[HIDDEN], current[IDENTITY]
        for name, scores in current.items():
            yield name, scores, {HIDDEN: 1., IDENTITY: 0.}.get(name), None
        yield 'fixed_mean', (hidden + identity) / 2, None, None
        for name, weight in self.scope.items():
            scope = weight.expand(len(prior)) if name == 'global' else selectors[name] @ weight
            scores, use_hidden = dispatch(hidden, identity, scope)
            yield 'scope_' + name, scores, float(use_hidden.double().mean()), float(scope.double().mean())
        if self.routed is not None:
            for name, scope in self.routed.scores(selectors['hidden'], hidden.argmax(-1)).items():
                scores, use_hidden = dispatch(hidden, identity, scope)
                yield name, scores, float(use_hidden.double().mean()), float(scope.double().mean())


@torch.no_grad()
def evaluation_cache(model, tables, views):
    cache = {}
    for key, words in views.items():
        x = torch.from_numpy(words)
        prior, branches = profile.read_branches(model, x)
        _, hard, _, pick = profile.agg._read(model, x, 'hard', 'k', 'native')
        torch.testing.assert_close(pick, prior.argmax(-1), rtol=0, atol=0)
        torch.testing.assert_close(hard.argmax(-1), branches[torch.arange(len(x)), pick].argmax(-1), rtol=0, atol=0)
        calibrated = profile.base_prior(prior, 'blend')
        cache[key] = prior, branches, calibrated, *batch_features(model, tables, x, prior)
    return cache


@torch.no_grad()
def measure(learner, cache, targets, step, identity, digest):
    for key, (prior, branches, calibrated, heads, selectors) in cache.items():
        panel, rule, clean = targets[key]
        for arm, scores, fraction, scope in learner.policies(prior, calibrated, heads, selectors):
            pick = scores.argmax(-1)
            pred = branches[torch.arange(len(pick)), pick].argmax(-1)
            if step == 0:
                torch.testing.assert_close(pick, prior.argmax(-1), rtol=0, atol=0)
            yield dict(**identity, update=step, arm=arm, panel=panel, rule=rule, group_rule=key[1],
                       route_sha256=digest(pick.numpy()), prediction_sha256=digest(pred.numpy()),
                       hidden_selected_fraction=fraction, identity_selected_fraction=None if fraction is None else 1 - fraction,
                       scope_score=scope, **profile.score(prior, scores, branches, clean))


def budget(model):
    router = model.gate.head.weight.numel()
    hard = profile.ar.forward_mac(model, 'hard', diagnostic=False)
    branches = profile.ar.forward_mac(model, 'probability', diagnostic=False)
    blend = hard - router + ROUTES * model.K.shape[-1]
    params = {name: ROUTES * width for name, width in HEADS.items()}
    states = {'scope_' + name: 1 if name == 'global' else WIDTH for name in SELECTORS}
    added = {**params, 'fixed_mean': 2 * params[HIDDEN], **dict.fromkeys(states, 2 * params[HIDDEN])}
    infer = {name: hard + count for name, count in params.items()}
    infer.update(fixed_mean=hard + 2 * params[HIDDEN])
    infer.update({name: hard + params[HIDDEN] + (0 if name == 'scope_global' else width)
                  for name, width in states.items()})
    update_mac = sum(params.values()) + len(HEADS) * blend + (len(SELECTORS) - 1) * WIDTH
    return dict(trainable_by_policy=added, online_state_by_policy={name: states[name] if name in states else 0 for name in added},
                trained_head_parameters=sum(params.values()), online_selector_elements=sum(states.values()),
                adam_moment_elements=2 * sum(params.values()), adam_step_scalars=len(HEADS),
                frozen_model_elements=sum(value.numel() for value in model.state_dict().values()),
                paired_frozen_read_mac_per_example=branches, paired_learner_mac_per_orientation_example=update_mac,
                evaluation_cache_mac_per_example=branches + hard,
                evaluation_projection_and_selector_mac_per_example=sum(params.values()) + (len(SELECTORS) - 1) * WIDTH,
                deployment_mac_per_example=infer)


def routed_budget(model):
    dots = dict(scope_action=0, scope_action_hidden=WIDTH, scope_relu=2 * WIDTH,
                scope_action_relu=2 * WIDTH, scope_ridge=WIDTH)
    online = dict(scope_action=ROUTES, scope_action_hidden=ROUTES * WIDTH, scope_relu=2 * WIDTH,
                  scope_action_relu=2 * ROUTES * WIDTH, scope_ridge=WIDTH * WIDTH + 2 * WIDTH)
    hard = profile.ar.forward_mac(model, 'hard', diagnostic=False)
    return dict(additional_online_elements=online, additional_online_elements_total=sum(online.values()),
                ridge_state_dtype='float64', ridge_gram_shape=[WIDTH, WIDTH], ridge_solves_per_update=1,
                ridge_cholesky_and_solve_mac_estimate=WIDTH ** 3 // 6 + WIDTH * (WIDTH - 1),
                ridge_gram_and_rhs_mac_per_disagreement=WIDTH * WIDTH + WIDTH,
                credit_accumulation_mac_per_example=5 * WIDTH,
                shared_eval_extra_mac_per_example=sum(dots.values()),
                deployment_head_parameters=2 * ROUTES * WIDTH,
                deployment_selector_elements=dict(online, scope_ridge=WIDTH),
                deployment_mac_per_example={name: hard + 2 * ROUTES * WIDTH + dot for name, dot in dots.items()},
                deployment_action_argmax_comparisons_per_example=ROUTES - 1,
                accounting=('Weighted sums, Gram and RHS products, and the estimated Cholesky factorization '
                            'and two triangular substitutions are charged separately. Scalar additions, feature '
                            'construction and indexing are outside the MAC estimates. Deployment charges both '
                            'candidate projections and one hard read per policy. Action policies take an extra '
                            'argmax of the hidden projection and all policies make a sign comparison.'))


def paired_trial(model, x, outcomes, tables, cache, targets, identity, digest, *, routed_credit=False):
    learners = [Learner(model, routed_credit=routed_credit) for _ in range(2)]
    keys = [dict(identity, orientation=i) for i in range(2)]
    curves, updates = [], []
    costs = budget(model)
    n = int(x.shape[1])

    def checkpoint(step):
        points = [list(measure(learner, cache, target, step, key, digest))
                  for learner, target, key in zip(learners, targets, keys, strict=True)]
        if torch.equal(outcomes[0], outcomes[1]):
            # Scope swaps change the label semantics, so compare input-keyed predictions.
            def predictions(rows):
                return {(('test' if row['panel'] in ('broad', 'local') else row['panel']),
                         row['group_rule'], row['arm']): (row['route_sha256'], row['prediction_sha256']) for row in rows}
            assert predictions(points[0]) == predictions(points[1])
        curves.extend(points[0])
        curves.extend(points[1])

    checkpoint(0)
    identical = torch.equal(outcomes[0], outcomes[1])
    for step, (words, y0, y1) in enumerate(zip(x, *outcomes, strict=True), 1):
        started = perf_counter()
        prior, branches = profile.read_branches(model, words)
        calibrated = profile.base_prior(prior, 'blend')
        heads, selectors = batch_features(model, tables, words, prior)
        inputs = profile.blend_inputs(model, words)
        cache_seconds = perf_counter() - started
        for learner, y, key in zip(learners, (y0, y1), keys, strict=True):
            started = perf_counter()
            credit, disagree, picks, ce, seconds, clock, scope_seconds = learner.update(
                model, prior, calibrated, heads, selectors, branches, inputs, y)
            update_seconds = perf_counter() - started
            assert all(count == step for count in clock.values())
            updates.append(dict(**key, update=step, n=n, update_count=step, credit_sum=float(credit.double().sum()),
                                credit_mean=float(credit.double().mean()), credit_abs_mean=float(credit.double().abs().mean()),
                                credit_positive=int(credit.gt(0).sum()), credit_negative=int(credit.lt(0).sum()),
                                disagree_count=int(disagree.sum()), disagree_slots=json.dumps(disagree.nonzero().flatten().tolist()),
                                credit_sha256=digest(credit.numpy(), picks.numpy()),
                                state_sha256=learner.digest(digest),
                                batch_input_sha256=digest(words.numpy()), observed_sha256=digest(y.numpy()),
                                cache_seconds=cache_seconds, scope_seconds=scope_seconds, update_seconds=update_seconds,
                                total_seconds=cache_seconds + update_seconds,
                                shared_forward_mac=n * costs['paired_frozen_read_mac_per_example'],
                                learner_forward_mac=n * costs['paired_learner_mac_per_orientation_example'],
                                **{f'{name}_ce': value for name, value in ce.items()},
                                **{f'{name}_seconds': value for name, value in seconds.items()}))
            if learner.routed is not None:
                started = perf_counter()
                solve_seconds = learner.routed.update(selectors['hidden'], picks[:, 0], credit, disagree)
                updates[-1].update(routed_seconds=perf_counter() - started, ridge_solve_seconds=solve_seconds,
                                   routed_state_sha256=learner.routed.digest(digest))
        if identical:
            assert updates[-2]['credit_sha256'] == updates[-1]['credit_sha256']
            assert updates[-2]['state_sha256'] == updates[-1]['state_sha256']
            if routed_credit:
                assert updates[-2]['routed_state_sha256'] == updates[-1]['routed_state_sha256']
        if step in MARKS:
            checkpoint(step)
    return curves, updates


def process_world(tag, expected, source_cfg, record, item, points, primary, doses, *,
                  concordant=False, routed_credit=False, same_action=False):
    import universal as u

    source_tag, dataset_tag = base.ARCHIVES[tag]
    source, dataset = base.dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = base.AnalysisArchive(u, tag)
    assert (archive.sha, source.sha, dataset.sha) == expected
    model, _, training, panels, path, joint_sha = base.load_joint(
        archive, source, dataset, source_cfg, record, item, points, primary)
    model.requires_grad_(False)
    fingerprint = qr.weights_hash(model)
    world = record['world']
    with np.load(path, allow_pickle=False) as raw:
        pairs = {key: raw[key] for key in ('class_a', 'class_b', 'pair_e', 'pair_held', 'pair_perm')}
        aliases = raw['alias_to_place']
        original, old_eval, offline = profile.make_task(training[0], panels, pairs, aliases, world)
    witnesses, tests = witness_pairs(old_eval, offline)
    assert not np.isin(data.pair_ids(training[0].numpy()), tests).any()
    views = evaluation_inputs(training[0], old_eval, offline, tests)
    targets = [evaluation_targets(views, old_eval, offline['rules'], aliases, i,
                                  concordant=concordant, same_action=same_action) for i in range(2)]
    redraw_mask, redraw = noise_draw(offline)
    np.testing.assert_array_equal(np.where(redraw_mask, redraw, offline['clean']), original[1].numpy())
    tables, history = selection_tables(model, training[0][:qr.JOINT], world, u.digest)
    cache = evaluation_cache(model, tables, views)
    costs = budget(model)
    rows = dict(curves=[], updates=[], mappings=[])
    audit = dict(world=world, joint_file_sha256=joint_sha, joint_weights_sha256=fingerprint, history=history,
                 budget=costs, evaluation_cached_rows=sum(len(words) for words in views.values()),
                 original_stream_sha256=u.digest(*(part.numpy() for part in original)),
                 historical_input_sha256=u.digest(training[0][:qr.JOINT].numpy()),
                 review_tables_sha256=u.digest(data.table_keys(original[0].numpy())),
                 redraw_mask_sha256=u.digest(redraw_mask), redraw_values_sha256=u.digest(redraw),
                 redraw_count=int(redraw_mask.sum()), taught_slots=offline['slots'].tolist(), doses=[])
    if routed_credit:
        audit['routed_credit_budget'] = routed_budget(model)
    actions = actual_rules(offline['rules'], same_action)
    for i, rule in enumerate(offline['rules']):
        rows['mappings'].append(dict(world=world, group=i, rule=rule, taught_pair=offline['taught'][i],
                                    witness_pair=witnesses[i], test_pair=tests[i],
                                    witness_historical_count=int(offline['historical_counts'][witnesses[i]]),
                                    test_historical_count=int(offline['historical_counts'][tests[i]])))
        if same_action:
            rows['mappings'][-1]['actual_rule'] = actions[i]
    audit['evaluation'] = [{f'{panel}/{group}': dict(panel=name, rule=rule, n=len(clean),
                            input_sha256=u.digest(views[panel, group]),
                            table_sha256=u.digest(data.table_keys(views[panel, group])),
                            target_sha256=u.digest(clean))
                            for (panel, group), (name, rule, clean) in target.items()} for target in targets]
    initial = None
    for dose in doses:
        x, outcomes, steps, slots = make_stream(original, offline, witnesses, tests, aliases, dose,
                                                redraw_mask, redraw, concordant=concordant, same_action=same_action)
        words = x.numpy()
        table_sha = u.digest(data.table_keys(words))
        assert table_sha == audit['review_tables_sha256']
        draws = redraw_mask[steps[:, None], slots]
        identity = dict(world=world, dose=dose, task='scope')
        curves, updates = paired_trial(model, x, [outcome[0] for outcome in outcomes], tables, cache, targets,
                                       identity, u.digest, routed_credit=routed_credit)
        start = [{key: value for key, value in row.items() if key != 'dose'} for row in curves if row['update'] == 0]
        if initial is None:
            initial = start
        else:
            assert start == initial
        slot_by_step = {int(step) + 1: s.tolist() for step, s in zip(steps, slots, strict=True)}
        for row in updates:
            step = row['update']
            row.update(witness_slots=json.dumps(slot_by_step[step] if step in slot_by_step else []),
                       taught_slots=json.dumps(offline['slots'][step - 1].tolist()),
                       redraw_slots=json.dumps(np.flatnonzero(redraw_mask[step - 1]).tolist()))
        rows['curves'].extend(curves)
        rows['updates'].extend(updates)
        audit['doses'].append(dict(dose=dose, witness_steps=(steps + 1).tolist(), witness_slots=slots.tolist(),
                                   witness_redraw_counts=draws.sum(0).tolist(), input_sha256=u.digest(words),
                                   table_sha256=table_sha, pair_counts=np.bincount(data.pair_ids(words).ravel(),
                                                                                minlength=WORDS ** 2).tolist(),
                                   streams=[dict(orientation=i, sha256=u.digest(words, y.numpy()),
                                                 clean_sha256=u.digest(clean), rule_sha256=u.digest(rules))
                                            for i, (y, clean, rules) in enumerate(outcomes)]))
    assert qr.weights_hash(model) == fingerprint and all(p.grad is None for p in model.parameters())
    return rows, audit, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive
    assert len(args.worlds) == len(set(args.worlds)) and args.workers > 0
    assert len(args.doses) == len(set(args.doses))
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, cfg, records, items, points, primary, receipt_sha = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    st = base.st
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = base.sc.copy_sources(out, u, (sys.modules[__name__], profile, base, profile.ar, profile.agg,
                                                  base.dose, st, qr, profile.report, data, st.core, st.gain,
                                                  st.latent, st.prior, prefix, prefix.learn,
                                                  sys.modules[st.TopKSAE.__module__], u, util))
    expected = archive.sha, source.sha, dataset.sha
    finished = {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
            initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(process_world, args.archive, expected, cfg, records[w], items[w], points[w], primary[w],
                            args.doses, concordant=args.concordant, routed_credit=args.routed_credit,
                            same_action=args.same_action): w for w in args.worlds}
        for job in as_completed(jobs):
            world = jobs[job]
            finished[world] = job.result()
            progress.write(json.dumps(dict(world=world, status='complete')) + '\n')
    tables, audits = defaultdict(list), []
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    for world in args.worlds:
        rows, audit, inputs = finished[world]
        audits.append(audit)
        for key, values in rows.items():
            tables[key].extend(values)
        for role, checked in inputs.items():
            parent = upstream[role]
            assert (checked['path'], checked['sha256']) == (str(parent.path), parent.sha)
            for key, digest in checked['files'].items():
                assert parent.manifest['files'][key] == digest
                if role != 'analysis':
                    assert archive.manifest['inputs'][role]['files'][key] == digest
                parent.used[key] = digest
    for key, values in tables.items():
        profile.report.write_csv(out / f'{key}.csv', values)
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    assignment = ('Orientation 0 makes both groups broad. Orientation 1 makes both groups local.'
                  if args.concordant else 'Orientation i makes group i broad.')
    options = vars(args).copy()
    for flag in ('routed_credit', 'same_action'):
        if not options[flag]:
            del options[flag]
    settings = dict(options=options, command=[sys.executable, *sys.argv], device='cpu', threads_per_worker=1,
                    deterministic=True, torch=str(torch.__version__), numpy=np.__version__, updates=MARKS,
                    data_seed_offset=profile.DATA_SEED, witness_steps=WITNESS_STEPS, shuffle_offset=SHUFFLE_OFFSET,
                    rate=LR, adam_betas=profile.BETAS, adam_eps=profile.EPS, head_widths=HEADS, selectors=SELECTORS,
                    per_world_budget={str(audit['world']): audit['budget'] for audit in audits},
                    task=(f'{assignment} Local witnesses and held tests use the ordinary rule. '
                          'Both taught pairs retain their reassigned rules. The first two non-taught background slots '
                          'are replaced on each scheduled witness step. Both orientations reuse input order, evidence '
                          'tables and the full original noise draw.'),
                    teaching='Each head uses the full observed-answer batch and one K blend with the calibrated prior and original public scaling. Selector credit uses the two pre-update hard predictions. Select hidden when its accumulated feature score is positive and identity otherwise.',
                    mean='Fixed mean averages the two unnormalized gate score vectors before hard route selection. Head fractions are undefined for fixed mean and concat.',
                    accounting='Forward matrix MACs exclude backward, Adam, scalar operations and fingerprinting. Charge cached four-branch training reads once per dose and step across the two orientations. Learner work is per orientation. The world-shared evaluation cache includes the four-branch read and an independent hard check. Evaluation projections reuse each head across policies. Deployment charges one hard read and, for selectors, only the dispatched head projection. The function selector additionally needs the recorded historical setup and its frozen profile table.',
                    timing='Updates give shared cache elapsed time and per-orientation learner time. Count the shared cache once per dose and step. Per-head time includes its score projection and CE update. Evaluation and offline auditing are outside the update time.')
    if args.same_action:
        settings['task'] += (' Both groups use the first group’s reassigned rule for taught and broad examples. '
                             'Group keys retain the original distinct IDs. Mappings record the actual rule.')
    if args.routed_credit:
        settings['routed_credit'] = dict(
            architecture=('An independent selector uses signed pre-update credit and the hidden head’s proposed '
                          'route. Action, action_hidden and action_relu store route-indexed weighted sums of '
                          'one, unit hidden and sign-split hidden features, respectively. Relu sums sign-split '
                          'features across routes. Ridge accumulates a dense Gram initialized at identity and '
                          'a zero RHS in float64 using only route disagreements. It solves once per update, '
                          'with no intercept. At evaluation the current candidate scores and prefix features '
                          'determine the selection. Strictly positive scores select hidden.'),
            per_world_budget={str(audit['world']): audit['routed_credit_budget'] for audit in audits},
            timing=('Routed seconds are per orientation and include the nested ridge solve time. '
                    'The original update and total clocks exclude this extra selector work.'))
    u.save(out / 'inputs.json', inputs)
    u.save(out / 'world_audit.json', audits)
    u.save(out / 'settings.json', settings)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_scope', settings=settings, inputs=inputs, sources=hashes, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--archive', choices=base.ARCHIVES, default='q30cheap')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--doses', type=int, choices=range(len(WITNESS_STEPS) + 1), nargs='+', default=DOSES)
    parser.add_argument('--concordant', action='store_true',
                        help='Make both groups broad in orientation 0 and both local in orientation 1.')
    parser.add_argument('--routed-credit', action='store_true', help='Add action and feature credit selectors.')
    parser.add_argument('--same-action', action='store_true', help='Teach the first group’s rule to both groups.')
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
