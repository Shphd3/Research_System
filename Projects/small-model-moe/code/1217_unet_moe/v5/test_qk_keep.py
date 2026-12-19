from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
import torch

import qk_keep as keep


def test_archive_tables_preserve_run_identity_columns(tmp_path, monkeypatch):
    world = keep.WORLDS.start
    monkeypatch.setattr(keep, 'WORLDS', (world,))
    tag = 'q72fixture'
    folder = tmp_path / 'analysis' / tag
    (folder / 'src').mkdir(parents=True)
    recipe = [dict(label=label, mode=mode) for label, mode in keep.MODES.items()]
    (folder / 'src/recipe.json').write_text(json.dumps(recipe), encoding='utf-8')
    policies = ('live', 'event', 'slow')
    pd.DataFrame([dict(world=world, label=label, mode=mode, policy=policy, inference='hard')
                  for label, mode in keep.MODES.items() for policy in policies]).to_csv(folder / 'runs.csv', index=False)
    pd.DataFrame([
        dict(world=world, label=label, policy='live', panel='old_seen', inference='hard',
             step=step, tokens=step * keep.data.BATCH, e=e, n=keep.data.EVAL_ROWS,
             **dict.fromkeys(keep.report.STAT_FIELDS, .5))
        for label in keep.MODES for step in keep.report.BOUNDARIES for e in keep.RULES
    ]).to_csv(folder / 'curves.csv', index=False)
    files = {name: sha256((folder / name).read_bytes()).hexdigest()
             for name in ('src/recipe.json', 'runs.csv', 'curves.csv')}
    recipe_sha = files['src/recipe.json']
    parent = dict(files=files, recipe_sha256=recipe_sha,
                  settings=dict(options=dict(name=tag, worlds=[world]), recipe=recipe, recipe_sha256=recipe_sha))

    _, runs, _ = keep.archive_tables(keep.cert.AuditInputs(tmp_path), tag, parent)
    for label, mode in keep.MODES.items():
        records = runs.loc[(world, label)].to_dict('records')
        assert records == [dict(world=world, label=label, mode=mode, policy=policy, inference='hard')
                           for policy in policies]


def panels_with_pairs():
    data = keep.data
    pairs = data.make_pairs(np.random.default_rng(19))
    panels = {}
    for held, name in ((False, 'old_seen'), (True, 'old_held')):
        ids = data.eval_pairs(pairs, held, np.random.default_rng(33))
        a, b = np.divmod(ids, data.PAIR_WORDS)
        x = torch.zeros((4, data.EVAL_ROWS, 45), dtype=torch.long)
        x[..., 42] = torch.from_numpy(a + 71)
        x[..., 43] = torch.from_numpy(b + 83)
        x[..., 40] = 23
        x[..., 37] = 39
        x[..., 2:32:8] = torch.tensor([15, 16, 15, 16])
        x[..., 4:32:8] = torch.tensor([39, 39, 40, 40])
        x[..., 7:32:8] = torch.tensor([55, 56, 57, 58])
        y = np.broadcast_to(np.arange(4)[:, None], ids.shape).copy()
        panels[name] = dict(x=x, y=y, pos=y.copy(), e=torch.from_numpy(y.copy()), perm=torch.from_numpy(y.copy()))
    return panels, pairs


def test_assignment_counts_use_distinct_pairs_and_keep_public_fixed():
    panels, pairs = panels_with_pairs()
    layout = keep.cue_layout(panels, pairs)
    order = np.array([0, 3, 1, 2])
    route = order[pairs['pair_e'].ravel()]
    route[np.unique(layout['old_held'])] = 0
    gains = torch.zeros(4, 24)
    for e, r in enumerate(order):
        gains[r, :8], gains[r, 8:] = keep.SIGNS[e]
    rows = list(keep.assignment_rows(route, layout, gains, {}))
    assert [row['route'] for row in rows] == order.tolist()
    assert [(r['seen_correct'], r['seen_n'], r['held_correct'], r['held_n']) for r in rows] == [
        (24, 24, 12, 12), *((24, 24, 0, 12),) * 3,
    ]
    assert all(row['signs_correct'] for row in rows)
    assert keep.fit_assignment(np.zeros_like(route), layout['old_seen']) == (0, 1, 2, 3)
    bad = deepcopy(panels)
    bad['old_seen']['x'][0, 0, 42:44] = panels['old_held']['x'][0, 0, 42:44]
    with pytest.raises(AssertionError):
        keep.cue_layout(bad, pairs)
    bad = deepcopy(panels)
    bad['old_seen']['x'][0, :, 42:44] = bad['old_seen']['x'][0, 0, 42:44].clone()
    with pytest.raises(AssertionError):
        keep.cue_layout(bad, pairs)


def test_transition_counts_and_common_warm_protection():
    before = np.array([True, True, False, True, False])
    after = np.array([False, False, True, True, False])
    base_route = np.array([0, 1, 2, 3, 2])
    route = np.array([0, 2, 2, 3, 1])
    assert keep.events(before, after, base_route, route) == dict(
        native_joint_correct=3, correct_to_wrong=2, wrong_to_correct=1, changed_route_n=2, lost_same_route_n=1)
    warm = dict(accuracy=.99, risk=.06)
    tail = dict(accuracy=.96, risk=.09)
    candidate = [dict(accuracy=.99, risk=.07), tail, tail, tail]
    assert keep.endpoint_flags(candidate, warm) == dict(warm_ok=True, e0_warm_protected=True, all_3_pass=True)
    candidate[0]['risk'] = .081
    candidate[3] = dict(tail, accuracy=.949)
    assert keep.endpoint_flags(candidate, warm) == dict(warm_ok=True, e0_warm_protected=False, all_3_pass=False)


def readers():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        warm = keep.core.Head(32, 32, device='cpu', dtype=torch.float32)
    reader = keep.gain.Gain(warm, keep.agg.SPEC, 23, mode='gain').eval().requires_grad_(False)
    return warm, reader


def test_endpoint_schema_hash_and_frozen_invariants():
    warm, reader = readers()
    step = keep.report.JOINT
    state = deepcopy(reader.state_dict())
    digest = keep.qr.weights_hash(reader)
    payload = dict(model=state, config={}, step=step, data_cursor=step, tokens=step * keep.data.BATCH,
                   weights_sha256=digest, canonical_sha256=keep.qr.weights_hash(reader, canonical=True))
    assert keep.verify_endpoint(payload, {}, step, digest, reader) is state
    with pytest.raises(AssertionError):
        keep.verify_endpoint(dict(payload, step=step - 1), {}, step, digest, reader)
    with pytest.raises(AssertionError):
        keep.verify_endpoint(dict(payload, model=dict(state, extra=state['W'])), {}, step, digest, reader)
    with pytest.raises(AssertionError):
        keep.verify_endpoint(payload, {}, step, 'incorrect', reader)
    for name in (*keep.FROZEN, 'K'):
        changed = deepcopy(state)
        changed[name].flatten()[0] += 1
        with pytest.raises(AssertionError):
            keep.verify_frozen(reader, warm, state, changed)


@torch.no_grad()
def test_full_cross_keeps_route_for_k_v_and_uses_archived_denominators():
    _, reader = readers()
    panels, pairs = panels_with_pairs()
    layout = keep.cue_layout(panels, pairs)
    joint, final = keep.report.JOINT, keep.report.END
    reader.gate.head.weight.zero_()
    reader.gate.head.bias.copy_(torch.tensor([-2., 3., 1., 0.]))
    reader.K[1].fill_(1.4)
    states = {joint: deepcopy(reader.state_dict())}
    reader.gate.head.bias.copy_(torch.tensor([-2., 1., 3., 0.]))
    reader.K[1].fill_(-.6)
    reader.V.copy_(reader.V.roll(1, dims=1))
    states[final] = deepcopy(reader.state_dict())
    archived = []
    for step, state in states.items():
        reader.load_state_dict(state)
        for row in keep.score(reader, panels['old_seen'])[0]:
            archived.append(dict(step=step, **row))
    archived.append(dict(archived[0], step=keep.report.WARM))
    archived = pd.DataFrame(archived).set_index(['step', 'e']).sort_index()
    rows, assignments, grids = keep.analyze(reader, states, panels, layout, pairs, archived, {})
    assert (len(rows), len(assignments), len(grids)) == (32, 8, 288)
    assert all(row['n'] == keep.data.EVAL_ROWS for row in rows)
    assert all(row['changed_route_n'] == (0 if row['gate_step'] == joint else row['n']) for row in rows)
    origin = [r for r in rows if r['gate_step'] == r['k_step'] == r['v_step'] == joint]
    assert all(r['correct_to_wrong'] == r['wrong_to_correct'] == r['lost_same_route_n'] == 0 for r in origin)
    by_key = {(r['gate_step'], r['k_step'], r['v_step'], r['e']): r for r in rows}
    for e in keep.RULES:
        assert by_key[joint, joint, final, e]['attn_mass'] == by_key[joint, joint, joint, e]['attn_mass']
    changed = deepcopy(panels['old_seen'])
    changed['y'] = (changed['y'] + 1) % keep.data.COLORS
    _, _, picked, attention = keep.score(reader, panels['old_seen'])
    _, _, picked_other, attention_other = keep.score(reader, changed)
    np.testing.assert_array_equal(picked, picked_other)
    np.testing.assert_array_equal(attention, attention_other)
    wrong = archived.copy()
    wrong.loc[(final, 3), 'n'] -= 1
    with pytest.raises(AssertionError):
        keep.analyze(reader, states, panels, layout, pairs, wrong, {})
    wrong = archived.copy()
    wrong.loc[(joint, 2), 'nll'] += .001
    with pytest.raises(AssertionError, match='nll'):
        keep.analyze(reader, states, panels, layout, pairs, wrong, {})
