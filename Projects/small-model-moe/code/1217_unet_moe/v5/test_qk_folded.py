import ast
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import qk_folded as folded


def test_sources_compile_with_python_310_grammar():
    for path in (Path(folded.__file__), Path(__file__)):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=10)
        compile(tree, str(path), 'exec')


def test_comparison_counts_numpy_and_csv_flags(monkeypatch):
    worlds = folded.WORLDS[:2]
    monkeypatch.setattr(folded, 'WORLDS', worlds)
    monkeypatch.setattr(folded, 'DRAWS', 16)
    rows, controls = [], {}
    metrics = dict.fromkeys((*folded.qc.MEAN_METRICS, *folded.COMPARE), 1)
    for i, world in enumerate(worlds):
        flag = np.bool_(i == 0)
        row = dict(metrics, world=world, stream=f'stream-{i}', data_sha256=f'data-{i}',
                   prior_sha256=f'prior-{i}', warm_sha256=f'warm-{i}', hit=flag, strict=flag, warm_ok=np.bool_(True),
                   confirm_k=36 if flag else None, restricted_k=36 if flag else folded.data.MIX)
        rows.append(row)
        archived = {key: '' if value is None else str(value) for key, value in row.items()}
        for design in folded.CONTROLS.values():
            controls[(world, *design)] = archived.copy()
    for world in worlds:
        recent = controls[(world, *folded.CONTROLS['recent'])]
        for metric in set(folded.COMPARE) - {'hit', 'strict', 'restricted_k'}:
            recent[metric] = '2'
        recent.update(hit='False', strict='False', confirm_k='', restricted_k=str(folded.data.MIX))
    means, paired = folded.comparison_rows(rows, controls)
    assert [(row['hit_n'], row['strict_n'], row['warm_ok_n']) for row in means] == [(1, 1, 2), (1, 1, 2), (0, 0, 2)]
    assert means[0]['restricted_k_mean'] == means[1]['restricted_k_mean'] == (36 + folded.data.MIX) / 2
    assert means[2]['restricted_k_mean'] == folded.data.MIX
    assert [(row['base'], row['metric']) for row in paired] == [
        (base, metric) for base in folded.CONTROLS for metric in folded.COMPARE]
    for row in paired:
        metric = row['metric']
        if row['base'] == 'shared':
            estimate, wins, ties = 0., 0, 2
        elif metric in ('hit', 'strict'):
            estimate, wins, ties = .5, 1, 1
        elif metric == 'restricted_k':
            estimate, wins, ties = (36 - folded.data.MIX) / 2, 1, 1
        else:
            estimate, wins, ties = -1., 2, 0
        assert (row['estimate'], row['wins'], row['losses'], row['ties'], row['n']) == (estimate, wins, 0, ties, 2)
        assert row['lo'] <= row['hi']


def test_checkpoint_restores_original_adam_state(tmp_path):
    cfg = dict(arm=dict(mode='shared'), contraction='folded')
    original, state = folded.qr.start_arm(head(), cfg)
    assert type(state) is folded.core.AdamState
    model = folded.FoldedHead.from_shared(original)
    rates = dict(lr_q=.02, lr_c=.01, lr_v=.03)
    folded.qr.update_batch(model, state, *batch(8), rates)

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    path = tmp_path / 'joint.pt'
    stamp = folded.checkpoint(path, model, state, folded.FIRST, cfg, SimpleNamespace(sha=digest))
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert stamp['file_sha256'] == digest(path)
    assert stamp['weights_sha256'] == folded.qr.weights_hash(model)
    assert saved['optimizer']['qk_steps'].item() == 1
    assert saved['optimizer']['Q_m'].count_nonzero()
    torch.testing.assert_close(saved['optimizer'], state.state_dict(), atol=0, rtol=0)
    u = SimpleNamespace(sha=digest)
    assert folded.verify_checkpoint(path, model, state, folded.FIRST, cfg, u, expected=stamp) == stamp
    saved['optimizer']['Q_m'].add_(1)
    torch.save(saved, path)
    with pytest.raises(AssertionError):
        folded.verify_checkpoint(path, model, state, folded.FIRST, cfg, u, expected=stamp)
    with pytest.raises(AssertionError):
        folded.verify_checkpoint(path, model, state, folded.FIRST, cfg, u,
                                 expected=dict(stamp, file_sha256=digest(path)))


def test_bind_warm_from_recent_and_other_members_from_cost(tmp_path):
    warm, prior = 'warm/w2.pt', 'prior/w2.pt'
    files = {warm: 'warm-digest', prior: 'prior-digest'}
    path = tmp_path / 'manifest.json'
    archive = SimpleNamespace(path=path, sha='manifest-digest', manifest={'files': files}, used={})
    binding = dict(path=str(path), sha256=archive.sha, files=files)
    upstream = {'source': {'files': {prior: files[prior]}}}
    recent = {'source': {'files': files}}
    folded.bind_worker_files(archive, 'source', binding, upstream, recent)
    assert archive.used == files
    with pytest.raises(AssertionError):
        folded.bind_worker_files(archive, 'source', binding, upstream, {'source': {'files': {warm: 'wrong'}}})
    with pytest.raises(KeyError, match=prior):
        folded.bind_worker_files(archive, 'source', binding, {'source': {'files': {}}}, recent)


def test_replay_trace_charges_original_clock_and_rejects_corruption(tmp_path):
    data = folded.data
    steps = np.asarray(folded.MAIN_STEPS)
    replayed = dict(step=steps, tokens=steps * data.BATCH, parameters=np.asarray(folded.core.PARAMETERS),
                    loss=np.ones(len(steps)), step_seconds=np.full(len(steps), 9.),
                    grad_norm=np.tile([1., np.nan], (len(steps), 1)))
    original = dict(replayed, step_seconds=np.full(len(steps), .5))
    path = tmp_path / 'updates.npz'
    np.savez_compressed(path, **original)
    seconds = folded.verify_trace(path, replayed)
    np.testing.assert_array_equal(seconds, original['step_seconds'])
    assert replayed['step_seconds'][0] == 9.
    warm = dict(mac=100, forward_mac_per_example=30)
    row = folded.costs(36, np.zeros(data.STEPS), np.r_[np.ones(data.WARM), seconds], warm, 400_000, (64, 99, 299, .5))
    assert row['seconds_at_k'] == data.WARM + 36 * .5 + .5
    assert row['seconds_full'] == data.WARM + len(steps) * .5 + .5
    corrupt = original['grad_norm'].copy()
    corrupt[-1, 1] = 0.
    np.savez_compressed(path, **dict(original, grad_norm=corrupt))
    with pytest.raises(AssertionError, match='grad_norm'):
        folded.verify_trace(path, replayed)


def batch(n):
    rng = torch.Generator().manual_seed(81)
    x = torch.zeros((n, 45), dtype=torch.long)
    for columns, start, width in ((40, 23, 16), (37, 39, 16), (slice(2, 32, 8), 15, 8),
                                  (slice(4, 32, 8), 39, 16), (slice(7, 32, 8), 55, 16),
                                  (42, 71, 12), (43, 83, 12)):
        x[:, columns] = start + torch.randint(width, x[:, columns].shape, generator=rng)
    return x, torch.randint(16, (n,), generator=rng), torch.arange(n) % 4, torch.arange(n).roll(1) % 4


def head(width=32):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        original = folded.core.Head(width, cond_width=32, dtype=torch.float32)
        with torch.no_grad():
            original.U.normal_(std=.05)
    return original


def test_fold_preserves_forward_and_all_parameter_gradients():
    original = head(7)
    rng = torch.random.get_rng_state()
    model = folded.FoldedHead.from_shared(original)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert folded.qr.weights_hash(model) == folded.qr.weights_hash(original)
    assert tuple(model.state_dict()) == tuple(original.state_dict())
    x, y, _, _ = batch(8)
    old_loss = F.cross_entropy(original(x)[0], y).item()
    audit = folded.first_batch_audit(original, model, x, y, old_loss)
    assert set(audit['max_abs']) == {'logits', 'attention', 'ce', *folded.core.PARAMETERS}
    assert max(audit['max_abs'].values()) < 2e-6
    grads = torch.autograd.grad(F.cross_entropy(model(x)[0], y), tuple(model.parameters()))
    assert all(torch.isfinite(g).all() and g.count_nonzero() for g in grads)
    with torch.no_grad():
        w = model.fold()
        assert not w.requires_grad
        torch.testing.assert_close(model(x), model.read(x, w), atol=0, rtol=0)


def test_update_ignores_group_labels_and_uses_original_adam_and_mac_budget():
    model = folded.FoldedHead.from_shared(head())
    state = folded.core.AdamState(model)
    x, y, e, shuffled = batch(folded.data.BATCH)
    rates = dict(lr_q=.02, lr_c=.01, lr_v=.03)
    before = folded.qr.weights_hash(model)
    profile = folded.profile_batch(model, state, (x, y, e, shuffled), rates, F.cross_entropy(model(x)[0], y).item())
    assert profile['inference']['mac'] == 64 * 1952
    assert profile['forward']['mac'] == 64 * 1952 + 24576
    assert profile['conversion']['mac'] == 24576
    assert folded.qr.weights_hash(model) == before and not state.qk_steps.any()
    other, other_state = deepcopy(model), deepcopy(state)
    one, _ = folded.qr.update_batch(model, state, x, y, e, shuffled, rates)
    two, _ = folded.qr.update_batch(other, other_state, x, y, e.roll(1), shuffled.roll(2), rates)
    assert one['loss'].item() == two['loss'].item()
    torch.testing.assert_close(model.state_dict(), other.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(state.state_dict(), other_state.state_dict(), atol=0, rtol=0)
    assert [clock.item() for clock in (state.qk_steps, state.condition_steps, state.value_steps)] == [1, 1, 1]
    assert not torch.equal(model.fold(), other.Q.new_zeros(32, 24))


def test_restricted_and_full_cost_charge_one_fold_per_update():
    data = folded.data
    rare = np.zeros(data.STEPS, dtype=int)
    rare[data.WARM:folded.qr.JOINT] = 12
    seconds = np.full(data.STEPS, .25)
    seconds[data.WARM + 6] = 2.
    warm = dict(mac=100, forward_mac_per_example=30)
    update_mac, prior = 400_000, (64, 99, 299, .5)
    stop = data.WARM + 7
    for k in (7, data.MIX):
        row = folded.costs(k, rare, seconds, warm, update_mac, prior)
        assert row['rare_examples_at_k'] == 12 * k
        assert row['forward_mac_at_k'] == data.WARM * data.BATCH * 30 + 99 + k * (64 * 1952 + 24576)
        assert row['train_matmul_mac_at_k'] == data.WARM * 100 + 299 + k * update_mac
        assert row['forward_mac_full'] == data.WARM * data.BATCH * 30 + 99 + 512 * (64 * 1952 + 24576)
        assert row['train_matmul_mac_full'] == data.WARM * 100 + 299 + 512 * update_mac
        assert row['seconds_at_k'] == seconds[:max(stop, data.WARM + k)].sum() + .5
        assert row['total_supervision_events_at_k'] == (data.WARM + k) * data.BATCH + 64
        assert row['offline_inference_conversion_mac'] == 24576
