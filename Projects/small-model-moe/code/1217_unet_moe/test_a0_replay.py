import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from a0_replay import compare_positions, publications, read_heldout, snapshot_folder, verify_manifest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


U = SimpleNamespace(read=lambda path: json.loads(path.read_text()), sha=sha,
                    digest=lambda array: hashlib.sha256(array.tobytes()).hexdigest())


def save(path, value):
    path.write_text(json.dumps(value))


def test_published_manifest_reads_only_state_and_rejects_forgery(tmp_path):
    state = tmp_path / 'state.pt'
    state.write_bytes(b'published-state')
    manifest = dict(complete=True, optimizer_step=2500, tokens_seen=650,
                    files=[dict(path='state.pt', sha256=sha(state)), *[
                        dict(path=f'rng_rank_{i:05d}.pt', sha256='a' * 64) for i in range(4)]])
    save(tmp_path / 'manifest.json', manifest)
    item = dict(step=2500, tokens=650, kind='recovery', manifest=manifest)
    (tmp_path / 'checkpoints.jsonl').write_text(json.dumps(item) + '\n' + 'unfinished later record')
    published = publications(tmp_path, [2500], [None] * 2499 + [[None, None, 650]])
    proof = verify_manifest(tmp_path, published[2500], 2500, 650, U)
    assert proof['state_bytes'] == len(b'published-state') and proof['state_sha256'] == sha(state)
    with pytest.raises(AssertionError):
        verify_manifest(tmp_path, manifest, 3000, 650, U)
    state.write_bytes(b'changed--state')
    with pytest.raises(AssertionError, match='state SHA-256'):
        verify_manifest(tmp_path, manifest, 2500, 650, U)
    forged = dict(manifest, files=[dict(path='state.pt', sha256=sha(state)), *manifest['files'][1:]])
    save(tmp_path / 'manifest.json', forged)
    with pytest.raises(AssertionError, match='publication log'):
        verify_manifest(tmp_path, manifest, 2500, 650, U)


def test_fixed_checkpoint_locations_support_rolling_only(tmp_path):
    assert str(snapshot_folder(tmp_path, 'a13p', 2500)) == '/tmp/um_v5_a13p_2500'
    assert str(snapshot_folder(tmp_path, 'a13b', 3500)) == '/tmp/um_v5_a13b_3500'
    assert snapshot_folder(tmp_path, 'a13p', 1908).relative_to(tmp_path).as_posix() == (
        'remote/a13p/results/train/milestones/token_000500000000')
    for tag, step in [('other', 2500), ('a13p', 2501), ('a13p', 4000)]:
        with pytest.raises(AssertionError):
            snapshot_folder(tmp_path, tag, step)


def heldout(path, loss, masks, *, ids=(0, 1), source='eval-sha'):
    np.savez(path, loss=loss, seq_ids=ids, tokens=500_000_000)
    metrics = {key: dict(count=int(mask.sum()), nll=float(loss[mask].mean(dtype=np.float64)))
               for key, mask in masks.items()}
    save(path.with_suffix('.json'), dict(sha=sha(path), source=source, step=1908, tokens=500_000_000,
                                       metrics=metrics, bias_unchanged=True))


def test_comparison_uses_fixed_positions_and_sequence_cluster_se(tmp_path):
    masks = dict(all=np.ones((2, 3), dtype=bool), tail=np.array([[True, False, True], [False, True, False]]))
    original = np.full((2, 3), 5., dtype=np.float32)
    local = original + np.array([[1., 0., 3.], [0., -1., 0.]], dtype=np.float32)
    left, right = tmp_path / 'local.npz', tmp_path / 'remote.npz'
    heldout(left, local, masks)
    heldout(right, original, masks)
    actual = read_heldout(left, 1908, 500_000_000, 'eval-sha', masks, U)
    reference = read_heldout(right, 1908, 500_000_000, 'eval-sha', masks, U)
    result = compare_positions(actual, reference, masks)
    assert result['all']['count'] == 6 and result['all']['delta_nll'] == .5
    assert result['tail'] == dict(count=3, sequences=2, delta_nll=1., mean_abs_error=5 / 3,
                                  max_abs_error=3., se=pytest.approx(4 / 3))
    heldout(left, local, masks, ids=(1, 0))
    with pytest.raises(AssertionError):
        read_heldout(left, 1908, 500_000_000, 'eval-sha', masks, U)
    heldout(left, local, masks, source='different')
    with pytest.raises(AssertionError):
        read_heldout(left, 1908, 500_000_000, 'eval-sha', masks, U)
    heldout(left, local, masks)
    report_path = left.with_suffix('.json')
    report = U.read(report_path)
    report['metrics']['tail']['count'] += 1
    save(report_path, report)
    with pytest.raises(AssertionError):
        read_heldout(left, 1908, 500_000_000, 'eval-sha', masks, U)
