from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import e5_branch as branch
from test_e5_objective import config


def test_recipe_changes_only_the_review_objective():
    source = config()
    recipe = dict(source, review_credit='within_common')
    branch.validate_recipe(recipe, source)
    for changed in (source, dict(recipe, lr=.002), dict(recipe, seed=2), dict(recipe, eval_steps=[0, 2]),
                    dict(recipe, mix_credit='raw_tail', mix_extra=1.), dict(recipe, review_credit='raw_tail')):
        with pytest.raises(AssertionError):
            branch.validate_recipe(changed, source)
    with pytest.raises(AssertionError, match='source review'):
        branch.validate_recipe(recipe, recipe)
    split = dict(source, mode='split', gain_side='key', path_grad='ste', path_only=True)
    branch.validate_recipe(dict(split, review_credit='within_common'), split)


def test_missing_mix_checkpoint_fails_before_loading(tmp_path):
    u = SimpleNamespace(sha=lambda path: path.read_bytes().hex())
    arm = dict(root=tmp_path, finish=dict(checkpoints={'mix.pt': 'sealed'}))
    with pytest.raises(FileNotFoundError, match='mix.pt'):
        branch.read_mix(u, arm, {})


def test_checkpoint_binds_progress_and_counters(tmp_path):
    path = tmp_path / 'mix.pt'
    u = SimpleNamespace(sha=lambda path: __import__('hashlib').sha256(path.read_bytes()).hexdigest())
    cfg, refs = dict(mix=2), dict(base_fingerprint='parent')
    progress = dict(step=2, answers=20, adapter_steps=[2], update_cuda_seconds=.5, update_wall_seconds=1.)
    saved = dict(step=2, data_cursor=2, tokens=20, config=cfg, references=refs, progress=progress)
    torch.save(saved, path)
    arm = dict(root=tmp_path, cfg=cfg, refs=refs, finish=dict(checkpoints={'mix.pt': u.sha(path)}))
    assert branch.read_mix(u, arm, progress) == saved
    with pytest.raises(AssertionError):
        branch.read_mix(u, arm, dict(progress, adapter_steps=[1]))
    torch.save(dict(saved, data_cursor=1), path)
    with pytest.raises(AssertionError):
        branch.read_mix(u, arm, progress)
    arm['finish']['checkpoints']['mix.pt'] = u.sha(path)
    with pytest.raises(AssertionError):
        branch.read_mix(u, arm, progress)


def test_progress_inherits_mix_without_mutating_it():
    probes = dict.fromkeys(branch.trainer.PROBE_COUNTS, 0)
    origin = dict(step=128, base_steps=branch.trainer.PARENT_STEPS + 128, inputs=100, answers=100,
                  tails=30, tail_targets_present=30, tail_inputs=33, adapter_steps=[127], bank_steps=[120],
                  probe_by_layer=[dict(probes)], update_cuda_seconds=2., update_wall_seconds=4., **probes)
    frozen = deepcopy(origin)
    exposure = dict(inputs=16, answers=10, tails=0, tail_targets_present=6, tail_inputs=7)
    gates, banks = [128], [121]
    progress = branch.advance_progress(origin, 129, exposure, dict(probes, probe_layer=None),
                                       gates, banks, .25, .5)
    gates[0] += 1
    banks[0] += 1
    assert origin == frozen
    assert progress == dict(origin, step=129, base_steps=origin['base_steps'] + 1, inputs=116, answers=110,
                            tail_targets_present=36, tail_inputs=40, adapter_steps=[128], bank_steps=[121],
                            update_cuda_seconds=2.25, update_wall_seconds=4.5)
    with pytest.raises(AssertionError):
        branch.advance_progress(origin, 130, exposure, dict(probes, probe_layer=None), gates, banks, .25, .5)


def test_endpoint_decomposition_and_paired_direction():
    logits = torch.tensor([[[2., 1., 0.], [0., 1., 2.]]])
    labels = torch.tensor([[0, 2]])
    common = torch.tensor([True, True, False])
    classes = (torch.tensor([0, 1]), torch.tensor([2]))
    masked = np.array([[True, False]])
    masks = dict(all=np.ones((1, 2), dtype=bool), common=masked, tail=~masked, tail_first=~masked,
                 tail_seen=np.zeros_like(masked), tail_linked=np.zeros_like(masked), tail_separate=np.zeros_like(masked))
    counts = np.stack([masks[key].sum(1) for key in branch.nr.BUCKETS], axis=-1)
    panels = []
    for shift in (0., -2., -1.):
        scores = logits + torch.tensor([0., 0., shift])
        values = branch.retention.decompose(scores, labels, common, classes).numpy()
        branch.retention.check_components(values)
        panels.append(branch.nr.document_sums(values, masks))
    sums = np.stack(panels)
    rows = {(r['contrast'], r['metric'], r['bucket']): r for r in branch.paired_rows(sums, counts)}
    new_old, old_mix, new_mix = [rows[name, 'nll', 'tail_first']['delta'] for name, _, _ in branch.CONTRASTS]
    assert new_old < 0. < new_mix < old_mix
    assert new_old == pytest.approx(new_mix - old_mix)
    assert rows['new_final_minus_old_final', 'within_nll', 'tail_first']['delta'] == 0.
    assert rows['new_final_minus_old_final', 'nll', 'tail_seen']['delta'] is None
    levels = list(branch.loss_rows('mix', 128, sums[0], counts))
    assert len(levels) == 7 and levels[0]['nll'] == pytest.approx(levels[0]['group_nll'] + levels[0]['within_nll'])
