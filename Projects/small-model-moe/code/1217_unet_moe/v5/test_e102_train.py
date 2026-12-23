from copy import deepcopy

import numpy as np
import pytest
import torch

import e102_train as train
from test_e99_fork import X, TAIL, fixture, objective, one_thread


def test_zero_step_parent_inputs_binds_directories_without_a_checkpoint(tmp_path, monkeypatch):
    u, e70 = train.u, train.e70
    monkeypatch.setattr(u, 'ROOT', tmp_path)
    corpus = tmp_path / e70.DATA
    corpus.mkdir(parents=True)
    (corpus / 'dev.npy').write_bytes(b'synthetic corpus entry')
    corpus_files = {'dev.npy': u.sha(corpus / 'dev.npy')}
    u.save(corpus / 'manifest.json', dict(files=corpus_files))
    asset = u.sha(corpus / 'manifest.json')
    template = dict(arch=dict(engine='per_layer', vocab=8192, dim=256, hidden=256, heads=4,
                              experts=4, span=256, depth=3, balance='aux', rotary=True),
                    task='natural', dose='base', data=e70.DATA, batch=32, task_config=dict(rows=e70.ROWS),
                    lr=.002, decay=.1, lb=.01, bf16=True, graph=True, smoke=False, asset_hash=asset)
    cfg = e70.config_for(template, 2841)
    root = tmp_path / 'analysis' / 'e70a2'
    (root / 'train').mkdir(parents=True)
    np.save(root / 'row_order.npy', np.arange(3))
    stream = dict(train_sha256='train', dev_sha256='dev', protocol=cfg['e70_protocol'],
                  row_order_sha256=u.sha(root / 'row_order.npy'))
    stages = [dict(step=step) for step in e70.MARKS]
    u.save(root / 'train/config.json', cfg)
    u.save(root / 'train/start.json', dict(seed=2841, cursor=0, steps=train.START, budget=train.coordinate(0)[1],
                                          stream='train', post='dev', initial='initial'))
    u.save(root / 'template_config.json', template)
    u.save(root / 'stream.json', stream)
    u.save(root / 'stages.json', stages)
    u.seal(root, dict(kind='v5_e70_train', config=cfg, stream=stream, stages=stages,
                      input=dict(path=e70.DATA, manifest_sha256=asset, files=corpus_files)))
    checked, checkpoint, fingerprint, receipt, bindings = train.e99.parent_inputs(dict(parent='e70a2', start=0))
    assert (checked, checkpoint, fingerprint, receipt) == (cfg, None, 'initial', stream)
    assert bindings['parent']['path'] == str(root) and bindings['corpus']['path'] == str(corpus)
    for binding in bindings.values():
        train.e99.check_binding(binding)


def test_local_and_absolute_schedule():
    assert train.schedule('e99base', False) == (768, (0, 64, 128, 256, 512, 768), (0, 512, 768))
    assert train.schedule('e99base', True) == (8, (0, 8), (0, 8))
    assert train.coordinate(0) == (2048, 2048 * 8192)
    assert train.coordinate(768) == (2816, 2816 * 8192)
    with pytest.raises(AssertionError):
        train.schedule('e101adaptive', True)


def test_compact_scores_match_full_vocabulary_and_template_summary():
    model, _ = fixture()
    shape = (3, 2, 2, 2)
    x = X.repeat(12, 1).reshape(*shape, X.shape[-1])
    answers = np.array([[2, 4], [6, 7]])
    arrays = dict(eval_x=x.numpy(), answer_x=answers, answer_y=answers[:, ::-1])
    spec = {'rule': 'shared'}
    compact_x = train.measure_bindings(model, arrays, train.e99, TAIL, spec, None, batch=3, bf16=False)
    other, _ = fixture()
    with torch.no_grad():
        other.lm_head.weight[2].mul_(-1)
    compact_y = train.measure_bindings(other, arrays, train.e99, TAIL, spec, None, batch=3, bf16=False)
    sx, sy = (train.signed_scores(data, world) for data, world in zip((compact_x, compact_y), train.WORLDS))
    with torch.no_grad():
        logits = [m(x.flatten(0, 3))['logits'][:, -1].reshape(*shape, -1) for m in (model, other)]
    reference = train.facts.binding_scores(*logits, answers)
    for label, actual in (('x', sx), ('y', sy)):
        for key in ('nll', 'log_odds'):
            np.testing.assert_allclose(actual[key], reference[f'{key}_{label}'].numpy(), atol=1e-6)
        np.testing.assert_array_equal(actual['accuracy'], (1 + reference[f'choice_{label}'].numpy()) / 2)
    paired = train.pair_summary(sx, sy, ('exact', 'near', 'far'))
    for i, name in enumerate(paired):
        assert paired[name]['n'] == 8
        assert paired[name]['mean_log_odds'] == pytest.approx(reference['log_odds_by_template'][i].item(), abs=1e-6)
    reverse = train.signed_scores(compact_x, 'Y')
    assert all(row['mean_log_odds'] == 0. and row['pair_accuracy'] == .5 for row in
               train.pair_summary(sx, reverse, ('exact', 'near', 'far')).values())
    assert model.training and other.training


def test_shared_update_matches_explicit_fp32_ce_and_preserves_native_steps(monkeypatch):
    model, opt = fixture()
    reference, ref_opt = deepcopy((model, opt))
    lr = torch.tensor(train.LR)
    for optimizer in (opt, ref_opt):
        for i, group in enumerate(optimizer.param_groups, 1):
            group.update(lr=torch.tensor(.002), scale=float(i))
    target = X.roll(-1, 1)
    target[0, 0] = -100
    seen_loads = []
    native_balance = model.update_balance

    def record(loads):
        seen_loads.append(loads.clone())
        native_balance(loads)

    monkeypatch.setattr(model, 'update_balance', record)
    row = train.shared_iteration(dict(bf16=True, lb=.01), model, opt, X, target, lr)
    for group in ref_opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = reference(X)
        assert out['logits'].dtype == torch.bfloat16
        ce = torch.nn.functional.cross_entropy(out['logits'].float().flatten(0, 1), target.flatten())
        loss = ce + .01 * out['aux']
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1., foreach=True)
    ref_opt.step()
    train.e99.exact_tree(row[:4], torch.stack((ce.detach(), out['aux'].detach(), norm, loss.detach())))
    train.e99.exact_tree(seen_loads, [out['loads']])
    train.e99.exact_tree(row[4:], out['loads'].flatten())
    train.e99.exact_tree(model.state_dict(), reference.state_dict())
    train.e99.exact_tree(opt.state_dict(), ref_opt.state_dict())


def test_copied_projections_use_identical_full_sequence_binding_read():
    shared, _ = fixture()
    forked, opt = fixture()
    train.e99.fork.attach(forked, opt, 4)
    staged, opt = fixture()
    spec = train.e101.options('e70a2', 'tied', 'learned')
    train.e101.attach(staged, opt, spec, TAIL)
    arrays = dict(eval_x=X.numpy().reshape(1, 1, 2, 1, -1),
                  answer_x=np.array([[2, 3]]), answer_y=np.array([[3, 2]]))
    native = train.measure_bindings(shared, arrays, train.e99, TAIL, {'rule': 'shared'}, None)
    for model, runner, options in ((forked, train.e99, {'rule': 'abc', 'layer': 4}),
                                   (staged, train.e101, spec)):
        actual = train.measure_bindings(model, arrays, runner, TAIL, options, None)
        for key in native:
            np.testing.assert_array_equal(actual[key], native[key])
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        logits = shared(X)['logits'][:, -1]
    expected = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([2, 3]), reduction='none')
    np.testing.assert_array_equal(native['nll'][..., 0].ravel(), expected.numpy())


def test_stage_predict_does_not_touch_frozen_controller():
    model, opt = fixture()
    stage = train.e101
    spec = stage.options('e70a2', 'adaptive', 'learned')
    control = stage.attach(model, opt, spec, TAIL)
    control.alpha.copy_(torch.tensor([.25, .75]))
    frozen, alpha = train.freeze_stage(model, spec)
    assert spec['policy'] == 'adaptive' and frozen['policy'] == control.get_extra_state()['policy'] == 'replay'
    assert alpha == [.25, .75]
    before = deepcopy(control.state_dict())
    arrays = dict(eval_x=X.numpy().reshape(1, 1, 2, 1, -1), answer_x=np.array([[2, 3]]), answer_y=np.array([[3, 2]]))
    result = train.measure_bindings(model, arrays, stage, TAIL, frozen, None, bf16=False)
    assert result['candidate_logits'].shape == (1, 1, 2, 1, 2)
    train.e99.exact_tree(control.state_dict(), before)
    assert model.training


@pytest.mark.parametrize('staged', (False, True))
def test_save_and_restore_whole_optimizer_at_absolute_step(tmp_path, monkeypatch, staged):
    model, opt = fixture()
    runner = train.e101 if staged else train.e99
    cfg = dict(arch=dict(vocab=len(TAIL)), bf16=False, lb=.01)
    if staged:
        spec = runner.options('e70a2', 'adaptive', 'permute')
        stage = runner.attach(model, opt, spec, TAIL)
        objective(runner.stage.stage_forward(model, X)).backward()
        runner.stage.stage_clip(model)
        spec, _ = train.freeze_stage(model, spec)
    else:
        spec = runner.options('e70a2', 0, 5, 'qk', 'shared', False)
        objective(model(X)).backward()
    for group in opt.param_groups:
        group['lr'] = torch.tensor(train.LR)
        group['scale'] = 1.
    opt.step()
    step, _ = train.coordinate(128)
    for slot in opt.state.values():
        slot['step'].fill_(step)
    if staged:
        stage.steps.fill_(step)
        stage.window_start.fill_(step)
    monkeypatch.setattr(train.engine, 'make_model', lambda _: fixture())
    monkeypatch.setattr(train.engine, 'snapshot', deepcopy)
    monkeypatch.setattr(train.engine, 'pack_rng', lambda m, o, c, step, tokens: dict(
        model=m.state_dict(), optimizer=o.state_dict(), config=c, step=step, tokens=tokens,
        data_cursor=step, coordinate=train.e70.COORDINATE, rng=(torch.get_rng_state(), None)))
    path = tmp_path / 'final.pt'
    extra = () if staged else (None,)
    runner.save_checkpoint(path, model, opt, cfg, spec, step, *extra)
    digest = train.u.sha(path)
    assert train.restore_audit(path, digest, runner, model, opt, cfg, spec, None, TAIL, X, 128, 'next_train')['exact']
    with pytest.raises(AssertionError):
        runner.load_checkpoint(path, sha256='wrong')
