from copy import deepcopy

import numpy as np
import pytest
import torch

import e108_train as run


def test_local_schedule_and_absolute_clocks():
    full = run.schedule(False)
    pilot = run.schedule(True)
    assert full == (2048, (0, 1, 8, 32, 64, 128, 256, 512, 1024, 2048),
                    (0, 64, 256, 1024, 2048), (1, 32, 256, 1024))
    assert pilot == (8, (0, 1, 8), (0, 8), (1,))
    assert run.report_points(full) == [1, 8, 32, *range(64, 2049, 64)]
    assert run.report_points(pilot) == [1, 8]
    for local, step in ((0, 2560), (1, 2561), (8, 2568), (2048, 4608)):
        assert run.coordinate(local) == (step, step * 8192)


@pytest.mark.parametrize(('mode', 'expected'), [('mixed', [64, 64]), ('common', [48, 64]),
                                                ('random', [48, 64]), ('zero', [0, 0])])
def test_pack_stream_preserves_counts_and_targets(mode, expected):
    words = np.tile(np.array([[2, 0, 2], [2, 0, 0]], dtype=np.uint16), (32, 1))
    words[32:, 2] = 0
    groups = np.array([0, 1, 2])
    labels = dict(counts=np.array([64, 64]), common_count=np.array([48, 64]))
    bundle, active = run.pack_stream(words, groups, mode, 'cpu', 10821, labels)
    np.testing.assert_array_equal(bundle['counts'], [64, 64])
    np.testing.assert_array_equal(active, expected)
    np.testing.assert_array_equal(bundle['x'].numpy().reshape(-1, 2), words[:, :-1])
    y = bundle['y'].numpy().reshape(-1, 2)
    np.testing.assert_array_equal(y[y != -100], words[:, 1:][y != -100])


def test_real_events_preserve_irregular_blocks_and_zero_active_count(tmp_path):
    cfg = dict(lb=.01, arch=dict(engine='per_layer', depth=1, experts=2))
    run.u.save(tmp_path / 'config.json', cfg)
    events = run.engine.tensorboard(tmp_path)
    events.prev = run.START_TOKENS
    names = ['layer0_load0', 'layer0_load1']
    blocks = []
    try:
        for local, length in ((1, 1), (8, 7)):
            rows = np.tile([0., 1., .5, .01, .25, .75], (length, 1))
            blocks.append(run.report_block(events, cfg, rows, names, np.full(length, 8192),
                                           np.zeros(length, dtype=np.int64), local, .2))
    finally:
        events.close()
    assert [row['increment'] for row in blocks] == [8192, 7 * 8192]
    assert [row['active_count'] for row in blocks] == [0, 0]
    step, tokens = run.coordinate(8)
    checked = run.engine.verify_events(tmp_path, step, tokens, cfg['lb'], initial=run.START_TOKENS)
    assert checked['count'] == 2 and checked['last_token'] == tokens


class FixedLogits(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(logits, dtype=torch.float32))

    def forward(self, x, *, last):
        assert last and not self.training and not torch.is_grad_enabled()
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        return {'logits': self.logits.expand(len(x), -1)}


def test_fixed_candidate_order_and_signed_paired_summary(tmp_path):
    arrays = dict(eval_x=np.zeros((1, 1, 2, 2, 2), dtype=np.uint16),
                  entity=np.array([[3, 4]]), answer_x=np.array([[0, 1]]), answer_y=np.array([[1, 0]]),
                  template_names=np.array(['exact']), eval_source_row=np.arange(4).reshape(1, 1, 2, 2))
    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    for world, model, expected in (('X', FixedLogits([3., 1., 0.]), [2., -2.]),
                                   ('Y', FixedLogits([1., 5., 0.]), [-4., 4.])):
        out = tmp_path / world
        out.mkdir()
        run.save_facts(out, model, arrays, 0)
        saved = run.train.read_npz(out / 'facts_0.npz')
        assert saved['nll'].shape == (1, 1, 2, 2, 2) and saved['log_z'].shape == (1, 1, 2, 2)
        np.testing.assert_array_equal(saved['margin'][0, 0, :, 0], expected)
        assert model.training
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == before
    result, = run.pair_results(tmp_path, arrays, (0,))
    row = result['templates']['exact']
    assert row['n'] == 4 and row['mean_log_odds'] == 0. and row['pair_accuracy'] == .5
    x = run.train.read_npz(tmp_path / 'X' / 'facts_0.npz')
    y = run.train.read_npz(tmp_path / 'Y' / 'facts_0.npz')
    assert row['nll_x'] == x['nll'][..., 0].mean()
    assert row['nll_y'] == y['nll'][..., 1].mean()
    np.testing.assert_array_equal(run.train.signed_scores(y, 'Y')['log_odds'], -y['margin'])


@pytest.mark.parametrize(('local', 'split'), [(8, 'next_train'), (2048, 'first_dev')])
def test_weights_and_full_checkpoint_at_update_boundary(tmp_path, monkeypatch, local, split):
    class Model(torch.nn.Linear):
        def forward(self, x, *, last=False):
            return {'logits': super().forward(x)}

    def make_model(_):
        model = Model(2, 3)
        opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(run.LR))
        opt.param_groups[0]['scale'] = 1.
        return model, opt

    def pack_rng(model, opt, cfg, step, tokens):
        return dict(model=model.state_dict(), optimizer=opt.state_dict(), config=cfg, step=step,
                    tokens=tokens, data_cursor=step, coordinate=run.e70.COORDINATE,
                    rng=run.engine.store_rng('cpu'))

    monkeypatch.setattr(run.engine, 'make_model', make_model)
    monkeypatch.setattr(run.engine, 'snapshot', deepcopy)
    monkeypatch.setattr(run.engine, 'pack_rng', pack_rng)
    cfg, spec = dict(bf16=False), dict(rule='shared')
    model, opt = make_model(cfg)
    x = torch.ones(2, 2)
    model(x)['logits'].sum().backward()
    opt.step()
    step, tokens = run.coordinate(local)
    for slot in opt.state.values():
        slot['step'].fill_(step)
    weight_name, weights = run.save_weights(tmp_path, model, 1)
    assert weight_name == 'weights_1.pt'
    assert weights == dict(local=1, step=2561, tokens=2561 * 8192, sha256=run.u.sha(tmp_path / weight_name))
    run.e99.exact_tree(torch.load(tmp_path / weight_name, weights_only=True), model.state_dict())
    checkpoint, audit = run.save_final(tmp_path, model, opt, cfg, spec, torch.tensor([False]), x, local, split)
    assert checkpoint == dict(step=step, tokens=tokens, sha256=run.u.sha(tmp_path / 'final.pt'))
    assert audit == dict(step=step, tokens=tokens, data_cursor=step, exact=True, logits_batch=split)
    assert model.training
