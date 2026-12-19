from copy import deepcopy

import numpy as np
import torch

import qk_core as core
import qk_gain as gain
import qk_latent as latent
import syn_transfer as transfer


def exact(got, expected):
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


def toy():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        warm = core.Head(dtype=torch.float64)
    model = gain.Gain(warm, dict(scale=-.4, jitter=.2, p0=.6, split=True, read='hard', credit='soft'),
                      seed=19, mode='gain')
    x = torch.zeros((8, 45), dtype=torch.long)
    x[:, 2:32:8] = torch.tensor([15, 15, 16, 16])
    x[:, 4:32:8] = torch.tensor([39, 40, 39, 40])
    x[:, 7:32:8] = torch.tensor([55, 56, 57, 58])
    x[:, 37] = 39 + torch.arange(8) % 2
    x[:, 40] = 23 + torch.arange(8)
    x[:, 42] = 71
    x[:, 43] = 83 + torch.arange(8) // 4
    return model, x, torch.arange(8) % 4


def test_marginal_loss_and_private_direction():
    model, x, y = toy()
    log_gate, logits, _ = latent.predict_all(model, x)
    probabilities = logits.softmax(-1)[torch.arange(8)[:, None], torch.arange(4), y[:, None]]
    expected = -(log_gate.exp() * probabilities).sum(-1).log()
    loss, utilities = transfer.marginal(model, x, y)
    torch.testing.assert_close(loss, expected, atol=1e-14, rtol=0)
    torch.testing.assert_close(utilities, probabilities.log(), atol=1e-14, rtol=0)
    grouped = transfer.CueRows((x, y), np.arange(2))
    nll, means, vectors = transfer.cue_gradients(model, grouped)
    exact(nll, loss.detach().reshape(2, 4).mean(-1))
    exact(means, utilities.detach().reshape(2, 4, 4).mean(1))
    before = deepcopy(model.state_dict())
    qk = transfer.parameter_blocks(model)['qk']
    gradient = vectors['qk'][0]
    eta = .001

    def score():
        exact(model.Q[0], before['Q'][0])
        exact(model.K[0], before['K'][0])
        exact(model.V, before['V'])
        delta = torch.cat([(value - before[name][1:]).flatten() for name, value in zip(('Q', 'K'), qk, strict=True)])
        torch.testing.assert_close(delta, -eta * gradient / gradient.norm(), atol=1e-15, rtol=0)
        return transfer.marginal(model, x[:4], y[:4])[0].mean()

    after, norm, zero = transfer.intervene(qk, gradient, eta, score)
    torch.testing.assert_close(norm, torch.tensor(eta, dtype=torch.float64))
    assert not zero and after < nll[0]
    exact(model.state_dict(), before)
    unchanged, norm, zero = transfer.intervene(qk, torch.zeros_like(gradient), eta,
                                               lambda: transfer.target_means(model, grouped))
    assert zero and norm == 0
    exact(unchanged, transfer.target_means(model, grouped))
    exact(model.state_dict(), before)


def test_independent_column_split_uses_one_partition_and_keeps_cues():
    cols = 384
    rng = np.random.default_rng(11)

    def panel(cues, table_start):
        x = torch.zeros((4, cols, 45), dtype=torch.long)
        table = torch.arange(table_start, table_start + cols)
        x[:, :, 2:32:8] = torch.tensor([15, 15, 16, 16])
        x[:, :, 4:32:8] = torch.tensor([39, 40, 39, 40])
        x[:, :, 7] = 55 + table % 16
        x[:, :, 15] = 55 + table // 16 % 16
        x[:, :, 23] = 55 + table // 256
        x[:, :, 31] = 70
        ids = torch.from_numpy(np.stack([rng.permutation(np.tile(cues, cols // len(cues))) for _ in range(4)]))
        x[:, :, 42] = 71 + ids // 12
        x[:, :, 43] = 83 + ids % 12
        return dict(x=x, y=np.zeros((4, cols), dtype=int))

    panels = dict(old_seen=panel(np.arange(96), 0), old_held=panel(np.arange(96, 144), 0),
                  tail_held=panel(np.arange(96, 144), cols))
    support, source, target, seen, held, split = transfer.select_panels(panels, 29)
    _, _, _, _, _, again = transfer.select_panels(panels, 29)
    first, second = split['support_columns'], split['source_columns']
    assert len(first) == len(second) == cols // 2
    np.testing.assert_array_equal(first, again['support_columns'])
    np.testing.assert_array_equal(np.sort(np.concatenate((first, second))), np.arange(cols))
    assert not np.intersect1d(transfer.panel_keys(support[0]), transfer.panel_keys(source[0])).size
    assert not np.intersect1d(transfer.panel_keys(source[0]), transfer.panel_keys(target[0])).size
    for rows, cues in ((support, np.arange(144)), (source, seen), (target, held)):
        grouped = transfer.CueRows(rows, cues)
        assert (grouped.n >= 2).all()


def test_sae_and_pca_fit_ignore_unseen_prompts_and_preserve_rng():
    z = torch.randn(144, 32, generator=torch.Generator().manual_seed(99))
    seen = np.arange(96)
    changed = z.clone()
    changed[96:] += 50
    rng = torch.random.get_rng_state().clone()
    a, first = transfer.fit_features(z, seen, 3, 17)
    b, second = transfer.fit_features(changed, seen, 3, 17)
    exact(torch.random.get_rng_state(), rng)
    exact(first['initial'], second['initial'])
    exact(first['model'], second['model'])
    exact(a['pca_basis'], b['pca_basis'])
    exact(a['center'], z[:96].mean(0))
    exact(a['sae_values'][:96], b['sae_values'][:96])
    exact(a['random_idx'][:96], b['random_idx'][:96])
    assert a['sae_values'].dtype == a['random_values'].dtype == torch.float32
    assert not torch.equal(a['pca4'][96:], b['pca4'][96:])


def test_collect_snapshot_writes_all_histograms(tmp_path):
    model, x, y = toy()
    model = model.float()
    seen, held = np.arange(2), np.arange(2, 4)
    target_x = x.clone()
    target_x[:, 43] += 2
    target_x[:, 40] += 8
    target_x[:, 37] += 2
    target_y = (y + 4) % 16
    support_x = torch.cat((x, target_x))
    support_y = torch.cat(((y + 8) % 16, (target_y + 8) % 16))
    support_y[0] = support_y[1]
    examples = (
        transfer.CueRows((support_x, support_y), np.arange(4)),
        transfer.CueRows((x, y), seen),
        transfer.CueRows((target_x, target_y), held),
    )
    train_x = x.unsqueeze(0).repeat(transfer.data.WARM + 1, 1, 1)
    cfg = dict(sae_steps=1, seed=19, etas=[.03])
    transfer.collect_snapshot(model, train_x, 1, examples, seen, held, np.arange(transfer.CUES) % 4,
                              cfg, 7, {}, tmp_path)

    with np.load(tmp_path / 's1.npz', allow_pickle=False) as saved:
        assert saved['gain'].shape == (3, 1, 2, 2)
        np.testing.assert_array_equal(saved['source_cue'], seen)
        np.testing.assert_array_equal(saved['target_cue'], held)
        for name, words, answers in (('support', support_x, support_y), ('source', x, y),
                                     ('target', target_x, target_y)):
            np.testing.assert_array_equal(saved[name + '_n'], np.full(len(words) // 4, 4))
            for field, ids in (('answer', answers), ('alias', words[:, 40] - 23), ('item', words[:, 37] - 39)):
                expected = np.eye(16)[ids.numpy()].reshape(-1, 4, 16).mean(axis=1)
                np.testing.assert_array_equal(saved[f'{name}_{field}_hist'], expected)
        assert saved['support_answer_hist'][0, 9] == .5
    sae = torch.load(tmp_path / 's1_sae.pt', map_location='cpu', weights_only=True)
    assert sae['step'] == 1
    np.testing.assert_array_equal(sae['fit_cues'].numpy(), seen)
