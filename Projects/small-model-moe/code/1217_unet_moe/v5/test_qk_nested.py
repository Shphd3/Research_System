import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import qk_prior as prior

SPEC = dict(kind='causal', rate=.02, temperature=.2, coef=.6)


def prompts():
    generator = torch.Generator().manual_seed(32)
    left, right = (torch.randperm(12, generator=generator).reshape(4, 3) for _ in range(2))
    pairs = torch.tensor([(71 + int(a), 83 + int(b))
                          for aa, bb in zip(left, right, strict=True)
                          for i, a in enumerate(aa) for j, b in enumerate(bb) if i != j])
    return pairs.repeat(16, 1).reshape(6, 64, 2)


def tables():
    generator = torch.Generator().manual_seed(19)
    return tuple(torch.randn(12, 5, generator=generator, dtype=torch.float64) for _ in range(2))


def test_twenty_draws_preserve_or_relabel_the_observed_graph():
    x = prompts()
    graph, counts, components = prior.public_graph(x)
    assert len(components) == 4 and graph.sum().item() == 24 and counts.sum().item() == x.numel() // 2
    identity = torch.arange(12)
    overlaps = set()
    draws = set()
    rng = torch.get_rng_state().clone()
    for seed in range(20):
        for kind in prior.RELABEL_KINDS:
            a, b, _, _ = prior.relabeling(x, kind, seed)
            for perm in (a, b):
                assert torch.equal(perm.sort().values, identity)
            changed = graph[a[:, None], b]
            if kind == 'isomorphic':
                assert (a != identity).all() and (b != identity).all()
                assert torch.equal(graph, changed)
                draws.add(tuple(a.tolist()))
            else:
                overlaps.add(int((graph & changed).sum()))
                repeat_a, repeat_b, _, _ = prior.relabeling(x, kind, seed)
                assert torch.equal(a, repeat_a) and torch.equal(b, repeat_b)
    assert len(draws) > 1 and len(overlaps) > 1
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize('kind', prior.RELABEL_KINDS)
def test_non_graph_is_rejected(kind):
    ids = torch.arange(12)
    # A single 24-cycle meets the degree and edge-count requirements.
    pairs = torch.stack((71 + ids.repeat_interleave(2),
                         83 + torch.stack((ids, (ids + 1) % 12), dim=1).flatten()), dim=1)
    with pytest.raises(AssertionError, match='six-cycle'):
        prior.relabeling(pairs[None], kind, 19)
    with pytest.raises(AssertionError, match='degree two'):
        prior.relabeling(pairs[None, :-1], kind, 19)


@pytest.mark.parametrize('kind', prior.RELABEL_KINDS)
def test_replay_matches_causal_training_and_reloads_applied_rows(kind, tmp_path, monkeypatch):
    x, (A, B) = prompts(), tables()
    spec = dict(SPEC, kind=kind)
    prior.validate_spec(spec)
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    u = SimpleNamespace(sha=sha, digest=lambda a: hashlib.sha256(a.tobytes()).hexdigest(),
                        save=lambda path, value: path.write_text(json.dumps(value)))
    telemetry = SimpleNamespace(save_state=lambda path, value: torch.save(value, path))
    monkeypatch.setattr(prior, 'write_events', lambda directory, updates, telemetry: {'steps': len(updates)})
    causal, opt, causal_log = prior.fit(x, A, B, SPEC, 19)
    old_ab = prior.condition_tables(A, B, causal, SPEC)
    directory = tmp_path / kind
    applied, report = prior.save_replay(directory, dict(world=1, seed=19, prior=spec), x, A, B, telemetry, u)
    with np.load(directory / 'updates.npz', allow_pickle=False) as updates:
        for key in ('loss', 'accuracy', 'grad_norm_A', 'grad_norm_B', 'lr', 'step', 'targets'):
            np.testing.assert_array_equal(updates[key], [row[key] for row in causal_log])
    saved = torch.load(directory / 'prior_v1.pt', weights_only=True)
    torch.testing.assert_close(saved['model'], causal.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(saved['optimizer']['state'], opt.state_dict()['state'], rtol=0, atol=0)
    assert saved['optimizer']['param_groups'] == opt.state_dict()['param_groups']
    assert saved['condition_init_sha256'] == prior.condition_hash(*applied)
    metadata = report['relabeling']
    assert sha(directory / metadata['file']) == metadata['sha256']
    reloaded = prior.Tables(A, B)
    reloaded.load_state_dict(saved['model'], strict=True)
    torch.testing.assert_close(prior.condition_tables(A, B, reloaded, spec, prompts=x, seed=19), applied, rtol=0, atol=0)
    for key, value, original in zip(('A', 'B'), applied, old_ab, strict=True):
        perm = torch.tensor(metadata['p_' + key.lower()])
        assert torch.equal(saved['condition'][key], value) and torch.equal(value, original[perm])
        torch.testing.assert_close(value.norm(dim=1).sort().values, original.norm(dim=1).sort().values, rtol=0, atol=0)
    with np.load(directory / metadata['file'], allow_pickle=False) as artifact:
        assert metadata['retained_edges'] == int((artifact['public_graph'] & artifact['renamed_graph']).sum())
        assert metadata['changed_edges'] == 24 - metadata['retained_edges']
        assert artifact['public_pair_counts'].sum() == artifact['renamed_pair_counts'].sum() == x.numel() // 2
        for stage in ('trained', 'applied'):
            scores = metadata['scores'][stage]
            assert np.isfinite(artifact[stage + '_renamed_logits']).all()
            assert scores['ce'] == pytest.approx(scores['renamed_ce'], abs=1e-12)
            assert scores['accuracy'] == scores['renamed_accuracy']
