import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

import qk_dose as dose


def test_nested_doses_keep_batch_marginals_and_replay_the_full_condition():
    original = torch.arange(8 * 64 * 2).reshape(8, 64, 2)
    before = original.clone()
    rng = torch.random.get_rng_state()
    keep, donors = dose.nested_orders(original, 17)
    repeated = dose.nested_orders(original, 17)
    assert all(torch.equal(a, b) for a, b in zip((keep, donors), repeated, strict=True))
    assert not torch.equal(keep, dose.nested_orders(original, 18)[0])
    assert not torch.equal(keep[0], keep[1])
    assert torch.equal(rng, torch.random.get_rng_state())
    slots = torch.arange(64).expand_as(keep)
    previous = torch.zeros_like(keep, dtype=torch.bool)
    for count in (*dose.COUNTS[:-1], 63, 64):
        replay, mapping = dose.dose_prompts(original, keep, donors, count)
        mask = keep.argsort(dim=1) < count
        assert (mask.sum(1) == count).all() and (mask | ~previous).all()
        assert torch.equal(mapping[mask], slots[mask])
        assert torch.equal(mapping.sort(dim=1).values, slots)
        assert torch.equal(replay[..., 0], original[..., 0])
        assert torch.equal(replay[..., 1], original[..., 1].gather(1, mapping))
        assert torch.equal(replay[..., 1].sort(dim=1).values, original[..., 1].sort(dim=1).values)
        if count >= 63:
            assert torch.equal(replay, original)
        previous = mask
    assert torch.equal(original, before)


def public_prompts():
    return torch.tensor([(71 + a, 83 + a // 3 * 3 + (a + shift) % 3)
                         for a in range(12) for shift in (1, 2)]).reshape(2, 12, 2)


def test_agreement_distinguishes_exact_pairs_public_edges_and_classes():
    original = public_prompts()
    graph, _, components = dose.prior.public_graph(original)
    replay = original.clone()
    replay[0, 0, 1] = 83
    replay[0, 1, 1] = 86
    result = dose.agreement(original, replay, graph, components)
    assert result['prompt_targets'] == 24
    assert result['exact_pair_matches'] == result['public_edge_matches'] == 22
    assert result['class_agreement_matches'] == 23
    assert result['class_agreement_rate'] == 23 / 24


@pytest.mark.parametrize('change', [dict(counts=[]), dict(counts=[2, 2]), dict(counts=[-1]),
                                   dict(counts=[65]), dict(workers=0), dict(workers=7),
                                   dict(modes=['aligned', 'aligned']), dict(modes=['other']),
                                   dict(worlds=[1, 1]), dict(source='../other')])
def test_reject_invalid_options(change):
    args = dose.parse_args(['dose', '--source', 'q24a', '--worlds', '173401'])
    dose.validate_options(args)
    assert tuple(args.counts) == dose.COUNTS and tuple(args.modes) == dose.MODES
    with pytest.raises(AssertionError):
        dose.validate_options(SimpleNamespace(**(vars(args) | change)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_archive_detects_input_and_manifest_changes(tmp_path):
    def check_files(root, files):
        for name, expected in files.items():
            assert sha(root / name) == expected

    u = SimpleNamespace(ROOT=tmp_path, sha=sha, registry_id=lambda name: name,
                        read=lambda path: json.loads(path.read_text()), check_files=check_files)
    root = tmp_path / 'v5' / 'source'
    root.mkdir(parents=True)
    content, manifest = root / 'config.json', root / 'manifest.json'
    content.write_text('{}')
    manifest.write_text(json.dumps(dict(id='v5/source', kind='v5_qk_run', files={'config.json': sha(content)})))
    archive = dose.st.Archive(u, 'v5/source', 'v5_qk_run')
    assert archive.file('config.json') == content
    archive.finish()
    content.write_text('{ }')
    with pytest.raises(AssertionError):
        archive.finish()
    with pytest.raises(AssertionError):
        dose.st.Archive(u, 'v5/source', 'v5_qk_run').file('config.json')
    content.write_text('{}')
    manifest.write_text(manifest.read_text() + '\n')
    with pytest.raises(AssertionError):
        archive.finish()


def test_full_dose_fit_reload_and_permuted_condition(tmp_path, monkeypatch):
    u = SimpleNamespace(sha=sha, save=lambda path, value: path.write_text(json.dumps(value)))
    telemetry = SimpleNamespace(save_state=lambda p, obj: torch.save(obj, p))
    monkeypatch.setattr(dose.prior, 'write_events', lambda directory, updates, telemetry: {'steps': len(updates)})
    original = public_prompts()
    keep, donors = dose.nested_orders(original, 17)
    prompts, _ = dose.dose_prompts(original, keep, donors, original.shape[1])
    rng = torch.Generator().manual_seed(41)
    A, B = (torch.randn(12, 5, generator=rng) for _ in range(2))
    spec, seed = dict(kind='causal', rate=.02, temperature=.4, coef=.8), 13
    expected, expected_optimizer, _ = dose.prior.fit(original, A, B, spec, seed)
    trained, aligned, fitted = dose.fit_prior(tmp_path, dict(prior=spec, seed=seed), prompts, A, B, telemetry, u)
    assert fitted['auxiliary_targets'] == 24
    assert fitted['step_seconds'] > 0
    assert fitted['file_sha256'] == sha(tmp_path / 'prior_v1.pt')
    assert dose.prior.condition_hash(trained.A, trained.B) == dose.prior.condition_hash(expected.A, expected.B)
    assert dose.prior.condition_hash(*aligned) == dose.prior.condition_hash(*dose.prior.condition_tables(A, B, expected, spec))
    saved = torch.load(tmp_path / 'prior_v1.pt', weights_only=True)
    torch.testing.assert_close(saved['optimizer'], expected_optimizer.state_dict(), atol=0, rtol=0)
    permuted, transform = dose.condition_for_mode('permuted', SimpleNamespace(A=A, B=B), trained,
                                                 aligned, spec, original, seed)
    assert transform['seed'] == seed + dose.prior.RELABEL_SEED_OFFSET
    assert dose.prior.condition_hash(*permuted) != dose.prior.condition_hash(*aligned)
    for key, before, after in zip(('p_a', 'p_b'), aligned, permuted, strict=True):
        order = transform[key]
        assert sorted(order) == list(range(12))
        torch.testing.assert_close(after, before[order], atol=0, rtol=0)


def test_start_verification_allows_new_gate_scores_but_rejects_private_top1():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        warm = dose.st.core.Head(device='cpu')
    reference, _ = dose.ar.agg.fork(warm, 7, parts='q')
    model, _ = dose.ar.new_arm(warm, reference, 7, dose.ARM, init=dose.INIT)
    x = torch.zeros(4, 1, 45, dtype=torch.long)
    x[..., 2:32:8] = 15
    x[..., 4:32:8] = 39
    x[..., 7:32:8] = torch.arange(55, 59)
    x[..., 37], x[..., 40], x[..., 42], x[..., 43] = 39, 23, 71, 83
    panels = {'old_seen': {'x': x}}
    with torch.no_grad():
        reference.gate.head.weight.zero_()
        reference.gate.head.bias.copy_(torch.tensor([3., 0., 0., 0.]))
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(torch.tensor([2., 0., 0., 0.]))
    dose.verify_start(reference, model, panels)
    with torch.no_grad():
        model.gate.head.bias[1] = 4.
    with pytest.raises(AssertionError, match='public Top-1'):
        dose.verify_start(reference, model, panels)
