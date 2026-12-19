"""CPU unit tests for selective phase-2 updates in select_updates and ResidualBranch."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from contrast_route import ContrastRoute
from residual_branch import ResidualBranch, decode, restore_parent
from select_updates import (
    MATRICES,
    PHASES,
    ROUTE_CONTEXT,
    ROUTE_LOCAL,
    STORE,
    STRENGTH,
    activate,
    audit_changes,
    selection,
)

SMALL_KW = dict(vocab=37, dim=32, layers=2, heads=4, span=16, rank=16)
PARENTS = (
    "contrast_sphere_100_25_exp_event_4_128_gridpast1",
    "contrast_sphere_100_25_exp_err_4_128_gridpast1",
)

_B = MATRICES
_Q = ROUTE_LOCAL | ROUTE_CONTEXT
_C = STRENGTH
_W = STORE
_HEAD = _B | _Q | _C | _W


def _expected_trainable(all_names: frozenset[str], phase: str) -> frozenset[str]:
    table = {
        "pair": _B | _Q,
        "matrices": _B,
        "route": _Q,
        "vocabulary": _W,
        "gain": _C,
        "state": _W | _C,
        "localmap": _B | ROUTE_LOCAL,
        "ctxmap": _B | ROUTE_CONTEXT,
        "localonly": ROUTE_LOCAL,
        "contextonly": ROUTE_CONTEXT,
        "headpart": _HEAD,
        "qgain": _Q | _C,
        "mgain": _B | _C,
        "allbutq": all_names - _Q,
        "allbutb": all_names - _B,
        "trunk": all_names - _HEAD,
    }
    return table[phase]


def _sample_xy(batch: int, seq_len: int, vocab: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(1, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


@pytest.mark.parametrize("parent", PARENTS)
@pytest.mark.parametrize("phase", PHASES)
def test_every_phase_both_parents_parity_grads_and_audit(parent: str, phase: str) -> None:
    child_arm = f"delta_{phase}_factor_innovation_tanh_248_8_100_{parent}"
    torch.manual_seed(148)
    parent_m = ContrastRoute(parent, **SMALL_KW)
    torch.manual_seed(148)
    child_m = ResidualBranch(child_arm, **SMALL_KW)

    # No extension, no extra parameters, bitwise weight/buffer/prediction parity with parent.
    assert child_m.extension is None
    assert child_m.arm == child_arm and child_m.parent_arm == parent and child_m.phase == phase
    assert list(child_m.state_dict().keys()) == list(parent_m.state_dict().keys())
    for name, val in parent_m.state_dict().items():
        assert torch.equal(child_m.state_dict()[name], val), f"State mismatch on {name}"

    x, y = _sample_xy(3, 10, SMALL_KW["vocab"], seed=19)
    with torch.no_grad():
        p_out = parent_m.predict(x)
        c_out = child_m.predict(x)
    for a, b in zip(p_out, c_out):
        if a is None:
            assert b is None
        else:
            assert torch.equal(a, b)

    # Exact selection and requires_grad mask.
    all_names = frozenset(n for n, _ in child_m.named_parameters())
    expected = _expected_trainable(all_names, phase)
    got = selection(child_m, phase)
    assert got == expected
    for name, p in child_m.named_parameters():
        assert p.requires_grad == (name in expected)

    # Snapshot before update; audit accepts unchanged trainable parameters.
    before = {k: v.detach().clone() for k, v in child_m.state_dict().items()}
    pre_report = audit_changes(child_m, before, phase)
    assert pre_report["trainable_numel"] == sum(
        p.numel() for n, p in child_m.named_parameters() if n in expected
    )
    for name, entry in pre_report["parameters"].items():
        assert entry["abs_change"] == 0.0

    # Backward: strictly only selected parameters receive gradients.
    child_m.zero_grad(set_to_none=True)
    loss = child_m(x, y).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in child_m.named_parameters():
        if name in expected:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/bad grad on {name}"
        else:
            assert p.grad is None, f"Frozen param {name} received gradient in phase={phase}"

    # One SGD step on trainable parameters, then verify bitwise audit report.
    trainable_params = [p for p in child_m.parameters() if p.requires_grad]
    torch.optim.SGD(trainable_params, lr=0.05).step()

    report = audit_changes(child_m, before, phase)
    assert report["phase"] == phase
    assert set(report["trainable_names"]) == expected
    assert report["trainable_numel"] == sum(p.numel() for p in trainable_params)

    for name, entry in report["parameters"].items():
        assert entry["trainable"] == (name in expected)
        if name not in expected:
            assert entry["abs_change"] == 0.0
        init_is_zero = before[name].double().norm().item() == 0.0
        if init_is_zero:
            assert entry["rel_change"] is None
        else:
            assert entry["rel_change"] is not None and entry["rel_change"] >= 0.0
    for zname in ("operator_both.weight", "operator_both.bias", "query_write_a", "query_write_b"):
        assert report["parameters"][zname]["rel_change"] is None
    assert report["parameters"]["operator_a"]["rel_change"] is not None


def test_audit_changes_rejects_tampered_frozen_param_buffer_and_mismatches() -> None:
    parent = PARENTS[0]
    m = ResidualBranch(f"delta_pair_factor_innovation_tanh_248_8_100_{parent}", **SMALL_KW)
    m.register_buffer("audit_sentinel_buf", torch.tensor([1.0, 2.0, 3.0]))
    before = {k: v.detach().clone() for k, v in m.state_dict().items()}

    # 1. Tampering with a frozen parameter fails closed.
    with torch.no_grad():
        m.salient_u.add_(1e-6)
    with pytest.raises(ValueError, match="Frozen state mutated"):
        audit_changes(m, before, "pair")
    with torch.no_grad():
        m.salient_u.copy_(before["salient_u"])

    # 2. Tampering with a buffer fails closed.
    with torch.no_grad():
        m.audit_sentinel_buf[0] += 1e-6
    with pytest.raises(ValueError, match="buffer"):
        audit_changes(m, before, "pair")
    with torch.no_grad():
        m.audit_sentinel_buf.copy_(before["audit_sentinel_buf"])

    # 3. Wrong requires_grad flag fails closed.
    m.salient_u.requires_grad_(True)
    with pytest.raises(ValueError, match="requires_grad"):
        audit_changes(m, before, "pair")
    m.salient_u.requires_grad_(False)

    # 4. Missing/extra key or shape/dtype mismatch in before_state fails closed.
    bad_missing = {k: v for k, v in before.items() if k != "operator_a"}
    with pytest.raises(ValueError, match="key mismatch"):
        audit_changes(m, bad_missing, "pair")

    bad_extra = dict(before, stray=torch.zeros(1))
    with pytest.raises(ValueError, match="key mismatch"):
        audit_changes(m, bad_extra, "pair")

    bad_dtype = dict(before, operator_a=before["operator_a"].to(torch.float16))
    with pytest.raises(ValueError, match="State mismatch"):
        audit_changes(m, bad_dtype, "pair")

    # 5. Non-finite trainable parameter fails closed.
    with torch.no_grad():
        m.operator_a.fill_(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        audit_changes(m, before, "pair")


def test_tied_weights_canonical_audit_counts_once_and_rejects_alias_tampering() -> None:
    parent = PARENTS[0]
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=41)

    # 1. Trainable tied weights (trunk): lm_head.weight is tied to tok_emb.weight.
    m_trunk = ResidualBranch(f"delta_trunk_factor_innovation_tanh_248_8_100_{parent}", **SMALL_KW)
    assert m_trunk.lm_head.weight is m_trunk.tok_emb.weight
    raw_names = [n for n, _ in m_trunk.named_parameters(remove_duplicate=False)]
    dedup_names = [n for n, _ in m_trunk.named_parameters()]
    assert "tok_emb.weight" in dedup_names and "lm_head.weight" in raw_names
    assert "lm_head.weight" not in dedup_names

    before_t = {k: v.detach().clone() for k, v in m_trunk.state_dict().items()}
    m_trunk.zero_grad(set_to_none=True)
    m_trunk(x, y).mean().backward()
    torch.optim.SGD([p for p in m_trunk.parameters() if p.requires_grad], lr=0.05).step()

    report_t = audit_changes(m_trunk, before_t, "trunk")
    unique_total = sum(p.numel() for p in m_trunk.parameters())
    assert report_t["trainable_numel"] + report_t["frozen_numel"] == unique_total
    assert report_t["trainable_numel"] == sum(p.numel() for p in m_trunk.parameters() if p.requires_grad)
    assert "tok_emb.weight" in report_t["parameters"]
    assert "lm_head.weight" not in report_t["parameters"]
    assert report_t["parameters"]["tok_emb.weight"]["abs_change"] > 0.0

    # Tampering with either alias in before_state fails closed even when canonical is trainable.
    bad_alias_before = {k: v.clone() for k, v in before_t.items()}
    bad_alias_before["lm_head.weight"] = bad_alias_before["lm_head.weight"] + 1e-6
    with pytest.raises(ValueError, match="Tied parameter alias mismatch"):
        audit_changes(m_trunk, bad_alias_before, "trunk")

    bad_canon_before = {k: v.clone() for k, v in before_t.items()}
    bad_canon_before["tok_emb.weight"] = bad_canon_before["tok_emb.weight"] + 1e-6
    with pytest.raises(ValueError, match="Tied parameter alias mismatch"):
        audit_changes(m_trunk, bad_canon_before, "trunk")

    # 2. Frozen tied weights (pair): tampering via either alias fails closed.
    m_pair = ResidualBranch(f"delta_pair_factor_innovation_tanh_248_8_100_{parent}", **SMALL_KW)
    before_p = {k: v.detach().clone() for k, v in m_pair.state_dict().items()}
    report_p = audit_changes(m_pair, before_p, "pair")
    assert report_p["trainable_numel"] + report_p["frozen_numel"] == unique_total

    with torch.no_grad():
        m_pair.lm_head.weight.add_(1e-6)
    with pytest.raises(ValueError, match="Frozen state mutated"):
        audit_changes(m_pair, before_p, "pair")
    with torch.no_grad():
        m_pair.lm_head.weight.copy_(before_p["lm_head.weight"])

    # Untying and mutating only the secondary alias fails closed.
    m_pair.lm_head.weight = nn.Parameter(before_p["lm_head.weight"].clone() + 1e-6, requires_grad=False)
    with pytest.raises(ValueError, match="Frozen state mutated"):
        audit_changes(m_pair, before_p, "pair")


def test_invalid_arms_and_degenerate_models_rejected() -> None:
    parent = PARENTS[0]
    for bad_arm in (
        f"delta_unknown_factor_innovation_tanh_248_8_100_{parent}",
        f"delta_pair_full_innovation_tanh_248_8_100_{parent}",
        f"delta_pair_factor_event_tanh_248_8_100_{parent}",
        f"delta_pair_factor_innovation_relu_248_8_100_{parent}",
        f"delta_pair_factor_innovation_tanh_64_8_100_{parent}",
        f"delta_pair_factor_innovation_tanh_248_4_100_{parent}",
        f"delta_pair_factor_innovation_tanh_248_8_50_{parent}",
        "delta_pair_factor_innovation_tanh_248_8_100_contrast_sphere_100_25_sig_event_4_128_gridpast1",
        "delta_pair_factor_innovation_tanh_248_8_100_contrast_sphere_100_25_exp_free_4_128_gridpast1",
        "delta_pair_factor_innovation_tanh_248_8_100_contrast_sphere_100_25_exp_adaptive_4_128_gridpast1",
        "delta_pair_factor_innovation_tanh_248_8_100_contrast_sphere_100_25_exp_event_2_128_gridpast1",
        "delta_pair_factor_innovation_tanh_248_8_100_contrast_sphere_100_25_exp_event_4_64_gridpast1",
        "delta_pair_factor_innovation_tanh_248_8_100_contrast_bad_100_25_exp_event_4_128_gridpast1",
    ):
        with pytest.raises(ValueError):
            decode(bad_arm)
        with pytest.raises(ValueError):
            ResidualBranch(bad_arm, **SMALL_KW)

    # Degenerate module missing family members fails closed.
    tiny = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="missing required parameter"):
        selection(tiny, "pair")
    with pytest.raises(ValueError, match="missing required parameter"):
        activate(tiny, "trunk")

    # Module with all family params but no trunk fails closed.
    no_trunk = nn.Module()
    for name in _HEAD:
        if "." in name:
            mod_name, attr = name.split(".", 1)
            sub = getattr(no_trunk, mod_name, None)
            if sub is None:
                sub = nn.Module()
                setattr(no_trunk, mod_name, sub)
            setattr(sub, attr, nn.Parameter(torch.zeros(1)))
        else:
            setattr(no_trunk, name, nn.Parameter(torch.zeros(1)))
    with pytest.raises(ValueError, match="no trunk parameters"):
        selection(no_trunk, "pair")

    # Model with an extension present is rejected by selection().
    legacy_locked = ResidualBranch(
        f"delta_locked_factor_innovation_tanh_248_8_100_{parent}", **SMALL_KW
    )
    with pytest.raises(ValueError, match="extension"):
        selection(legacy_locked, "pair")


def test_legacy_four_phases_preserved() -> None:
    old_parent = "contrast_sphere_100_25_sig_err_4_16_gridpast1"
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=73)
    for phase in ("locked", "all", "reset", "simultaneous"):
        arm = f"delta_{phase}_full_innovation_tanh_4_8_50_{old_parent}"
        m = ResidualBranch(arm, **SMALL_KW)
        if phase == "reset":
            assert m.extension is None
            assert all(p.requires_grad for p in m.parameters())
        else:
            assert m.extension is not None
            if phase == "locked":
                assert all(
                    p.requires_grad == n.startswith("extension.")
                    for n, p in m.named_parameters()
                )
            else:
                assert all(p.requires_grad for p in m.parameters())
        m.zero_grad(set_to_none=True)
        m(x, y).mean().backward()
        if phase == "locked":
            assert m.operator_a.grad is None
            assert m.extension.bank.grad is not None and m.extension.bank.grad.norm() > 0.0
        else:
            assert m.operator_a.grad is not None and m.operator_a.grad.norm() > 0.0


def test_restore_parent_validates_selective_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import util

    parent = PARENTS[0]
    torch.manual_seed(201)
    saved_parent = ContrastRoute(parent, **SMALL_KW)
    with torch.no_grad():
        saved_parent.operator_a.add_(0.123)

    rel_dir = tmp_path / "fake_parent"
    rel_dir.mkdir()
    manifest_path = rel_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"ok": True}) + "\n")
    ckpt_path = rel_dir / "final.pt"
    torch.save(
        {
            "tokens": 65536 * 35,
            "config": {
                "dataset_sha256": "deadbeef",
                "arch": {"arm": "risk_all_10_" + parent},
                "seed": 7,
                "data_seed": 11,
                "epochs": 1,
            },
            "model": saved_parent.state_dict(),
        },
        ckpt_path,
    )

    monkeypatch.setattr(util, "ROOT", tmp_path)
    cfg = {
        "parent_release": "fake_parent",
        "parent_digest": util.sha(manifest_path),
        "parent_file": util.sha(ckpt_path),
        "parent_tokens": 65536 * 35,
        "dataset_sha256": "deadbeef",
        "seed": 7,
        "data_seed": 11,
    }

    torch.manual_seed(999)
    child = ResidualBranch(f"delta_pair_factor_innovation_tanh_248_8_100_{parent}", **SMALL_KW)
    restore_parent(child, cfg)
    for k, v in saved_parent.state_dict().items():
        assert torch.equal(child.state_dict()[k], v)

    # Corrupted requires_grad is caught by restore_parent.
    child.salient_u.requires_grad_(True)
    with pytest.raises(AssertionError):
        restore_parent(child, cfg)
