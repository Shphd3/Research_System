"""Standalone CPU unit tests for e117_roles."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from e117_roles import TopKSAE, assign, capture, load_dict, match, read_roles


def _write_nested_fit(
    path: Path,
    fine_id,
    common_id,
    cf: np.ndarray,
    cg: np.ndarray,
    groups,
    fakes=None,
    extra_rows: int = 4,
    include_eval: bool = True,
) -> None:
    fine_id = np.asarray(fine_id, dtype=np.int64)
    common_id = np.asarray(common_id, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    n = len(fine_id) + len(common_id)
    additive = np.ones((n + extra_rows, 6), dtype=np.float64)
    for i, g in enumerate(groups):
        additive[i, g] = -1.0
    if fakes is None:
        fakes = (groups + 1) % 6
    else:
        fakes = np.asarray(fakes, dtype=np.int64)

    payload = dict(
        fine_id=fine_id,
        common_id=common_id,
        cf=np.asarray(cf, dtype=np.int64),
        cg=np.asarray(cg, dtype=np.int64),
        group=groups,
        fake=fakes,
        additive=additive,
    )
    if include_eval:
        payload.update(
            eval_f=np.ones(len(fine_id), dtype=np.int64),
            eval_g=np.ones(len(common_id), dtype=np.int64),
            eval_joint=np.zeros(len(fine_id), dtype=np.int64),
            eval_expected=np.zeros(len(fine_id), dtype=np.float64),
            doc_f=np.zeros(4, dtype=np.int64),
            rotation=np.arange(8, dtype=np.int32),
        )
    np.savez(path, **payload)


def test_read_roles_forbids_eval_fields() -> None:
    with tempfile.TemporaryDirectory() as td:
        npz_path = Path(td) / "nested_fit.npz"
        cf = np.arange(1024, dtype=np.int64) + 10
        cg = np.arange(1024, dtype=np.int64) + 20
        _write_nested_fit(
            npz_path,
            fine_id=[5, 12, 7],
            common_id=[7, 20],
            cf=cf,
            cg=cg,
            groups=[0, 3, 5, 2, 1],
            include_eval=True,
        )

        allowed = {"fine_id", "common_id", "cf", "cg", "group", "fake", "additive"}
        accessed: list[str] = []
        real_load = np.load

        class _SpyNpz:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return self._inner.__exit__(exc_type, exc, tb)

            @property
            def files(self):
                raise AssertionError("read_roles must not inspect npz.files")

            def __getitem__(self, key):
                accessed.append(key)
                if key not in allowed:
                    raise AssertionError(f"forbidden npz key accessed: {key}")
                return self._inner[key]

        with mock.patch.object(
            np, "load", side_effect=lambda p, *a, **kw: _SpyNpz(real_load(p, *a, **kw))
        ):
            roles = read_roles(npz_path)

        assert set(accessed) == allowed
        assert len(accessed) == len(allowed)
        assert set(roles.keys()) == allowed | {"role", "side", "count", "effect"}
        assert roles["effect"].shape == (5, 6)

        bad_group_path = Path(td) / "bad_group.npz"
        _write_nested_fit(
            bad_group_path,
            fine_id=[5, 12],
            common_id=[7],
            cf=cf,
            cg=cg,
            groups=[0, 1, 2],
        )
        with np.load(bad_group_path) as f:
            bad_payload = {k: f[k] for k in f.files}
        bad_payload["group"] = np.array([1, 1, 2], dtype=np.int64)
        np.savez(bad_group_path, **bad_payload)
        try:
            read_roles(bad_group_path)
        except AssertionError:
            pass
        else:
            raise AssertionError("expected argmin assertion failure")


def test_read_roles_order_ties_conflict_and_mutual_exclusion() -> None:
    with tempfile.TemporaryDirectory() as td:
        npz_path = Path(td) / "nested_fit.npz"
        cf = np.zeros(1024, dtype=np.int64)
        cg = np.zeros(1024, dtype=np.int64)

        fine_id = np.array([20, 10, 30, 15, 7], dtype=np.int64)
        common_id = np.array([7, 10, 40, 25], dtype=np.int64)

        cf[20] = 100
        cf[10] = 100
        cf[30] = 50
        cf[15] = 100
        cf[7] = 200

        cg[7] = 500
        cg[10] = 300
        cg[40] = 300
        cg[25] = 300

        groups = np.array([0, 1, 2, 3, 4, 5, 4, 3, 2], dtype=np.int64)
        _write_nested_fit(npz_path, fine_id, common_id, cf, cg, groups)

        roles = read_roles(npz_path)

        assert np.array_equal(roles["fine_id"], fine_id)
        assert np.array_equal(roles["common_id"], common_id)
        assert np.array_equal(roles["side"], [0, 0, 0, 0, 0, 1, 1, 1, 1])
        assert np.array_equal(
            roles["count"], [100, 100, 50, 100, 200, 500, 300, 300, 300]
        )
        # F sorted by (count, raw_id): (50,30)->0, (100,10)->1, (100,15)->0, (100,20)->1, (200,7)->0
        # G sorted by (count, raw_id): (300,10)->0, (300,25)->1, (300,40)->0, (500,7)->1
        assert np.array_equal(roles["role"], [1, 1, 0, 0, 0, 1, 0, 0, 1])
        assert roles["effect"].shape == (9, 6)
        assert np.array_equal(np.argmin(roles["effect"], axis=1), groups)

        for s in (0, 1):
            side_mask = roles["side"] == s
            donors = set(np.flatnonzero(side_mask & (roles["role"] == 0)).tolist())
            recips = set(np.flatnonzero(side_mask & (roles["role"] == 1)).tolist())
            assert donors.isdisjoint(recips)
            assert donors | recips == set(np.flatnonzero(side_mask).tolist())
            assert abs(len(donors) - len(recips)) <= 1


def test_assign_conflict_ownership_strongest_and_ties() -> None:
    with tempfile.TemporaryDirectory() as td:
        npz_path = Path(td) / "nested_fit.npz"
        cf = np.zeros(1024, dtype=np.int64)
        cg = np.zeros(1024, dtype=np.int64)

        fine_id = np.array([7, 12, 20, 30], dtype=np.int64)
        common_id = np.array([7, 12], dtype=np.int64)
        cf[7], cf[12], cf[20], cf[30] = 10, 20, 30, 40
        cg[7], cg[12] = 200, 100

        _write_nested_fit(npz_path, fine_id, common_id, cf, cg, [0, 1, 2, 3, 4, 5])
        roles = read_roles(npz_path)

        # roles["role"]: F gids 0..3 -> [0, 1, 0, 1]; G gids 4..5 -> [1, 0]
        assert np.array_equal(roles["role"], [0, 1, 0, 1, 1, 0])
        assert np.array_equal(roles["side"], [0, 0, 0, 0, 1, 1])

        picked_f = np.array(
            [
                [1, 0, 2],      # pos 0: strongest 0.7 is recip(1), 2nd 0.5 is donor(0) -> donor=-1
                [-1, 2, -1],    # pos 1: unselected 9.9 ignored, selected donor(2) wins
                [0, 1, -1],     # pos 2: non-positive values ignored
                [2, 1, 3],      # pos 3: exact tie 0.6 -> smallest gid 1 (recip)
                [0, -1, -1],    # pos 4: raw 7 on F (gid 0, donor)
                [-1, -1, -1],   # pos 5: none selected
            ],
            dtype=np.int64,
        )
        val_f = np.array(
            [
                [0.7, 0.5, 0.2],
                [9.9, 0.4, 0.0],
                [0.0, -0.5, 0.0],
                [0.6, 0.6, 0.6],
                [0.2, 0.0, 0.0],
                [1.0, 2.0, 3.0],
            ],
            dtype=np.float32,
        )
        picked_g = np.array(
            [
                [-1, -1, -1],   # pos 0: none
                [4, 5, -1],     # pos 1: gid 5 (donor, 0.8) > gid 4 (recip, 0.3)
                [5, -1, -1],    # pos 2: zero activation
                [5, 4, -1],     # pos 3: exact tie 0.6 -> smallest gid 4 (recip)
                [4, -1, -1],    # pos 4: raw 7 on G (gid 4, recip)
                [-1, -1, -1],   # pos 5: none
            ],
            dtype=np.int64,
        )
        val_g = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.3, 0.8, 0.0],
                [0.0, 0.0, 0.0],
                [0.6, 0.6, 0.0],
                [0.9, 0.0, 0.0],
                [1.0, 2.0, 3.0],
            ],
            dtype=np.float32,
        )
        obs = {
            "val_F": val_f,
            "val_G": val_g,
            "picked": np.concatenate((picked_f, picked_g), axis=1),
            "target": np.arange(6, dtype=np.int64),
        }

        f_donor = assign(obs, roles, 0, 0)
        f_recip = assign(obs, roles, 0, 1)
        g_donor = assign(obs, roles, 1, 0)
        g_recip = assign(obs, roles, 1, 1)

        assert f_donor.dtype == np.int64 and f_recip.dtype == np.int64
        assert g_donor.dtype == np.int64 and g_recip.dtype == np.int64

        assert np.array_equal(f_donor, [-1, 2, -1, -1, 0, -1])
        assert np.array_equal(f_recip, [1, -1, -1, 1, -1, -1])
        assert np.array_equal(g_donor, [-1, 5, -1, -1, -1, -1])
        assert np.array_equal(g_recip, [-1, -1, -1, 4, 4, -1])

        assert np.array_equal(assign(obs, roles, "F", 0), f_donor)
        assert np.array_equal(assign(obs, roles, "F", 1), f_recip)
        assert np.array_equal(assign(obs, roles, "G", 0), g_donor)
        assert np.array_equal(assign(obs, roles, "G", 1), g_recip)

        assert not np.any((f_donor >= 0) & (f_recip >= 0))
        assert not np.any((g_donor >= 0) & (g_recip >= 0))

        obs_mut = dict(obs, target=np.full(6, 999, dtype=np.int64))
        assert np.array_equal(assign(obs_mut, roles, 0, 0), f_donor)
        assert np.array_equal(assign(obs_mut, roles, 1, 1), g_recip)


def test_empty_sets() -> None:
    with tempfile.TemporaryDirectory() as td:
        cf = np.arange(1024, dtype=np.int64)
        cg = np.arange(1024, dtype=np.int64)

        # Case 1: empty F, non-empty G
        p1 = Path(td) / "empty_f.npz"
        _write_nested_fit(p1, [], [3, 9], cf, cg, [2, 4])
        r1 = read_roles(p1)
        assert np.array_equal(r1["side"], [1, 1])
        assert np.array_equal(r1["role"], [0, 1])

        obs1 = {
            "val_F": np.ones((4, 2), dtype=np.float32),
            "val_G": np.array([[0.5, 0.1], [0.2, 0.9], [0.0, 0.0], [0.3, 0.0]], dtype=np.float32),
            "picked": np.array(
                [[-1, -1, 0, 1], [-1, -1, 0, 1], [-1, -1, 0, -1], [-1, -1, -1, -1]],
                dtype=np.int64,
            ),
            "weights": np.tile(np.array([[0.7, 0.3, 0.0, 0.0]], dtype=np.float32), (4, 1)),
        }
        assert np.array_equal(assign(obs1, r1, 0, 0), [-1, -1, -1, -1])
        assert np.array_equal(assign(obs1, r1, 0, 1), [-1, -1, -1, -1])
        assert np.array_equal(assign(obs1, r1, 1, 0), [0, -1, -1, -1])
        assert np.array_equal(assign(obs1, r1, 1, 1), [-1, 1, -1, -1])

        # Case 2: both F and G empty
        p2 = Path(td) / "empty_both.npz"
        _write_nested_fit(p2, [], [], cf, cg, [])
        r2 = read_roles(p2)
        assert r2["role"].shape == (0,)
        assert r2["side"].shape == (0,)
        assert r2["count"].shape == (0,)
        assert r2["effect"].shape == (0, 6)

        obs2 = {
            "val_F": np.ones((3, 2), dtype=np.float32),
            "val_G": np.ones((3, 2), dtype=np.float32),
            "picked": np.full((3, 4), -1, dtype=np.int64),
            "weights": np.tile(np.array([[0.6, 0.4, 0.0, 0.0]], dtype=np.float32), (3, 1)),
        }
        ids2 = assign(obs2, r2, 0, 0)
        assert ids2.dtype == np.int64 and np.array_equal(ids2, [-1, -1, -1])
        labels2, counts2 = match(obs2, ids2, r2)
        assert np.array_equal(labels2, [-1, -1, -1])
        assert counts2.shape == (4, 4, 6) and np.all(counts2 == 0)

        # Case 3: non-empty ids, but every stratum has zero capacity (missing group 5)
        ids3 = np.array([0, 0, 1, 1], dtype=np.int64)
        labels3, counts3 = match(obs1, ids3, r1)
        assert np.array_equal(labels3, [-1, -1, -1, -1])
        assert counts3[0, 1, 2] == 2 and counts3[0, 1, 4] == 2
        assert counts3.sum() == 4


def test_match_stratification_balance_cap_ties_seed_and_target_invariance() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "roles.npz"
        cf = np.arange(1024, dtype=np.int64) + 1
        cg = np.arange(1024, dtype=np.int64) + 1
        _write_nested_fit(
            p,
            fine_id=np.arange(6, dtype=np.int64),
            common_id=[],
            cf=cf,
            cg=cg,
            groups=np.arange(6, dtype=np.int64),
            fakes=np.arange(5, -1, -1, dtype=np.int64),
        )
        roles = read_roles(p)

        weight_rows: list[list[float]] = []
        id_rows: list[int] = []

        def add_stratum(w: list[float], per_group: list[int]) -> None:
            for g, cnt in enumerate(per_group):
                for _ in range(cnt):
                    weight_rows.append(w)
                    id_rows.append(g)

        # (0, 1): min=25 -> capped at 24 per group
        add_stratum([0.7, 0.3, 0.0, 0.0], [30, 28, 25, 40, 26, 27])
        # (1, 0): reversed order, min=2 -> 2 per group
        add_stratum([0.3, 0.7, 0.0, 0.0], [3, 5, 4, 2, 6, 3])
        # (2, 3): exact tie for top-1/top-2 -> smaller expert index first (2, 3), min=1
        add_stratum([0.0, 0.0, 0.5, 0.5], [2, 1, 3, 2, 1, 4])
        # (0, 2): tie for 2nd place -> smaller expert index (0, 2), zero-capacity (group 5 = 0)
        add_stratum([0.6, 0.0, 0.2, 0.2], [4, 3, 2, 5, 1, 0])
        # Unassigned positions (-1) must not enter counts or labels
        for _ in range(10):
            weight_rows.append([0.7, 0.3, 0.0, 0.0])
            id_rows.append(-1)

        weights = np.asarray(weight_rows, dtype=np.float32)
        ids = np.asarray(id_rows, dtype=np.int64)
        obs = {
            "weights": weights,
            "target": np.arange(len(ids), dtype=np.int64),
        }

        labels, counts = match(obs, ids, roles, key="group", seed=117)
        assert labels.shape == (len(ids),) and labels.dtype == np.int64
        assert counts.shape == (4, 4, 6) and counts.dtype == np.int64

        assert np.array_equal(counts[0, 1], [30, 28, 25, 40, 26, 27])
        assert np.array_equal(counts[1, 0], [3, 5, 4, 2, 6, 3])
        assert np.array_equal(counts[2, 3], [2, 1, 3, 2, 1, 4])
        assert np.array_equal(counts[0, 2], [4, 3, 2, 5, 1, 0])
        assert counts.sum() == (176 + 23 + 13 + 15)
        for e in range(4):
            assert np.all(counts[e, e] == 0)

        order = np.argsort(-weights, axis=1, kind="stable")
        e1, e2 = order[:, 0], order[:, 1]
        sampled = np.zeros((4, 4, 6), dtype=np.int64)
        picked_pos = np.flatnonzero(labels >= 0)
        assert np.all(ids[picked_pos] >= 0)
        assert np.array_equal(labels[picked_pos], roles["group"][ids[picked_pos]])
        np.add.at(sampled, (e1[picked_pos], e2[picked_pos], labels[picked_pos]), 1)

        for a in range(4):
            for b in range(4):
                expected_take = min(int(counts[a, b].min()), 24)
                assert np.all(sampled[a, b] == expected_take)
        assert np.all(sampled.sum(axis=(0, 1)) == 27)

        # Deterministic with same seed, distinct with different seed
        labels_same, counts_same = match(obs, ids, roles, key="group", seed=117)
        assert np.array_equal(labels_same, labels)
        assert np.array_equal(counts_same, counts)

        labels_diff, counts_diff = match(obs, ids, roles, key="group", seed=118)
        assert np.array_equal(counts_diff, counts)
        assert not np.array_equal(labels_diff, labels)

        # key='fake' uses roles['fake']
        labels_fake, counts_fake = match(obs, ids, roles, key="fake", seed=117)
        assert np.array_equal(counts_fake[0, 1], [27, 26, 40, 25, 28, 30])
        fake_pos = np.flatnonzero(labels_fake >= 0)
        assert np.array_equal(labels_fake[fake_pos], roles["fake"][ids[fake_pos]])

        # Changing target must not change match output
        obs_changed_target = dict(obs, target=np.full(len(ids), 77, dtype=np.int64))
        labels_t, counts_t = match(obs_changed_target, ids, roles, key="group", seed=117)
        assert np.array_equal(labels_t, labels)
        assert np.array_equal(counts_t, counts)


class _TinyLayer(nn.Module):
    def __init__(self, dim: int, experts: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.router = nn.Linear(dim, experts, bias=False)

    def forward(self, h: torch.Tensor):
        h = h + self.proj(self.norm1(h))
        x = self.norm2(h)
        weights = F.softmax(self.router(x), dim=-1)
        return h + 0.1 * x, weights


class _TinyPerLayer(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16, experts: int = 4):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_TinyLayer(dim, experts) for _ in range(3)])
        self.training_seen: list[bool] = []

    def forward(self, x: torch.Tensor, trace: bool = False):
        assert trace is True
        self.training_seen.append(self.training)
        h = self.tok_emb(x)
        layer_weights = []
        for layer in self.layers:
            h, w = layer(h)
            layer_weights.append(w)
        return {"weights": torch.stack(layer_weights, dim=2)}


class _SpySAE(TopKSAE):
    def __init__(self, dim: int, width: int, k: int, fail: bool = False):
        super().__init__(dim=dim, width=width, k=k)
        self.fail = fail
        self.calls: list[tuple[torch.dtype, bool]] = []

    def encode(self, x: torch.Tensor):
        self.calls.append((x.dtype, torch.is_autocast_enabled()))
        if self.fail:
            raise RuntimeError("boom")
        return super().encode(x)


def test_capture_cpu_hooks_mode_fp32_and_target_invariance() -> None:
    torch.manual_seed(0)
    model = _TinyPerLayer(vocab=64, dim=16, experts=4)
    model.train()

    sae_f = _SpySAE(dim=16, width=1024, k=16)
    sae_g = _SpySAE(dim=16, width=1024, k=16)
    with torch.no_grad():
        for sae in (sae_f, sae_g):
            sae.b_dec.zero_()
            sae.encoder.zero_()
            sae.b_enc.fill_(-5.0)
        # F: raw 99 (unselected) = 3.0, raw 7 (selected gid 0) = 1.5, raw 12 (selected gid 1) = 0.0
        sae_f.b_enc[99] = 3.0
        sae_f.b_enc[7] = 1.5
        sae_f.b_enc[12] = 0.0
        # G: raw 7 (selected gid 2) = 2.0, raw 12 (selected gid 3) = 0.5
        sae_g.b_enc[7] = 2.0
        sae_g.b_enc[12] = 0.5
    sae_f.eval().requires_grad_(False)
    sae_g.eval().requires_grad_(False)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "roles.npz"
        cf = np.arange(1024, dtype=np.int64) + 1
        cg = np.arange(1024, dtype=np.int64) + 1
        _write_nested_fit(p, fine_id=[7, 12], common_id=[7, 12], cf=cf, cg=cg, groups=[0, 1, 2, 3])
        roles = read_roles(p)

    rng = np.random.default_rng(7)
    rows = rng.integers(0, 64, size=(4, 9), dtype=np.int64)

    obs = capture(model, rows, {"F": sae_f, "G": sae_g}, roles)

    assert model.training_seen == [False]
    assert model.training is True
    assert len(model.layers[0]._forward_hooks) == 0
    assert len(model.layers[1]._forward_hooks) == 0
    assert len(model.layers[-1].norm2._forward_hooks) == 0
    assert sae_f.calls == [(torch.float32, False)]
    assert sae_g.calls == [(torch.float32, False)]

    expected_keys = {
        "token", "target", "pos", "weights", "X", "F", "G",
        "raw_F", "raw_G", "val_F", "val_G", "picked",
    }
    assert set(obs.keys()) == expected_keys
    assert obs["token"].shape == (32,)
    assert obs["target"].shape == (32,)
    assert obs["pos"].shape == (32,)
    assert obs["weights"].shape == (32, 4)
    assert obs["X"].shape == (32, 16)
    assert obs["F"].shape == (32, 16)
    assert obs["G"].shape == (32, 16)
    assert obs["raw_F"].shape == (32, 16)
    assert obs["raw_G"].shape == (32, 16)
    assert obs["val_F"].shape == (32, 16)
    assert obs["val_G"].shape == (32, 16)
    assert obs["picked"].shape == (32, 32) and obs["picked"].dtype == np.int64

    assert np.array_equal(obs["token"], rows[:, :-1].reshape(-1))
    assert np.array_equal(obs["target"], rows[:, 1:].reshape(-1))
    assert np.array_equal(obs["pos"], np.tile(np.arange(8, dtype=np.int64), 4))

    # F slot 0 is raw 99 (unselected -> -1), slot 1 is raw 7 (gid 0), slots 2..15 have val 0 (-> -1)
    assert np.all(obs["raw_F"][:, 0] == 99) and np.all(obs["picked"][:, 0] == -1)
    assert np.all(obs["raw_F"][:, 1] == 7) and np.all(obs["picked"][:, 1] == 0)
    assert np.all(obs["picked"][:, 2:16] == -1)
    # G slot 0 (picked 16) is raw 7 (gid 2), slot 1 (picked 17) is raw 12 (gid 3), rest -1
    assert np.all(obs["raw_G"][:, 0] == 7) and np.all(obs["picked"][:, 16] == 2)
    assert np.all(obs["raw_G"][:, 1] == 12) and np.all(obs["picked"][:, 17] == 3)
    assert np.all(obs["picked"][:, 18:32] == -1)

    # Verify exact hook semantics (layer 0,1 out[0] through last.norm1; last.norm2 output as X)
    with torch.no_grad():
        model.eval()
        h0 = model.tok_emb(torch.as_tensor(rows[:, :-1], dtype=torch.long))
        l0_out, _ = model.layers[0](h0)
        l1_out, _ = model.layers[1](l0_out)
        last = model.layers[-1]
        ref_f = last.norm1(l0_out).flatten(0, 1).float().numpy()
        ref_g = last.norm1(l1_out).flatten(0, 1).float().numpy()
        ref_x = last.norm2(l1_out + last.proj(last.norm1(l1_out))).flatten(0, 1).float().numpy()
        assert np.allclose(obs["F"], ref_f)
        assert np.allclose(obs["G"], ref_g)
        assert np.allclose(obs["X"], ref_x)

    # Eval mode stays eval after capture
    model.eval()
    rows_target_changed = rows.copy()
    rows_target_changed[:, -1] = (rows_target_changed[:, -1] + 1) % 64
    obs2 = capture(model, rows_target_changed, {"F": sae_f, "G": sae_g}, roles)
    assert model.training is False
    assert not np.array_equal(obs2["target"], obs["target"])
    for k in expected_keys - {"target"}:
        assert np.array_equal(obs2[k], obs[k]), f"{k} changed when final target changed"

    # Hooks and training mode are restored even on exception
    model.train()
    bad_sae = _SpySAE(dim=16, width=1024, k=16, fail=True)
    try:
        capture(model, rows, {"F": bad_sae, "G": sae_g}, roles)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError from failing SAE")
    assert model.training is True
    assert len(model.layers[0]._forward_hooks) == 0
    assert len(model.layers[1]._forward_hooks) == 0
    assert len(model.layers[-1].norm2._forward_hooks) == 0


def test_load_dict_cpu() -> None:
    torch.manual_seed(3)
    sae = TopKSAE(dim=8, width=32, k=4)
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "final.pt"
        torch.save(
            {
                "config": {"shape": {"dim": 8, "width": 32, "k": 4}},
                "model": sae.state_dict(),
            },
            ckpt_path,
        )

        cuda_calls = 0

        def _fake_cuda(self):
            nonlocal cuda_calls
            cuda_calls += 1
            return self

        with mock.patch.object(TopKSAE, "cuda", _fake_cuda):
            loaded = load_dict(ckpt_path)

        assert cuda_calls == 1
        assert loaded.training is False
        assert all(not p.requires_grad for p in loaded.parameters())
        for k, v in sae.state_dict().items():
            assert torch.equal(loaded.state_dict()[k], v)


if __name__ == "__main__":
    test_read_roles_forbids_eval_fields()
    test_read_roles_order_ties_conflict_and_mutual_exclusion()
    test_assign_conflict_ownership_strongest_and_ties()
    test_empty_sets()
    test_match_stratification_balance_cap_ties_seed_and_target_invariance()
    test_capture_cpu_hooks_mode_fp32_and_target_invariance()
    test_load_dict_cpu()
    print("ALL TESTS PASSED")
