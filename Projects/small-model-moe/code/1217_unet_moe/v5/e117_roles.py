"""Reusable SAE role extraction, single-pass capture, and donor matching for E117."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_SAE_DIR = str(Path(__file__).resolve().parents[2] / "1216_causal_experts")
if _SAE_DIR not in sys.path:
    sys.path.append(_SAE_DIR)

from topk_sae import TopKSAE

_ROLE_KEYS = ("fine_id", "common_id", "cf", "cg", "group", "fake", "additive")
_SIDE_INDEX = {0: 0, 1: 1, "F": 0, "G": 1}


def _side_roles(raw_ids: np.ndarray, counts: np.ndarray) -> np.ndarray:
    order = np.lexsort((raw_ids, counts))
    role = np.empty(len(raw_ids), dtype=np.int64)
    role[order] = np.arange(len(raw_ids), dtype=np.int64) % 2
    return role


def read_roles(path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        data = {k: f[k] for k in _ROLE_KEYS}

    fine_id = data["fine_id"]
    common_id = data["common_id"]
    cf = data["cf"]
    cg = data["cg"]
    group = data["group"]
    fake = data["fake"]
    additive = data["additive"]

    assert cf.shape == (1024,) and cg.shape == (1024,)
    nf = len(fine_id)
    ng = len(common_id)
    n = nf + ng

    effect = additive[:n]
    assert effect.shape == (n, 6)
    assert group.shape == (n,) and fake.shape == (n,)
    assert np.array_equal(np.argmin(effect, axis=1), group)

    count_f = cf[fine_id]
    count_g = cg[common_id]
    count = np.concatenate((count_f, count_g))
    side = np.concatenate((np.zeros(nf, dtype=np.int64), np.ones(ng, dtype=np.int64)))
    role = np.concatenate((_side_roles(fine_id, count_f), _side_roles(common_id, count_g)))

    data["role"] = role
    data["side"] = side
    data["count"] = count
    data["effect"] = effect
    return data


def load_dict(path) -> TopKSAE:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = TopKSAE(**ckpt["config"]["shape"])
    net.load_state_dict(ckpt["model"])
    return net.cuda().requires_grad_(False).eval()


@torch.no_grad()
def capture(model, rows: np.ndarray, nets: dict, roles: dict) -> dict[str, np.ndarray]:
    device = model.layers[-1].router.weight.device
    last = model.layers[-1]
    state = {}

    def layer_hook(key):
        def store(_module, _inputs, out):
            state[key] = out[0]
        return store

    def norm2_hook(_module, _inputs, out):
        state["X"] = out

    was_training = model.training
    model.eval()
    handles = [
        model.layers[0].register_forward_hook(layer_hook("F")),
        model.layers[1].register_forward_hook(layer_hook("G")),
        last.norm2.register_forward_hook(norm2_hook),
    ]
    try:
        inputs = torch.as_tensor(rows[:, :-1].astype(np.int64), device=device).contiguous()
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            result = model(inputs, trace=True)
            f_t = last.norm1(state["F"]).flatten(0, 1).float()
            g_t = last.norm1(state["G"]).flatten(0, 1).float()
            x_t = state["X"].flatten(0, 1).float()
            weights_t = result["weights"][:, :, -1].reshape(-1, result["weights"].shape[-1]).float()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            raw_f_t, val_f_t = nets["F"].encode(f_t)
            raw_g_t, val_g_t = nets["G"].encode(g_t)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    raw_f = raw_f_t.cpu().numpy()
    raw_g = raw_g_t.cpu().numpy()
    val_f = val_f_t.cpu().numpy()
    val_g = val_g_t.cpu().numpy()

    fine_id = roles["fine_id"]
    common_id = roles["common_id"]
    nf = len(fine_id)
    ng = len(common_id)

    lookup_f = np.full(len(roles["cf"]), -1, dtype=np.int64)
    lookup_f[fine_id] = np.arange(nf, dtype=np.int64)
    picked_f = lookup_f[raw_f]
    picked_f[val_f <= 0] = -1

    lookup_g = np.full(len(roles["cg"]), -1, dtype=np.int64)
    lookup_g[common_id] = np.arange(nf, nf + ng, dtype=np.int64)
    picked_g = lookup_g[raw_g]
    picked_g[val_g <= 0] = -1

    picked = np.concatenate((picked_f, picked_g), axis=1)

    return {
        "token": rows[:, :-1].reshape(-1).copy(),
        "target": rows[:, 1:].reshape(-1).copy(),
        "pos": np.tile(np.arange(rows.shape[1] - 1, dtype=np.int64), rows.shape[0]),
        "weights": weights_t.cpu().numpy(),
        "X": x_t.cpu().numpy(),
        "F": f_t.cpu().numpy(),
        "G": g_t.cpu().numpy(),
        "raw_F": raw_f,
        "raw_G": raw_g,
        "val_F": val_f,
        "val_G": val_g,
        "picked": picked,
    }


def assign(obs: dict, roles: dict, side, role: int) -> np.ndarray:
    side_id = _SIDE_INDEX[side]
    assert role in (0, 1)
    k_f = obs["val_F"].shape[1]
    if side_id == 0:
        vals = obs["val_F"]
        gids = obs["picked"][:, :k_f]
    else:
        vals = obs["val_G"]
        gids = obs["picked"][:, k_f:]

    npos = len(vals)
    out = np.full(npos, -1, dtype=np.int64)
    valid = (gids >= 0) & (vals > 0)
    if not valid.any():
        return out

    assert np.all(roles["side"][gids[valid]] == side_id)

    masked_val = np.where(valid, vals, -np.inf)
    max_val = masked_val.max(axis=1, keepdims=True)
    is_max = valid & (masked_val == max_val)

    sentinel = len(roles["role"])
    best = np.where(is_max, gids, sentinel).min(axis=1)
    has = valid.any(axis=1)
    keep = has & (roles["role"][np.where(has, best, 0)] == role)
    out[keep] = best[keep]
    return out


def match(
    obs: dict,
    ids: np.ndarray,
    roles: dict,
    key: str = "group",
    seed: int = 117,
) -> tuple[np.ndarray, np.ndarray]:
    assert key in ("group", "fake")
    weights = obs["weights"]
    ids = np.asarray(ids, dtype=np.int64)
    npos = len(ids)
    assert weights.shape == (npos, 4)

    order = np.argsort(-weights, axis=1, kind="stable")
    e1 = order[:, 0]
    e2 = order[:, 1]

    counts = np.zeros((4, 4, 6), dtype=np.int64)
    labels = np.full(npos, -1, dtype=np.int64)

    valid_pos = np.flatnonzero(ids >= 0)
    if valid_pos.size == 0:
        return labels, counts

    valid_g = np.asarray(roles[key], dtype=np.int64)[ids[valid_pos]]
    valid_e1 = e1[valid_pos]
    valid_e2 = e2[valid_pos]
    np.add.at(counts, (valid_e1, valid_e2, valid_g), 1)

    rng = np.random.default_rng(seed)
    for a in range(4):
        for b in range(4):
            take = min(int(counts[a, b].min()), 24)
            if take == 0:
                continue
            in_stratum = (valid_e1 == a) & (valid_e2 == b)
            stratum_pos = valid_pos[in_stratum]
            stratum_g = valid_g[in_stratum]
            for g in range(6):
                pool = stratum_pos[stratum_g == g]
                chosen = rng.choice(pool, size=take, replace=False)
                labels[chosen] = g

    return labels, counts
