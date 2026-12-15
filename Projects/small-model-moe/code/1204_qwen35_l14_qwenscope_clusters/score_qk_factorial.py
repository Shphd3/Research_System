"""Split the frozen L15 logit into all nine Q/K component pairs."""
import fcntl
import json
from time import perf_counter

import numpy as np
import torch

from score_effect_official import GPU_LOCK, OLD, OUT, LENGTH, Operator, collect, sources

LABELS = ("Common", "Clusters", "Residue")
STATS = ("energy", "inner", "native_energy", "marginal_energy", "ablation", "rare_count", "error")


@torch.inference_mode()
def run(batch_size=32):
    root = OUT / "qwen35"
    with np.load(OUT / "routing/groups8/qwen35_labels.npz") as archive:
        assigned, shared, expected = (archive[k] for k in ("token_ppmi", "shared", "holdout_docs"))
    assert not np.any(assigned[shared] >= 0)
    assignment = np.where(shared, 0, np.where(assigned >= 0, 1, -1))
    membership = torch.as_tensor(assignment, device="cuda", dtype=torch.long)
    op = Operator(torch.load(root / "attention_operator.pt", map_location="cuda", weights_only=True))
    decoder = torch.from_numpy(np.load(OUT / "qwen35_decoder.npy")).cuda().float()
    projected = op.projection(decoder * op.input_gamma)
    hidden = np.load(root / "h_fresh.npy", mmap_mode="c")
    rms = np.load(root / "rms_fresh.npy", mmap_mode="c")
    with np.load(OUT / "qwen35_fresh.npz") as archive:
        docs, ids, coef = (archive[k] for k in ("docs", "j", "v"))
    with np.load(OLD / "input_fresh.npz") as archive:
        tokens = archive["qwen35"]
        assert np.array_equal(docs, archive["docs"]) and np.array_equal(docs, expected)
    with np.load(OLD / "input_build.npz") as archive:
        vocab = np.bincount(archive["qwen35"][:, :LENGTH].flatten(), minlength=tokens.max()+1)
    assert hidden.shape[:2] == (len(docs), LENGTH)
    assert json.loads((root / "native_parity.json").read_text())["weight_mean_tv"] < .01
    series = []
    started = perf_counter()
    for start in range(0, len(docs), batch_size):
        stop = min(start+batch_size, len(docs))
        sl = slice(start, stop)
        h = torch.from_numpy(hidden[sl].copy()).cuda().float()
        scale = torch.from_numpy(rms[sl].copy()).cuda().float()
        code = torch.as_tensor(ids[sl].astype(np.int64), device="cuda").reshape(-1, 50)
        acts = torch.as_tensor(coef[sl], device="cuda").float().reshape_as(code)
        buckets = membership[code]
        pos, j = torch.where((acts != 0) & (buckets >= 0))
        n = code.shape[0]
        parts = collect(projected, pos, code[pos,j], acts[pos,j], pos+buckets[pos,j]*n, 2*n)
        parts = parts.view(2, *h.shape[:2], -1) * scale[None,...,None]
        full = op.projection((h * scale[...,None] * op.input_gamma).bfloat16().float())
        parts = torch.cat((parts, (full-parts.sum(0)).unsqueeze(0)))
        native_scale = op.normalization(full)
        q, k = op.qk(full, native_scale)
        native = op.dot(q, k)
        q_parts, k_parts = op.qk(parts, native_scale)
        scores = op.dot(q_parts[:,None], k_parts[None,:])
        error = (scores.sum((0,1))-native).abs().flatten(1).amax(1)
        es = op.centered(scores)
        target = op.centered(native)
        dims = (-3,-2,-1)
        energy = es.square().sum(dims)
        inner = (es*target).sum(dims)
        marginals = torch.stack((es.sum(1), es.sum(0)))
        marginal_energy = marginals.square().sum(dims)
        # Four comparable source-attention conditions with the native normalization held fixed.
        gold = torch.as_tensor(sources(tokens[sl], vocab)["repeat_rare20"], device="cuda")
        interventions = torch.stack((native, native-scores[0].sum(0), native-scores[:,0].sum(0),
                                     native-scores[0].sum(0)-scores[:,0].sum(0)+scores[0,0]))
        ablation = (op.probability(interventions)*gold[:,None]).sum((-2,-1)).mean(-1)
        metrics = (energy, inner, target.square().sum(dims), marginal_energy, ablation,
                   gold.any(-1).sum(-1), error)
        series.append([value.cpu().numpy() for value in metrics])
        if start % (batch_size*80) == 0:
            print(stop, len(docs), round(perf_counter()-started, 1), flush=True)
    raw = {name: np.concatenate(values, axis=(-1 if name not in ("native_energy","rare_count","error") else 0))
           for name, values in zip(STATS, zip(*series))}
    assert np.max(raw["error"]) < .001
    assert np.isclose(raw["inner"].sum(dtype=np.float64) / raw["native_energy"].sum(dtype=np.float64), 1, atol=1e-6)
    assert raw["rare_count"].sum() == 6086
    raw["docs"] = docs
    np.savez_compressed(OUT / "attention" / "qk_factorial_raw.npz", **raw)
    print("PASS",len(docs),float(raw["error"].max()),round(perf_counter()-started,1),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with GPU_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
