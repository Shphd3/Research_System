"""Read actual context-by-detail assignments in a saved Narrow896 checkpoint."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from conditional_capacity_e16 import DATA, digest
from render_conditional_capacity import recent_metrics


RUN = Path("/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine")
RELEASE = RUN / "release"
EVALUATION_SHA256 = "bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097"
SEQUENCES = (np.arange(32) * 31 + 17) % 1024
PREFIX = 256


def joint_count(context, detail):
    return np.bincount((12 * context[..., None] + detail).ravel(), minlength=48).reshape(4, 12)


def describe(matrix):
    n = matrix.sum(axis=0)
    fraction = matrix / n[None, :].clip(1)
    entropy = -(fraction * np.log(fraction.clip(1e-100))).sum(axis=0)
    effective = np.where(n > 0, np.exp(entropy), 0)
    return n, effective, fraction.max(axis=0)


def summarize(context, detail, seed):
    matrix = joint_count(context, detail)
    rng = np.random.default_rng(seed)
    null_matrix = np.zeros_like(matrix, dtype=np.float64)
    null_effective = np.zeros(12)
    for _ in range(128):
        order = rng.random(context.shape).argsort(axis=0)
        alternative = joint_count(np.take_along_axis(context, order, axis=0), detail)
        assert np.array_equal(alternative.sum(0), matrix.sum(0))
        assert np.array_equal(alternative.sum(1), matrix.sum(1))
        null_matrix += alternative / 128
        null_effective += describe(alternative)[1] / 128
    n, active, max_fraction = describe(matrix)
    experts = [dict(expert=4 + i, assignments=int(n[i]), share=float(n[i] / n.sum()),
                    supported_contexts=int(np.count_nonzero(matrix[:, i])),
                    effective_contexts=float(active[i]), matched_shuffle_mean_effective_contexts=float(null_effective[i]),
                    most_common_context_fraction=float(max_fraction[i])) for i in range(12)]
    return dict(matrix=matrix.tolist(), matched_shuffle_mean_matrix=null_matrix.tolist(), per_detail_expert=experts,
                assignment_weighted_effective_contexts=float(active @ n / n.sum()),
                shuffle_assignment_weighted_effective_contexts=float(null_effective @ n / n.sum()))


def load_window(run):
    rows = recent_metrics(run / "metrics.jsonl")
    if not rows:
        return {}
    expected = sum(row["effective_tokens_per_update"] for row in rows) / 4
    per_layer = []
    for i in range(4, 8):
        layer = [row["layers"][i] for row in rows]
        counts = np.sum([item["expert_counts"] for item in layer], axis=0)
        ratios = counts / expected
        per_layer.append(dict(layer=i, counts=counts.tolist(), expected_per_expert=expected,
                              observed_to_expected=ratios.tolist(), min=float(ratios.min()), max=float(ratios.max()),
                              dropped_assignments=sum(item["dropped_assignments"] for item in layer)))
    return dict(from_step=rows[0]["optimizer_step"], to_step=rows[-1]["optimizer_step"], updates=len(rows), layers=per_layer)


@torch.no_grad()
def capture(weights, parameters, tokens):
    sys.path.insert(0, str(RELEASE))
    from narrow_moe import NarrowResidualMoE

    with torch.device("meta"):
        model = NarrowResidualMoE(parameters)
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval()
    calls = [[] for _ in range(4)]

    def hook(layer):
        def observe(module, args):
            x = args[0]
            selected = module.route(x.reshape(-1, x.shape[-1]))[1].reshape(*x.shape[:-1], 4)
            assert (selected[..., 0] < 4).all() and (selected[..., 1:] >= 4).all()
            calls[layer].append(selected.numpy())
        return observe

    handles = [block.moe.register_forward_pre_hook(hook(i)) for i, block in enumerate(model.blocks[4:])]
    try:
        for sequences in np.array_split(SEQUENCES, 8):
            indices = 2048 * sequences[:, None] + np.arange(PREFIX)
            batch = torch.tensor(tokens[indices], dtype=torch.long)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                model.forward_features(batch)
    finally:
        for handle in handles:
            handle.remove()
    return [np.concatenate(layer) for layer in calls]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    source = args.checkpoint / "state.pt"
    manifest = json.loads((args.checkpoint / "manifest.json").read_text())
    sha = next(f["sha256"] for f in manifest["files"] if f["path"] == "state.pt")
    assert manifest["complete"] and digest(source) == sha
    state = torch.load(source, mmap=True, map_location="cpu", weights_only=False)
    assert state["tokens_seen"] == manifest["tokens_seen"] and state["optimizer_step"] == manifest["optimizer_step"]
    token_file = DATA / "EVAL_tokens.npy"
    assert digest(token_file) == EVALUATION_SHA256
    tokens = np.load(token_file, mmap_mode="r")
    captures = capture(state["model"], state["extra_training_state"]["model_config"], tokens)
    layers = {str(i): summarize(calls[..., 0], calls[..., 1:] - 4, 1129 + i) for i, calls in enumerate(captures, 4)}
    path = args.out / f"candidate_routes_step_{state['optimizer_step']:08d}.json"
    report = dict(checkpoint=str(args.checkpoint), state_sha256=sha, tokens=state["tokens_seen"], step=state["optimizer_step"],
                  evaluation_token_sha256=EVALUATION_SHA256, sequence_ids=SEQUENCES.tolist(), prefix=PREFIX,
                  measurement="CPU BF16, actual router logits and committed load bias on frozen EVAL prefixes",
                  null="128 exact-marginal shuffles of context across sequences within prefix offset",
                  detail_by_context=layers, recent_training_window=load_window(RUN / "runs/formal"))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
