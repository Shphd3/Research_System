"""Split each L6 source-drop intervention by the key/value position it changes.

The NLL array has axes document, method, original target position. All arms
change only the suffix queries at L6–L9, with the original causal masks.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from model import build_model, causal_mask
from probe import ROUTE_LOOPS, assert_same, fuse_values, run_arm
from replay import P, T, local_samples


SOURCES = ("drop_v0", "drop_v6")
SCOPES = ("prefix", "recent", "all")
METHODS = ("base", *(f"{source}_{scope}" for source in SOURCES for scope in SCOPES))
REFERENCE_METHODS = ("base", *SOURCES)
REFERENCE_COLUMNS = ("base", *(f"{source}_all" for source in SOURCES))


def scope_values(original, dropped, scope):
    if scope == "native":
        return original
    if scope == "prefix":
        return torch.cat((dropped[..., :P, :], original[..., P:, :]), dim=-2)
    if scope == "recent":
        return torch.cat((original[..., :P, :], dropped[..., P:, :]), dim=-2)
    if scope == "all":
        return dropped
    raise ValueError(scope)


def run_scoped(net, ids, base_attention, scope, source=None):
    writes = []
    reads = []
    global_tail_mask = causal_mask(ids.shape[1], ids.device)[P:]

    def fusion(loop, _v0, slots, gates, fused):
        if loop == ROUTE_LOOPS[0]:
            dropped = fused if scope == "native" else fuse_values(slots, gates, source)
            writes.append(scope_values(fused, dropped, scope))
        return fused

    def attention(loop, q, k, v, mask, _window, native):
        if loop not in ROUTE_LOOPS:
            return native(q, k, v, mask)
        reads.append(loop)
        scoped, = writes
        raw_v0, _ = v.chunk(2, dim=-1)
        values = torch.cat((raw_v0, scoped), dim=-1)
        tail_mask = global_tail_mask if mask is None else mask[..., P:, :]
        tail = native(q[..., P:, :], k, values, tail_mask)
        return torch.cat((base_attention[loop], tail), dim=-2)

    previous_fusion = net.fusion_transform
    previous_attention = net.attention_transform
    try:
        net.fusion_transform = fusion
        net.attention_transform = attention
        logits = net(ids)[:, P:].contiguous()
    finally:
        net.attention_transform = previous_attention
        net.fusion_transform = previous_fusion
    if len(writes) != 1 or tuple(reads) != ROUTE_LOOPS:
        raise RuntimeError(f"{source}/{scope}: expected one L6 write and reads at L6–L9, got {len(writes)} and {reads}")
    return logits


def target_nll(logits, targets):
    return -logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def evaluate_batch(net, tokens):
    ids, targets = tokens[:, :-1], tokens[:, P + 1:]
    native, base = run_arm(net, ids, "base")
    reads = base["attention"]
    noop = run_scoped(net, ids, reads, "native")
    assert_same(noop, native, "Unchanged values through the scoped attention path")
    scores = [target_nll(native, targets)]
    for source in SOURCES:
        for scope in SCOPES:
            scores.append(target_nll(run_scoped(net, ids, reads, scope, source), targets))
    nll = torch.stack(scores, dim=1)
    if not torch.isfinite(nll).all():
        raise FloatingPointError("Non-finite scope-probe NLL")
    noop_error = (noop - native).abs().amax(dim=(1, 2))
    return nll.cpu().numpy(), noop_error.cpu().numpy()


def reference_nll(path, metadata, targets):
    with np.load(path) as reference:
        for key, values in metadata.items():
            np.testing.assert_array_equal(reference[key], values, err_msg=f"Reference {key}")
        np.testing.assert_array_equal(reference["target_ids"], targets, err_msg="Reference target IDs")
        np.testing.assert_array_equal(reference["query_positions"], np.arange(P, P + T),
                                      err_msg="Reference query positions")
        methods = reference["methods"].tolist()
        metric = reference["metric_names"].tolist().index("nll")
        nll = reference["s"][..., metric]
        return nll[:, [methods.index(name) for name in REFERENCE_METHODS], :]


def audit_reference(actual, expected):
    selected = actual[:, [METHODS.index(name) for name in REFERENCE_COLUMNS], :]
    errors = []
    for index, method in enumerate(REFERENCE_METHODS):
        observed = torch.from_numpy(selected[:, index, :])
        saved = torch.from_numpy(expected[:, index, :])
        max_error = (observed - saved).abs().max().item()
        assert_same(observed, saved, f"Reference {method} NLL, max absolute error={max_error:.9g}")
        errors.append(max_error)
    return np.asarray(errors)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be positive")

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    val = np.load(args.data / "val.npy", mmap_mode="r")
    docs = np.load(args.data / "val_doc_ids.npy", mmap_mode="r")
    tokens, metadata = local_samples(val, docs)
    tokens = tokens[:, 0]
    targets = tokens[:, P + 1:]
    expected = reference_nll(args.reference, metadata, targets)

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg["arm"] != "v6" or state["step"] != cfg["steps"]:
        raise ValueError("Expected a final V6 checkpoint")
    net = build_model(cfg["arm"], cfg["model"])
    net.load_state_dict(state["model"], strict=True)
    del state
    net = net.to(device="cuda", dtype=torch.float32).eval()

    losses, noop_errors = [], []
    for start in range(0, len(tokens), args.batch):
        batch = torch.as_tensor(tokens[start:start + args.batch], dtype=torch.long, device="cuda")
        nll, error = evaluate_batch(net, batch)
        losses.append(nll)
        noop_errors.append(error)
    nll = np.concatenate(losses)
    max_errors = audit_reference(nll, expected)
    with args.out.open("xb") as stream:
        np.savez(stream, nll=nll, methods=np.asarray(METHODS), target_ids=targets,
                 query_positions=np.arange(P, P + T), reference_methods=np.asarray(REFERENCE_METHODS),
                 reference_max_abs_nll_error=max_errors, noop_max_abs_logit_error=np.concatenate(noop_errors),
                 **metadata)


if __name__ == "__main__":
    main()
