"""Replay the author's final Loop checkpoint on its native validation stream.

Score axes are source row, task, method, target position, metric. The task
axis has length one. The query at position 256 is the original stream token.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hrj_train import HEADS, SEQ, SPLIT_COUNTS, STEPS, WIDTH, read_split
from replay import AuthorLoop, LOOPS, P, SPAN, T, evaluate_batch, method_specs


N_ROWS = 512


def stream_panel(stream):
    # The extra token follows the final row and is outside this panel.
    tokens = stream[:-1].reshape(N_ROWS, SEQ)[:, None, :SPAN].copy()
    return {
        "tokens": tokens,
        "target_ids": tokens[..., P + 1:],
        "query_positions": np.arange(P, P + T),
        "source_row": np.arange(N_ROWS),
    }


def checkpoint_seed(state):
    config = state["config"]
    expected = {"kind": "loop", "passes": LOOPS, "width": WIDTH, "heads": HEADS,
                "seq": SEQ, "steps": STEPS}
    if state["step"] != STEPS or any(config[key] != value for key, value in expected.items()):
        raise ValueError("Expected the author's final 3000-step six-pass Loop checkpoint")
    return config["seed"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be positive")

    manifest = json.loads((args.data / "loop13_data.json").read_text(encoding="utf-8"))
    stream, digest = read_split(args.data / "loop13_valid.bin", manifest["valid"], SPLIT_COUNTS["valid"])
    panel = stream_panel(stream)

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    seed = checkpoint_seed(state)
    net = AuthorLoop()
    net.load_state_dict(state["model"], strict=True)
    del state
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = net.to(device="cuda", dtype=torch.float32).eval()

    methods = np.array([name for name, _, _ in method_specs()])
    scores, audits = [], []
    for start in range(0, N_ROWS, args.batch):
        tokens = panel["tokens"][start:start + args.batch]
        batch = torch.as_tensor(tokens, device="cuda", dtype=torch.long)
        scored, _, audit = evaluate_batch(net, batch)
        scores.append(scored)
        audits.append(audit)
        print(f"replayed {start + len(tokens)}/{N_ROWS} validation rows", flush=True)

    evidence = {name: np.concatenate([audit[name] for audit in audits]) for name in audits[0]}
    with args.out.open("xb") as output:
        np.savez(output, s=np.concatenate(scores), methods=methods,
                 metric_names=np.array(["kl", "nll", "accuracy"]), seed=np.array(seed),
                 valid_sha256=np.array(digest), native_forward_verified=np.array(True),
                 lossless_replay_verified=np.array(True),
                 full_rank_columns=np.array(["native_winner", "replay_winner"]),
                 **panel, **evidence)


if __name__ == "__main__":
    main()
