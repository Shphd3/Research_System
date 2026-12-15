"""Reconstruct the final Qwen residual for the frozen DEV/EVAL positions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e16_functional_distill"))
from inputs import DATA, EXP, MANIFEST, Replay, SEED, SEQ, digest, sample_sequences, tokenizer_and_masks

PREVIOUS = EXP / "1129_e16_functional_distill"
MODEL_MANIFEST = json.loads(MANIFEST.read_text())


def native_nll(model, residual, outputs, targets):
    state = residual + outputs.to(residual.dtype)
    logits = model.lm_head(model.model.norm(state)).float()
    return F.cross_entropy(logits, targets, reduction="none")


@torch.no_grad()
def capture(out):
    _, content, _ = tokenizer_and_masks()
    replay = Replay()
    for split in ("DEV", "EVAL"):
        path = DATA / f"{split}_tokens.npy"
        if digest(path) != MODEL_MANIFEST[f"{split.lower()}_tokens_sha256"]:
            raise ValueError("Frozen token file differs")
        tokens = np.load(path, mmap_mode="r")
        with np.load(PREVIOUS / f"{split}_function.npz") as previous, np.load(
                PREVIOUS / f"{split}_layout.npz") as raw:
            orig = previous["positions"]
            y_old, h_old = previous["target"], previous["hidden"]
            panel = dict(raw)
        eligible = panel["content"] | panel["rare"]
        extra = (sample_sequences(~eligible, 32, np.random.default_rng(SEED))
                 if split == "EVAL" else np.empty(0, np.int64))
        positions = np.sort(np.r_[orig, extra])
        if len(np.unique(positions)) != len(positions):
            raise ValueError("Duplicate frozen panel positions")
        old_at = np.searchsorted(positions, orig)
        sample_weight = np.zeros(len(positions), np.float32)
        for mask in (eligible, ~eligible):
            ix = mask[positions]
            count = np.bincount(positions[ix] // SEQ, minlength=1024)
            total = mask.reshape(-1, SEQ).sum(1)
            n = positions[ix] // SEQ
            sample_weight[ix] = total[n] / count[n]
        hidden, target, residual_bits = [], [], []
        native_error = []
        for start in range(0, 1024, 16):
            rows = np.arange(start, start + 16)
            left, right = np.searchsorted(positions, [start * SEQ, (start + 16) * SEQ])
            at = positions[left:right]
            context = torch.as_tensor(tokens[rows[:, None] * SEQ + np.arange(SEQ)], dtype=torch.long, device="cuda")
            h, residual = replay.prefix(context)
            ix = (at // SEQ - start, at % SEQ)
            xx, rr = h[ix], residual[ix]
            yy = replay.layer.mlp.forward(xx)
            if split == "EVAL" and start == 0:
                # Verify the factored replay against the real unmodified model on the same sequences.
                for hook in replay.hooks:
                    hook.remove()
                native_hidden = replay.model.model(input_ids=context, use_cache=False).last_hidden_state[ix]
                replay.hooks = (
                    replay.layer.post_attention_layernorm.register_forward_pre_hook(replay._residual),
                    replay.layer.mlp.register_forward_pre_hook(replay._stop),
                )
                final_hidden = replay.model.model.norm(rr + yy)
                native_error.append(float((native_hidden.float() - final_hidden.float()).abs().max()))
                if native_error[-1] > .02:
                    raise ValueError(f"Replay disagrees with native teacher hidden: {native_error}")
            hidden.append(xx.float().cpu().numpy())
            target.append(yy.float().cpu().numpy())
            residual_bits.append(rr.cpu().view(torch.int16).numpy())
            if start % 256 == 0:
                print(f"{split} residual: {start + 16}/1024 sequences", flush=True)
        hidden, target, residual_bits = (np.concatenate(x) for x in (hidden, target, residual_bits))
        np.testing.assert_array_equal(hidden[old_at], h_old)
        np.testing.assert_array_equal(target[old_at], y_old)
        np.savez(out / f"{split}_panel.npz", positions=positions, hidden=hidden, teacher=target, residual=residual_bits,
                 targets=tokens[positions + 1], sample_weight=sample_weight, doc=panel["docs"][positions],
                 site=panel["labels"][positions], content=panel["content"][positions], rare=panel["rare"][positions],
                 format_input=~content[tokens[positions]], format_target=~content[tokens[positions + 1]],
                 native_max_abs=native_error)
        print(f"{split}: wrote {len(positions)} positions with verified previous replay", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    capture(args.out)
