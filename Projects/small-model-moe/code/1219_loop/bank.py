"""Swap one same-position L9 value across cue sentences in a frozen V6."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import build_model, expand_kv


TEMPLATES = (
    "They were talking about {cue}. When they got to the {word}, they could see the",
    "She had been thinking about {cue}. At the {word}, she looked at the",
    "The conversation was about {cue}. They stopped at the {word} and looked at the",
    "On the way we talked about {cue}. When we reached the {word} we saw the",
)
CUES = ("loans", "savings", "credit", "finance", "fishing", "boats", "swimming", "sailing")
CATEGORIES = ("finance",) * 4 + ("river",) * 4
WORDS = ("bank", "place")
BANK, MONEY, WATER = 1479, 276, 305
LAST_LOOP = 9


def overlapping_tokens(offsets, start, stop):
    return tuple(i for i, (left, right) in enumerate(offsets)
                 if left < right and left < stop and right > start)


def encode_sentences(tokenizer, remap, template, word, word_id):
    ids, cue_positions, word_positions = [], [], []
    cue_start = template.index("{cue}")
    bos = tokenizer.token_to_id("<bos>")
    for cue in CUES:
        text = template.format(cue=cue, word=word)
        encoding = tokenizer.encode(text)
        mapped = remap[np.asarray(encoding.ids, dtype=np.int64)]
        if encoding.ids[0] != bos or np.any(mapped == 0):
            raise ValueError(f"Expected BOS and no unknown mapped IDs in {text!r}")
        cue_indices = overlapping_tokens(encoding.offsets, cue_start, cue_start + len(cue))
        word_start = text.index(f" {word}") + 1
        word_index = overlapping_tokens(encoding.offsets, word_start, word_start + len(word))
        if len(word_index) != 1 or mapped[word_index[0]] != word_id:
            raise ValueError(f"{word!r} must be one token with mapped ID {word_id} in {text!r}")
        ids.append(mapped)
        cue_positions.append(cue_indices)
        word_positions.append(word_index[0])
    if (len(set(map(len, ids))) != 1 or len(set(cue_positions)) != 1
            or len(set(word_positions)) != 1 or not cue_positions[0]):
        raise ValueError(f"Cue and {word!r} positions must align across all eight sentences")
    tokens = np.stack(ids).astype(np.int64)
    variable = np.asarray(cue_positions[0])
    fixed = np.ones(tokens.shape[1], dtype=bool)
    fixed[variable] = False
    if (not np.all(tokens[:, fixed] == tokens[0, fixed])
            or np.unique(tokens[:, variable], axis=0).shape[0] != len(CUES)):
        raise ValueError(f"Only the cue token span may vary across the {word!r} sentences")
    return tokens, word_positions[0]


def isolated_id(tokenizer, remap, text):
    raw_ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(raw_ids) != 1 or remap[raw_ids[0]] == 0:
        raise ValueError(f"Expected one known token for {text!r}")
    return int(remap[raw_ids[0]])


def load_tokenizer(directory):
    from tokenizers import Tokenizer

    metadata = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    path = directory / metadata["tokenizer_path"]
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != metadata["tokenizer_sha256"].lower():
        raise ValueError(f"Tokenizer SHA256 mismatch for {path}")
    tokenizer = Tokenizer.from_file(str(path))
    remap = np.load(directory / "token_remap.npy")
    for text, expected in ((" money", MONEY), (" water", WATER)):
        if isolated_id(tokenizer, remap, text) != expected:
            raise ValueError(f"Expected mapped ID {expected} for {text!r}")
    return tokenizer, remap, isolated_id(tokenizer, remap, " place")


def swap_position(values, position, donors, branch):
    raw, fused = values.chunk(2, dim=-1)
    changed = values.clone()
    changed_raw, changed_fused = changed.chunk(2, dim=-1)
    if branch == "fused":
        source, destination = fused, changed_fused
    elif branch == "raw":
        source, destination = raw, changed_raw
    else:
        raise ValueError(branch)
    destination[:, :, position] = source[:, :, position].index_select(0, donors)
    return changed


def last_query_weights(q, k, values):
    k, _ = expand_kv(q, k, values)
    scores = (q[:, :, -1:] @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    return scores.softmax(dim=-1)[:, :, 0]


def run_with_attention(net, ids, transform):
    previous = net.attention_transform
    net.attention_transform = transform
    try:
        return net(ids)
    finally:
        net.attention_transform = previous


def run_swap(net, ids, position, donors, branch, native_prefix):
    def transform(loop, q, k, v, mask, _window, native):
        if loop != LAST_LOOP:
            return native(q, k, v, mask)
        changed = swap_position(v, position, donors, branch)
        # The final global query can see all keys. An explicit rectangular mask
        # avoids the upper-left causal alignment of a one-query SDPA call.
        visible = torch.ones((1, k.shape[-2]), dtype=torch.bool, device=q.device)
        tail = native(q[..., -1:, :], k, changed, visible)
        return torch.cat((native_prefix, tail), dim=-2)
    return run_with_attention(net, ids, transform)


def max_row_error(actual, expected):
    return (actual - expected).abs().flatten(1).amax(dim=1)


def check_close(actual, expected, name):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=name)


def evaluate(net, ids, position):
    native_logits = net(ids)
    captured = {}

    def capture(loop, q, k, v, mask, window, native):
        output = native(q, k, v, mask)
        if loop == LAST_LOOP:
            if mask is not None or window is not None or captured:
                raise RuntimeError("Expected one global L9 attention call")
            raw, fused = v.chunk(2, dim=-1)
            captured["prefix"] = output[..., :-1, :].contiguous()
            captured["raw"] = raw[:, :, position].contiguous()
            captured["fused"] = fused[:, :, position].contiguous()
            captured["mass"] = last_query_weights(q, k, v)[:, :, position].mean(dim=1)
        return output

    recorded_logits = run_with_attention(net, ids, capture)
    check_close(recorded_logits, native_logits, "Native L9 capture")
    capture_error = max_row_error(recorded_logits, native_logits)
    raw = captured["raw"]
    torch.testing.assert_close(raw, raw[:1].expand_as(raw), rtol=0, atol=0,
                               msg="The same word and position must have identical raw V0")
    batch_rows = torch.arange(len(ids), device=ids.device)
    raw_control = run_swap(net, ids, position, batch_rows.roll(1), "raw", captured["prefix"])
    check_close(raw_control, native_logits, "Raw V0 swap versus native logits")
    raw_error = max_row_error(raw_control, native_logits)
    native_gap = native_logits[:, -1, MONEY] - native_logits[:, -1, WATER]
    fused = captured["fused"].flatten(1)
    results = []
    for shift in range(len(ids)):
        donors = batch_rows.roll(shift)
        swapped = run_swap(net, ids, position, donors, "fused", captured["prefix"])
        check_close(swapped[:, :-1], native_logits[:, :-1], "Untouched query logits")
        if shift == 0:
            check_close(swapped, native_logits, "Fused V self swap versus native logits")
            torch.testing.assert_close(raw_control, swapped, rtol=0, atol=0,
                                       msg="Raw V0 swap versus the identical-value fused swap")
            self_error = max_row_error(swapped, native_logits)
        changed_gap = swapped[:, -1, MONEY] - swapped[:, -1, WATER]
        cosine = F.cosine_similarity(fused, fused.index_select(0, donors), dim=-1)
        values = torch.stack((native_gap, changed_gap, cosine, captured["mass"], capture_error,
                              raw_error, self_error, max_row_error(swapped[:, :-1], native_logits[:, :-1])), dim=1)
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Non-finite audit or score in donor shift {shift}")
        results.extend(zip(donors.cpu().tolist(), values.cpu().tolist(), strict=True))
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer, remap, place_id = load_tokenizer(args.data)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["arm"] != "v6" or state["step"] != config["steps"]:
        raise ValueError("Expected a final v6 checkpoint")
    net = build_model(config["arm"], config["model"])
    net.load_state_dict(state["model"], strict=True)
    del state
    net = net.to(device="cuda", dtype=torch.float32).eval()

    rows = []
    for template_index, template in enumerate(TEMPLATES, start=1):
        for word, word_id in zip(WORDS, (BANK, place_id), strict=True):
            tokens, position = encode_sentences(tokenizer, remap, template, word, word_id)
            inputs = torch.as_tensor(tokens, device="cuda")
            for index, (donor, values) in enumerate(evaluate(net, inputs, position)):
                recipient = index % len(CUES)
                gap, swapped, cosine, mass, capture, raw, self_swap, untouched = values
                sign = 1 if CATEGORIES[recipient] == "finance" else -1
                rows.append({
                    "template": template_index, "word": word, "word_id": word_id,
                    "word_position": position, "query_position": tokens.shape[1] - 1,
                    "recipient_cue": CUES[recipient], "recipient_category": CATEGORIES[recipient],
                    "donor_cue": CUES[donor], "donor_category": CATEGORIES[donor],
                    "native_money_minus_water": gap, "swapped_money_minus_water": swapped,
                    "native_m": sign * gap, "swapped_m": sign * swapped, "m_loss": sign * (gap - swapped),
                    "fused_v_cosine": cosine, "native_l9_attention_mass": mass,
                    "capture_max_abs_logit_error": capture, "raw_v0_swap_max_abs_logit_error": raw,
                    "self_swap_max_abs_logit_error": self_swap,
                    "untouched_query_max_abs_logit_error": untouched,
                })
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
