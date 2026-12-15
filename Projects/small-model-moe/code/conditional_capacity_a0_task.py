"""Read a defined two-link binding task at three frozen A0 R03 checkpoints."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from moe_baseline.model import DenseAlignedMoE


EXPERIMENTS = Path("/data/250010109/MoE_Router/experiments")
ROOT = EXPERIMENTS / "20261109_teacher_routing_signal_concentration/runs/A0"
TOKENIZER = Path("/data/share/Qwen3-0.6B-Base/tokenizer.json")
ASSET = "checkpoint_family_teacher_routing_r03_training_A0_through_002000_20261109"
STEPS = (52_428_800, 262_144_000, 524_288_000)
BLOCK = 3
NAMES = ("Anna Liam Maya Ezra Nora Emma Noah Sara Lena Hugo Mira Paul Jack Jane Ruby Adam "
         "Rosa Omar Lucy Eric Iris Ivan Eva Luke Maria Ryan Ella John Ben Mia Alex Kate Zoe Max Jean").split()
CITIES = ("Rome Paris Berlin London Madrid Oslo Athens Dublin Vienna Lisbon Milan Prague Warsaw Lima Cairo Tunis "
          "Tokyo Seoul Sydney Boston Denver Miami Austin Dallas Seattle Detroit Houston Phoenix Mumbai Delhi "
          "Beijing Shanghai Osaka Kyoto Jakarta Taipei Manila Hanoi Bangkok Singapore Toronto Ottawa Atlanta "
          "Chicago Buffalo Cleveland Portland Orlando Tampa Bristol Leeds Oxford York Cardiff Manchester").split()


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b""):
            value.update(chunk)
    return value.hexdigest()


def build_tasks(tokenizer):
    rng = np.random.default_rng(661)
    cities = np.array([city for city in CITIES if len(tokenizer.encode(" " + city, add_special_tokens=False).ids) == 1])
    cities = rng.permutation(cities)
    names = rng.permutation(np.array(NAMES))
    assert len(cities) >= 28
    rows = []
    for split, size, name_pool, city_pool in (("fit", 24, names[:18], cities[:14]), ("test", 32, names[18:], cities[14:])):
        pairs = list(combinations(city_pool, 2))
        prepared = rng.choice(len(pairs), size, replace=False)
        for group, index in enumerate(prepared):
            people = rng.choice(name_pool, 3, replace=False)
            true_city, other = pairs[index]
            for binding in (0, 1):
                city1, city2 = (true_city, other) if binding == 0 else (other, true_city)
                for order in (0, 1):
                    option = (true_city, other) if order == 0 else (other, true_city)
                    if group % 2 == 0:
                        prompt = (f"{people[0]} gave her key to {people[1]}. {people[1]} left that key in {city1}. "
                                  f"{people[2]} left a different key in {city2}. Choose either {option[0]} or {option[1]}. "
                                  f"The city that held {people[0]}'s key was")
                    else:
                        prompt = (f"A parcel from {people[0]} was given to {people[1]}. {people[2]} brought a different parcel to {city2}. "
                                  f"{people[1]} carried the parcel to {city1}. The possible answers are {option[0]} or {option[1]}. "
                                  f"The parcel from {people[0]} ended up in")
                    alternatives = [tokenizer.encode(" " + name, add_special_tokens=False).ids for name in option]
                    assert all(len(ids) == 1 for ids in alternatives)
                    rows.append(dict(split=split, family=group, pattern=group % 2, order=order, binding=binding,
                                     prompt=prompt, answer=city1, alternatives=list(option), sign=1 if city1 == option[0] else -1,
                                     input_ids=tokenizer.encode(prompt, add_special_tokens=False).ids,
                                     choice_ids=[choice[0] for choice in alternatives]))
    for split in ("fit", "test"):
        selected = [row for row in rows if row["split"] == split]
        assert sum(row["sign"] for row in selected) == 0
    return rows


@torch.no_grad()
def measure(tokens, panel):
    folder = ROOT / "milestones" / f"token_{tokens:012d}"
    manifest = json.loads((folder / "manifest.json").read_text())
    state_file = folder / "state.pt"
    wanted = next(item["sha256"] for item in manifest["files"] if item["path"] == "state.pt")
    assert manifest["complete"] and digest(state_file) == wanted
    state = torch.load(state_file, map_location="cpu", mmap=True, weights_only=False)
    assert state["tokens_seen"] == tokens
    with torch.device("meta"):
        model = DenseAlignedMoE(state["extra_training_state"]["model_config"])
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.eval()
    features, margins = [], []
    captured = []
    hook = model.blocks[BLOCK].register_forward_hook(lambda _layer, _inputs, value: captured.append(value))
    try:
        for start in range(0, len(panel), 12):
            rows = panel[start:start + 12]
            lengths = torch.tensor([len(row["input_ids"]) for row in rows], dtype=torch.long)
            max_length = int(lengths.max())
            ids = torch.zeros((len(rows), max_length), dtype=torch.long)
            mask = torch.arange(max_length)[None] < lengths[:, None]
            ids[mask] = torch.tensor([token for row in rows for token in row["input_ids"]])
            positions = (torch.arange(len(rows)), lengths - 1)
            choices = torch.tensor([row["choice_ids"] for row in rows], dtype=torch.long)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                _, native = model.forward_features(ids, attention_mask=mask)
                logits = torch.einsum("bi,bki->bk", native[positions], model.output_weight[choices]).float()
            margins.append((logits[:, 0] - logits[:, 1]).numpy())
            features.append(captured.pop()[positions].float().numpy())
    finally:
        hook.remove()
    return np.concatenate(features).astype(np.float64), np.concatenate(margins).astype(np.float64), wanted


def family_mean(values):
    return values.reshape(-1, 4, *values.shape[1:]).mean(1)


def coefficient(predictor, target):
    a = predictor - predictor.mean(axis=0, keepdims=True)
    b = target - target.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.divide((a * b).sum(axis=0), norm, out=np.zeros_like(norm), where=norm > 0)


def interval(a, b, draw):
    values = []
    for idx in draw:
        if np.ptp(a[idx]) > 0 and np.ptp(b[idx]) > 0:
            values.append(coefficient(a[idx], b[idx]))
    lo, hi = np.quantile(values, [.025, .975]) if values else (float("nan"), float("nan"))
    return {"r": float(coefficient(a, b)), "ci_low": float(lo), "ci_high": float(hi)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    panel = build_tasks(tokenizer)
    (args.out / "a0_two_hop_frozen_panel.json").write_text(json.dumps(panel, indent=2) + "\n")
    fit = np.array([row["split"] == "fit" for row in panel])
    sign = np.array([row["sign"] for row in panel])
    rng = np.random.default_rng(20261129)
    random = rng.normal(size=(1024, 256))
    random /= np.linalg.norm(random, axis=0)
    draw = rng.integers(32, size=(4000, 32))
    time_data = []
    state_results = []
    for tokens in STEPS:
        h, native, source_sha = measure(tokens, panel)
        direction = (h[fit] * sign[fit, None]).mean(0)
        direction /= np.linalg.norm(direction)
        projected = h @ np.column_stack((direction, random))
        scale = projected[fit].std(0).clip(1e-12)
        assert len(native[~fit]) == 32 * 4 and np.isfinite(native).all()
        signed_native = native[~fit] * sign[~fit]
        score = family_mean(projected[~fit] * sign[~fit, None] / scale)
        margin = family_mean(signed_native)
        random_r = coefficient(score[:, 1:], margin[:, None])
        result = dict(tokens=tokens, checkpoint_sha256=source_sha, native_mean_correct_margin=float(signed_native.mean()),
                      native_pair_choice_accuracy=float((signed_native > 0).mean()),
                      all_four_prompt_variants_correct=float((signed_native.reshape(-1, 4) > 0).all(1).mean()),
                      holdout_margin_association=interval(score[:, 0], margin, draw),
                      random_r_95= np.quantile(random_r, [.025, .975]).tolist())
        state_results.append(result)
        time_data.append((score, margin))
        print(result, flush=True)
    changes = []
    for earlier, later in ((0, 1), (1, 2), (0, 2)):
        diff_score = time_data[later][0] - time_data[earlier][0]
        diff_margin = time_data[later][1] - time_data[earlier][1]
        random_r = coefficient(diff_score[:, 1:], diff_margin[:, None])
        changes.append(dict(earlier=STEPS[earlier], later=STEPS[later],
                            delta_correlation=interval(diff_score[:, 0], diff_margin, draw),
                            delta_mean_correct_margin=float(diff_margin.mean()),
                            random_r_95=np.quantile(random_r, [.025, .975]).tolist(),
                            random_abs_percentile=float((np.abs(random_r) < abs(coefficient(diff_score[:, 0], diff_margin))).mean())))
    receipt = dict(checkpoint_asset=ASSET, tokenizer_sha256=digest(TOKENIZER), model="A0 R03, native self-routing",
                   hook="block index 3 output at final visible prompt position", input_dtype="CPU BF16 autocast, two vocabulary rows only",
                   fit_families=24, heldout_families=32, options_per_prompt=2, families_per_style=16,
                   bootstrap="4,000 paired resamples of held-out family; all four variants travel together",
                   random_directions="256 unit isotropic directions reused across checkpoints and standardized on fit prompts",
                   states=state_results, changes=changes)
    (args.out / "a0_two_hop_time.json").write_text(json.dumps(receipt, indent=2) + "\n")
    np.savez_compressed(args.out / "a0_two_hop_family_scores.npz",
                        tokens=np.array(STEPS), scores=np.array([state[0] for state in time_data]),
                        margins=np.array([state[1] for state in time_data]))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
