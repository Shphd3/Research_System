"""Track a fitted teacher-defined tail code across the same A0 task panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from conditional_capacity_a0_task import STEPS, TOKENIZER, coefficient, family_mean, interval, measure
from conditional_capacity_e16 import DICTIONARY, TREE, data, digest
from e16_base import BASE, SAE, LAYER, MLPInputCaptured, load_teacher


@torch.no_grad()
def encode_panel(panel, teacher_identity):
    assert digest(BASE / "model.safetensors") == teacher_identity["model_weights_sha256"]
    assert digest(BASE / "config.json") == teacher_identity["model_config_sha256"]
    assert digest(SAE) == teacher_identity["sae_sha256"] and digest(BASE / "tokenizer.json") == digest(TOKENIZER)
    model, sae = load_teacher(device="cpu")

    def capture(_module, args):
        raise MLPInputCaptured(args[0])

    batches = []
    hook = model.layers[LAYER].mlp.register_forward_pre_hook(capture)
    try:
        for start in range(0, len(panel), 12):
            inputs = [row["input_ids"] for row in panel[start:start + 12]]
            length = torch.tensor([len(row) for row in inputs])
            mask = torch.arange(length.max())[None] < length[:, None]
            data_ids = torch.zeros_like(mask, dtype=torch.long)
            data_ids[mask] = torch.tensor([token for row in inputs for token in row])
            try:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    model(input_ids=data_ids, attention_mask=mask, use_cache=False)
            except MLPInputCaptured as result:
                hidden = result.activation[torch.arange(len(inputs)), length - 1]
            else:
                raise RuntimeError("Teacher did not reach the expected E16 hook")
            value, index = sae.encoder(hidden.float()).relu().topk(32, dim=1, sorted=False)
            batches.append((index.numpy(), value.numpy()))
    finally:
        hook.remove()
    return tuple(np.concatenate(x) for x in zip(*batches))


def build_choice(indices, values, fit, sign, seed):
    count = np.zeros(DICTIONARY, dtype=np.int64)
    for shard in range(8):
        ids, strength = data("DEV", shard)
        count += np.bincount(ids[strength > 0], minlength=DICTIONARY)
    low_cut = np.median(count[count >= 20])
    y = np.zeros((len(indices), DICTIONARY), dtype=np.float32)
    np.put_along_axis(y, indices, values, axis=1)
    support = ((y[fit] > 0).reshape(-1, 4, DICTIONARY).any(1)).sum(0)
    fit_association = (y[fit] * sign[fit, None]).mean(0) / y[fit].std(0).clip(1e-12)
    eligible = (support >= 6) & (count >= 20) & (count <= low_cut) & (np.abs(fit_association) > 1e-6)
    support_report = dict(tail_dev_count_at_least=20, tail_dev_count_at_most=low_cut,
                          fit_min_background_support=6, tail_features_with_nonzero_held_fit_support=int(eligible.sum()),
                          max_fit_background_support_among_tail=int(support[(count >= 20) & (count <= low_cut)].max()))
    if not eligible.any():
        return {}, y, support_report
    candidates = np.flatnonzero(eligible)
    primary = int(candidates[np.argmax(np.abs(fit_association[candidates]))])
    distance = np.abs(np.log(count.clip(1) / count[primary])) + .2 * np.abs(support - support[primary])
    matches = candidates[np.argsort(distance[candidates], kind="stable")]
    matches = matches[matches != primary][:10]
    controls = dict(teacher_tail=primary)
    if len(matches):
        controls["nearby_frequency_control"] = int(np.random.default_rng(seed).choice(matches))
    common = np.flatnonzero((support >= 6) & (count > low_cut) & (np.abs(fit_association) > 1e-6))
    if len(common):
        controls["common_control"] = int(common[np.argmax(np.abs(fit_association[common]))])
    choices = {name: dict(feature=key, dev_activation_count=int(count[key]), fit_backgrounds=int(support[key]),
                          fit_signed_association=float(fit_association[key]), direction_orientation=float(np.sign(fit_association[key])))
               for name, key in controls.items()}
    return choices, y, support_report


def regress(x, y, fit):
    centered = x - x[fit].mean(0)
    gram = centered[fit] @ centered[fit].T
    penalty = .1 * np.trace(gram) / len(gram)
    standardized = (y - y[fit].mean()) / y[fit].std().clip(1e-12)
    fitted = centered[fit].T @ np.linalg.solve(gram + penalty * np.eye(len(gram)), standardized[fit])
    return centered @ fitted, standardized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    base_path = args.out / "a0_two_hop_frozen_panel.json"
    panel = json.loads(base_path.read_text())
    fit = np.array([row["split"] == "fit" for row in panel])
    sign = np.array([row["sign"] for row in panel])
    teacher = json.loads((TREE / "e16_tree_manifest.json").read_text())["teacher"]
    indices, values = encode_panel(panel, teacher)
    np.savez_compressed(args.out / "a0_two_hop_qwen06_e16.npz", indices=indices, values=values)
    choices, y, support = build_choice(indices, values, fit, sign, seed=112940)
    result = dict(teacher=teacher, panel_sha256=digest(base_path), choices=choices, support=support,
                  source_hook="Qwen3-0.6B L27 pre-MLP last visible token, CPU BF16 scores→FP32 E16 positive Top32",
                  freq_source="DCLM oracle DEV E16 shards 00–07, positive assignments only",
                  task_scope="24 fit and 32 held-out task backgrounds, same variants and A0 checkpoints")
    frozen = args.out / "teacher_tail_frozen_choice.json"
    frozen.write_text(json.dumps(result, indent=2) + "\n")
    print("TEACHER_CHOICES", json.dumps(result), flush=True)
    if not choices:
        result["status"] = "INSUFFICIENT_FIT_TAIL_SUPPORT"
    else:
        rng = np.random.default_rng(112941)
        draws = rng.integers(32, size=(4000, 32))
        random = rng.normal(size=(1024, 256))
        random /= np.linalg.norm(random, axis=0)
        steps = []
        for tokens in STEPS:
            h, margins, sha = measure(tokens, panel)
            random_scores = h @ random
            rep = family_mean(random_scores[~fit] * sign[~fit, None] / random_scores[fit].std(0).clip(1e-12))
            native = family_mean(margins[~fit] * sign[~fit])
            step = dict(tokens=tokens, sha256=sha, native=native, random=rep, measured={})
            for name, choice in choices.items():
                predicted, expected = regress(h, y[:, choice["feature"]], fit)
                orient = sign[~fit] * choice["direction_orientation"]
                p, target = family_mean(predicted[~fit] * orient), family_mean(expected[~fit] * orient)
                step["measured"][name] = dict(teacher_readout=interval(p, target, draws), scores=p,
                                               native_margin=interval(p, native, draws),
                                               teacher_heldout_backgrounds=int((y[~fit, choice["feature"]].reshape(-1, 4) > 0).any(1).sum()))
            steps.append(step)
        changes = []
        for early, late in ((0, 1), (1, 2), (0, 2)):
            old, new = steps[early], steps[late]
            delta = new["native"] - old["native"]
            comparison = {name: interval(new["measured"][name]["scores"] - old["measured"][name]["scores"], delta, draws)
                          for name in choices}
            null = coefficient(new["random"] - old["random"], delta[:, None])
            changes.append(dict(earlier=old["tokens"], later=new["tokens"], comparison=comparison,
                                same_norm_random_r_95=np.quantile(null, [.025, .975]).tolist()))
        result.update(status="MEASURED", state_measurements=[dict(tokens=step["tokens"], sha=step["sha256"],
            measurements={name: {key: value for key, value in arm.items() if key != "scores"}
                          for name, arm in step["measured"].items()}) for step in steps], changes=changes)
    (args.out / "a0_two_hop_teacher_tail.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
