"""Shared and split transition rules at equal data and forward-step budget."""
from argparse import ArgumentParser
from pathlib import Path
import itertools
import json

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter


def generator(seed):
    return torch.Generator().manual_seed(seed)


def trial(output, seed, same_rules, missing, mode):
    rng = generator(seed)
    phase_a = torch.stack([torch.randperm(6, generator=rng) for _ in range(4)])
    phase_b = phase_a.clone() if same_rules else torch.stack([torch.randperm(6, generator=rng) for _ in range(4)])
    truth = torch.stack([phase_a, phase_b])
    weights = torch.nn.Parameter(.025 * torch.randn((2, 4, 6, 6), generator=rng))
    opt = torch.optim.AdamW([weights], lr=.06, weight_decay=.001)
    writer = SummaryWriter(str(output / "tensorboard" / f"{int(same_rules)}_{int(missing)}" / mode / str(seed)))
    for step in range(1, 181):
        phase = torch.randint(2, (96,), generator=rng)
        action = torch.randint(4, (96,), generator=rng)
        if missing:
            action = torch.where(phase == 1, action % 2, action)
        state = torch.randint(6, (96,), generator=rng)
        table = weights if mode == "split" else weights.mean(0, keepdim=True).expand_as(weights)
        logits = table[phase, action, state]
        loss = F.cross_entropy(logits, truth[phase, action, state])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1, 60, 120, 180):
            writer.add_scalar("train/loss", float(loss.detach()), step * 96)
            writer.add_scalar("optimizer/step", step, step * 96)
    with torch.no_grad():
        evaluation = generator(seed + 814)
        actions = torch.randint(4, (4096, 8), generator=evaluation)
        target = torch.randint(6, (4096,), generator=evaluation)
        predicted = target.clone()
        table = weights if mode == "split" else weights.mean(0, keepdim=True).expand_as(weights)
        for loop in range(8):
            phase = int(loop >= 5)
            col = actions[:, loop]
            target = truth[phase, col, target]
            predicted = table[phase, col, predicted].argmax(-1)
        accuracy = float(predicted.eq(target).float().mean())
        correct = table.argmax(-1).eq(truth).float()
        late_missing = float(correct[1, 2:].mean())
        writer.add_scalar("holdout/final_accuracy", accuracy, 180 * 96)
    writer.close()
    return {"same_rules": same_rules, "missing_late_actions": missing, "mode": mode, "seed": seed,
            "optimizer_updates": 180, "training_transitions": 180 * 96, "holdout_trajectories": 4096,
            "final_8_accuracy": accuracy, "late_action_2_3_accuracy": late_missing,
            "global_one_step_accuracy": float(correct.mean())}


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    runs = [trial(args.output, *case) for case in itertools.product(range(121101, 121107),
                                                                   (True, False), (False, True), ("shared", "split"))]
    (args.output / "H12_transition.json").write_text(json.dumps(runs, indent=2))
    print("H12 completed", len(runs), "runs", flush=True)


if __name__ == "__main__":
    main()
