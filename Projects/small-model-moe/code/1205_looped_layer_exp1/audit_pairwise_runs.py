"""Verify the completed adjacent-loop comparisons from their durable records."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import torch

from migrate_checkpoint import sha
from plot_run import read
from replay_pairwise_checkpoints import FORKS, TARGETS_PER_UPDATE


def rows_by_key(events, kind, loops):
    return {row["step"]: row for row in events if row["kind"] == kind and row["loops"] == loops}


def sequence_of_checks(events, start, end, depth):
    expected = range((start // 1000 + 1) * 1000, end + 1, 1000)
    record = rows_by_key(events, "eval", depth)
    missing = [step for step in expected if step not in record]
    for step in set(expected).intersection(record):
        row = record[step]
        assert row["tokens"] == step * TARGETS_PER_UPDATE
        assert math.isfinite(row["eval/loss"]) and math.isfinite(row["eval/low_loss"])
        assert row["eval/low_tokens"] == 80176
        if "eval/sae_rare_loss" in row:
            assert math.isfinite(row["eval/sae_rare_loss"]) and row["eval/sae_rare_tokens"] == 1016983
    return record, missing


def verify_learning_rates(fixed, added, r, start, end):
    earlier = rows_by_key(fixed, "train", r)
    later = rows_by_key(added, "train", r + 1)
    shared = sorted(step for step in earlier.keys() & later.keys() if start < step <= end)
    assert len(shared) >= (end - start) // 10 - 3
    for step in shared:
        before, after = earlier[step], later[step]
        assert before["tokens"] == after["tokens"] == step * TARGETS_PER_UPDATE
        assert before["train/target_tokens_per_update"] == after["train/target_tokens_per_update"] == TARGETS_PER_UPDATE
        expected = 0.0003 * (0.1 + 0.9 * min(1.0, (step - start - 1) / 500))
        assert math.isclose(before["train/lr"], expected, abs_tol=1e-10)
        assert math.isclose(after["train/lr"], expected, abs_tol=1e-10)
    return len(shared)


def evidence(root, recorded):
    arms = {}
    for arm, depth, source_step, end in (("fixed_r2_matched", 2, 30000, 41000),
                                          ("fixed_r3_parallel", 3, 41000, 51000),
                                          ("paired_r4_finish", 4, 48800, 51000)):
        folder = root / arm
        receipt = root / "receipts" / f"{arm}_pairwise_completed.json"
        final = folder / "final.pt"
        if not receipt.is_file() or not final.is_file():
            continue
        data = json.loads(receipt.read_text())
        assert data["status"] == "SUCCEEDED" and data["loops"] == depth and data["final_step"] == end
        assert data["manifest_sha256"] == hashlib.sha256((root / "input/bins/manifest.json").read_bytes()).hexdigest()
        config = json.loads((folder / "config.json").read_text())
        assert config["cards"] == 4
        session = Path(data["session"])
        topology = json.loads((session.parent / "node-0.json").read_text())
        assert topology["world_size"] == 4 and len(topology["devices"]) == 4
        assert all("RTX 5090" in card["name"] for card in topology["devices"])
        ranks = {int(x) for x in re.findall(r"Verified all-reduce on \S+ rank (\d+):",
                                           (session / f"{arm}-node0.log").read_text())}
        assert ranks == set(range(4))
        ck = torch.load(final, mmap=True, map_location="cpu", weights_only=False)
        assert ck["state"]["step"] == end and ck["state"]["micro_step"] == 8 * end
        assert ck["state"]["loops"] == depth and ck["state"]["finished"] == "target update reached"
        assert len(ck["optimizer"]["state"]) == 15 and ck["args"]["no_grow"]
        events = read(folder / "log.jsonl")
        evals, missing = sequence_of_checks(events, source_step, end, depth)
        assert not missing
        if source_step == data["fork_step"]:
            assert source_step in evals
        last_train = rows_by_key(events, "train", depth)[end]
        assert all(math.isfinite(last_train[tag]) for tag in ("train/loss", "train/grad_norm", "train/tokens_per_sec"))
        assert all("eval/sae_rare_loss" in row for row in evals.values())
        end_row = rows_by_key(events, "end", depth)[end]
        assert math.isclose(evals[end]["eval/loss"], end_row["eval/loss"], abs_tol=1e-5)
        for step in range((source_step // 1000 + 1) * 1000, end + 1, 1000):
            checkpoint = folder / "eval_checkpoints" / f"ckpt_step{step:08d}.pt"
            assert checkpoint.is_file(), checkpoint
        info = dict(start_step=source_step, final_step=end, evals=sorted(evals), loops=depth,
                    final_checkpoint_path=str(final), final_checkpoint_sha256=sha(final),
                    terminal_eval_nll=end_row["eval/loss"], cards=topology["devices"], training_receipt=str(receipt))
        if arm in recorded:
            info["job"] = recorded[arm]["job"]
            info["platform_state"] = recorded[arm].get("state")
        arms[arm] = info
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = args.run
    history = run / "receipts/pairwise_20261207_monitor.jsonl"
    status = {}
    if history.is_file():
        for line in history.read_bytes().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            status[row["arm"]] = row
    mainline = read(run / "main/log.jsonl") + read(run / "paired_r4_finish/log.jsonl")
    pairs = {}
    for r, start, end, fixed, _ in FORKS:
        arm = read(run / fixed / "log.jsonl")
        fixed_evals, miss_fixed = sequence_of_checks(arm, start, end, r)
        added_evals, miss_added = sequence_of_checks(mainline, start, end, r + 1)
        result = dict(fork_step=start, end_step=end, missing_fixed_evals=miss_fixed, missing_added_evals=miss_added)
        if not miss_fixed and not miss_added:
            result.update(
                common_training_steps_checked=verify_learning_rates(arm, mainline, r, start, end),
                paired_evaluations=(end - start) // 1000,
                reference_nll=fixed_evals[end]["eval/loss"], added_nll=added_evals[end]["eval/loss"],
            )
        pairs[f"{r}-{r + 1}"] = result
    receipt = dict(pairs=pairs, completed_arms=evidence(run, status), platform=status)
    (args.output / "pairwise_acceptance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(pairs=pairs, completed_arms=receipt["completed_arms"]), indent=2))


if __name__ == "__main__":
    main()
