#!/usr/bin/env python3
"""Audit state retention, data continuity, and clocks for the GBS4 experiment."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path("/mnt/workspace/odt/qwen3_rankone")
SOURCE = ROOT / "experiments/0p6b_direction_stability_s099_lr_20261104"
QUEUE = ROOT / "experiments/0p6b_direction_gbs4_lr_20261106"
SOURCE_STEP = 7629


def digest_batch(x, y):
    value = hashlib.sha256()
    value.update(x.contiguous().numpy().tobytes())
    value.update(y.contiguous().numpy().tobytes())
    return value.hexdigest()


def write(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    sys.path.insert(0, str(QUEUE / "src"))
    from data import BinaryTokenCorpus
    source_checkpoint = SOURCE / "runs/rankone_cos/checkpoint_paused_00007629.pt"
    migrated_checkpoint = QUEUE / "checkpoints/checkpoint_gbs4_from_s7629.pt"
    source = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    migrated = torch.load(migrated_checkpoint, map_location="cpu", weights_only=False)
    config = json.loads((QUEUE / "configs/rankone_cos_s7629_lr1_d1.json").read_text())
    contract = migrated["data_contract"]
    assert migrated["step"] == 0 and migrated["world_size"] == 32
    assert contract["grad_accum_steps"] == 4 and contract["micro_batch_size"] == 4
    assert contract["tokens_per_optimizer_step"] == 1048576
    assert contract["training_token_offset"] == source["data_position"]["tokens_seen"]
    assert contract["train_sequence_offset"] == source["data_position"]["next_global_sequence"]
    assert migrated["optimizer"] and migrated["scheduler"] and len(migrated["rng_states"]) == 32
    corpus_old = BinaryTokenCorpus(config["data"]["manifest"], config["model"]["max_seq_len"],
                                   config["model"]["vocab_size"])
    corpus_new = BinaryTokenCorpus(config["data"]["manifest"], config["model"]["max_seq_len"],
                                   config["model"]["vocab_size"])
    corpus_new.train_sequence_offset = contract["train_sequence_offset"]
    hashes = []
    for micro_step in range(4):
        rank_hashes = []
        for rank in range(32):
            old_x, old_y = corpus_old.batch("train", SOURCE_STEP + micro_step, 0, rank,
                                            4, 32, 1, torch.device("cpu"))
            new_x, new_y = corpus_new.batch("train", 0, micro_step, rank,
                                            4, 32, 4, torch.device("cpu"))
            old_hash, new_hash = digest_batch(old_x, old_y), digest_batch(new_x, new_y)
            if old_hash != new_hash:
                raise RuntimeError(f"data mismatch at micro={micro_step}, rank={rank}")
            rank_hashes.append(new_hash)
        hashes.append(rank_hashes)
    for name in ["rankone_cos_s7629_lr1_d1", "rankone_cos_s7629_lr1p5_d1",
                 "rankone_cos_s7629_lr2_d1", "rankone_cos_s7629_lr4_d1"]:
        cfg = json.loads((QUEUE / "configs" / f"{name}.json").read_text())
        assert cfg["training"]["grad_accum_steps"] == 4
        assert cfg["rankone"]["direction_stability"]["interval_steps"] == 125
        assert cfg["rankone"]["direction_stability"]["phase_offset_steps"] == 93
        assert cfg["rankone"]["residual_lr"]["ramp_steps"] == 16
        assert cfg["token_continuation"]["reference_step_scale"] == 4
    tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                           cwd=QUEUE / "src", capture_output=True, text=True)
    if tests.returncode:
        raise RuntimeError(tests.stdout + tests.stderr)
    report = {
        "status": "pass",
        "source_step": SOURCE_STEP,
        "training_token_offset": contract["training_token_offset"],
        "train_sequence_offset": contract["train_sequence_offset"],
        "new_tokens_per_optimizer_step": contract["tokens_per_optimizer_step"],
        "matched_micro_steps": 4,
        "matched_ranks_per_micro_step": 32,
        "next_batch_hashes": hashes,
        "reference_steps_first_five": [SOURCE_STEP + 4 * step for step in range(5)],
        "direction_check_steps_first_five": [93 + 125 * index for index in range(5)],
        "unit_tests": tests.stdout + tests.stderr,
    }
    write(QUEUE / "reports/prelaunch_audit.json", report)
    print(json.dumps({key: value for key, value in report.items()
                      if key != "next_batch_hashes"}, indent=2))


if __name__ == "__main__":
    main()
