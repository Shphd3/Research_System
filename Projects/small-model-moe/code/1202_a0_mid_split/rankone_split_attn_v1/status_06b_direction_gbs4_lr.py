#!/usr/bin/env python3
"""Print a one-shot status snapshot for the four GBS4 trajectories."""

import json
from pathlib import Path


ROOT = Path("/mnt/workspace/odt/qwen3_rankone/experiments/0p6b_direction_gbs4_lr_20261106")
RUNS = [
    ("1x", "rankone_cos_s7629_lr1_d1"),
    ("1.5x", "rankone_cos_s7629_lr1p5_d1"),
    ("2x", "rankone_cos_s7629_lr2_d1"),
    ("4x", "rankone_cos_s7629_lr4_d1"),
]


def main():
    snapshot = []
    for label, name in RUNS:
        run = ROOT / "runs" / name
        status_path = run / "run_status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {"status": "initializing"}
        rows = []
        history = run / "history.jsonl"
        if history.exists():
            for line in history.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        trains = [row for row in rows if row.get("event") == "train"]
        extractions = [row for row in rows if row.get("event") == "rankone_extraction"
                       and row.get("training_tokens_seen", 0) >= 1999896576]
        latest = trains[-1] if trains else {}
        snapshot.append({
            "residual_lr": label,
            "run": name,
            "status": status.get("status", "unknown"),
            "local_step": latest.get("step", status.get("step")),
            "reference_step": latest.get("reference_step"),
            "tokens_billion": latest.get("training_tokens_seen", 0) / 1e9,
            "train_nll": latest.get("train_nll"),
            "tokens_per_second": latest.get("tokens_per_second"),
            "actual_residual_lr_multiplier": latest.get("residual_lr_multiplier"),
            "post_fork_extractions": len(extractions),
            "first_post_fork_extraction_tokens_billion": (
                min(row["training_tokens_seen"] for row in extractions) / 1e9
                if extractions else None
            ),
            "checkpoint": status.get("checkpoint"),
        })
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
