"""Verify model, live data smoke, restart, and logged coordinates before submit."""
import hashlib
import json
import math
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root, attempt = Path(sys.argv[1]), sys.argv[2]
receipts = root / "receipts"
smoke = root / "smoke_real_01"
release = root / f"release_{attempt}"


def load(path):
    return json.loads(path.read_text())


assert load(receipts / "architecture_02.json")["status"] == "PASS"
assert load(receipts / "a0_contract.json")["status"] == "PASS"
assert load(smoke / "run_status.json") == dict(status="SMOKE_PASS", step=6, training_tokens_seen=6*262144)
history = [json.loads(line) for line in (smoke / "history.jsonl").read_text().splitlines()]
train = [row for row in history if row["event"] == "train"]
assert [row["step"] for row in train] == list(range(1, 7))
assert [row["training_tokens_seen"] for row in train] == [n*262144 for n in range(1, 7)]
assert all(math.isfinite(row[key]) for row in train for key in (
    "train_nll", "total_loss", "grad_norm", "sae_reconstruction", "expert_balance"))
assert all(row["peak_reserved_gib"] < .94*row["gpumem_gib"] for row in train)
assert all(row["batch_mask_sha256"] for row in train)
starts = [row for row in history if row["event"] == "start"]
config_sha = hashlib.sha256((release / "config.json").read_bytes()).hexdigest()
assert [row["start_step"] for row in starts] == [0, 5]
assert all(row["config_sha256"] == config_sha for row in starts)
assert starts[0]["parameters"] == 608652292 and len(starts[0]["target_rankone_modules"]) == 24
assert all(load(smoke / f"checkpoint_{step:08d}.json")["tokens"] == step*262144 for step in (5, 6))
grad = next(row["groups"] for row in history if row["event"] == "first_step_gradients" and row["pure_ntp"])
assert len(grad) == 4 and all(math.isfinite(v) and v > 0 for v in grad.values())
valid = [row for row in history if row["event"] == "validation"]
assert [row["step"] for row in valid] == [0, 5, 6]
assert all(row["valid_targets"] == 65536 and math.isfinite(row["validation_nll"]) for row in valid)
tags = ("tokens/train_lm_loss", "tokens/train_total_loss", "updates/train_lm_loss",
        "tokens/loss_component/sae_reconstruction_raw", "tokens/loss_component/expert_balance_weighted",
        "progress/tokens_seen")
events = list((smoke / "tensorboard").glob("**/events.out.tfevents.*"))
accumulators = [EventAccumulator(str(event)).Reload() for event in events]
for tag in tags:
    records = [item for acc in accumulators if tag in acc.Tags()["scalars"] for item in acc.Scalars(tag)]
    assert len(records) == 6 and len({item.step for item in records}) == 6, (tag, records)
    assert all(math.isfinite(item.value) for item in records)
summary = dict(status="PASS", config_sha256=config_sha,
               release_manifest_sha256=hashlib.sha256((receipts / f"release_{attempt}.sha256").read_bytes()).hexdigest(),
               pure_ntp_encoder_grad_norms=grad, smoke_steps=6, real_tokens=6*262144,
               validation_nll_by_step={row["step"]:row["validation_nll"] for row in valid},
               peak_reserved_gib=max(row["peak_reserved_gib"] for row in train),
               restart_checkpoint=5, resumed_step=6, tensorboard_files=[str(p) for p in events])
(receipts / f"qualification_{attempt}.json").write_text(json.dumps(summary, indent=2)+"\n")
print(json.dumps(summary))
