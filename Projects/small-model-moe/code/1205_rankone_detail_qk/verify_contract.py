"""Audit the comparison contract and replay the exact 0.5B batch boundary."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from a0_formal import import_native, sha

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
cfg = json.loads(parser.parse_args().config.read_text())
ref = cfg["a0_reference"]
assert sha(ref["resolved_config"]) == ref["resolved_sha256"]
receipt = json.loads(Path(ref["resolved_config"]).read_text())
base = receipt["config"]
assert base == ref["native_contract"] and receipt["initial_identity"] == ref["initial_identity"]
assert sha(cfg["data"]["manifest"]) == base["data_manifest_sha256"]
pairs = {"world_size":cfg["distributed"]["world_size"], "seed":cfg["run"]["seed"],
         "data_dir":cfg["data"]["training_view"], "validation_dir":cfg["data"]["validation_view"],
         "micro_batch_size":cfg["training"]["micro_batch_size"],
         "gradient_accumulation_steps":cfg["training"]["grad_accum_steps"],
         "target_tokens":50_000_000_000, "max_steps":cfg["training"]["max_steps"],
         "learning_rate":cfg["optimizer"]["lr"], "warmup_steps":cfg["optimizer"]["warmup_steps"],
         "weight_decay":cfg["optimizer"]["weight_decay"], "grad_clip":cfg["optimizer"]["grad_clip"],
         "epsilon":cfg["optimizer"]["eps"], "betas":[cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]],
         "validation_every_updates":cfg["run"]["eval_every"],
         "checkpoint_every_updates":cfg["run"]["checkpoint_every"],
         "keep_last_n_checkpoints":cfg["run"]["keep_last_checkpoints"]}
assert all(base[name] == value for name, value in pairs.items())
assert cfg["run"]["dtype"] == "bfloat16"
assert not cfg["model"]["shared_kv_pool"]["enabled"]
boundaries = base["milestone_tokens"]
cap = base["global_valid_tokens_per_update"]
assert sum(math.ceil((b-a)/cap) for a, b in zip((0, *boundaries), boundaries)) == base["max_steps"]
assert pairs["world_size"] * pairs["micro_batch_size"] * pairs["gradient_accumulation_steps"] * base["seq_len"] == cap
_, data_cls, stream, fingerprint, next_limit = import_native(cfg)
hist = json.loads((Path(ref["source_dir"]) / "audit/dense10b_expected_fingerprints.json").read_text())
data = data_cls(base["data_dir"], base["seq_len"], max_tokens=base["unique_data_tokens"])
proof = []
for index in (0, 1906, 1907, 1908, 3814, 3815):
    before = hist[index-1][2] if index else 0
    limit = next_limit(before, base["target_tokens"], set(boundaries), cap)
    ids, masks = [], []
    for lane in range(4):
        batches, picked = stream(data, base, lane, index).batches(pairs["micro_batch_size"], limit)
        ids.extend(picked)
        masks.extend(y.ne(-100).numpy() for _, y in batches)
    sig, _, _, count = fingerprint(ids, np.concatenate(masks))
    assert [sig, count, before+limit] == hist[index], (index, count, before+limit)
    proof.append(dict(step=index+1, targets=count, cumulative=before+limit, sha256=sig))
paired = [json.loads(row) for row in Path(cfg["evaluation"]["paired_a0_eval"]).read_text().splitlines()]
baseline_first = next(row for row in paired if row["optimizer_step"] == cfg["evaluation"]["at_reference_stage_step"] and row.get("bins"))
assert baseline_first["valid_tokens"] == 2_097_152
print(json.dumps(dict(status="PASS", exact_contract=pairs, format=cfg["run"]["dtype"],
                      reference_global_targets=cap, milestone_replay=proof, a0_first_paired_eval=baseline_first), indent=2))
