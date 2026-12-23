"""Validate the checkpoint from the first update before resuming V7-Full."""
from pathlib import Path
import json
import math
import sys

import torch

out = Path(sys.argv[1])
run = out / "run_full"
receipts = out / "receipts"
smoke = json.loads((run / "smoke.json").read_text())
config = json.loads((run / "config.json").read_text())
expected = dict(line.split() for line in (receipts / "verify.log").read_text().splitlines()
                if line.startswith(("full_init ", "data_first ")))
assert smoke["step"] == 1 and smoke["arm"] == "full"
assert smoke["passed"] and smoke["checkpoint_roundtrip"] and smoke["tensorboard_verified"]
assert smoke["input_sha256"] == expected["data_first"]
assert smoke["initial_model_sha256"] == expected["full_init"]
assert config["model"]["kv_refresh_loops"] == list(range(1, 10))
assert config["model"]["steps"] == 76294
r = smoke["arms"]["full"]
assert (r["step"], r["tokens_seen"], r["raw_tokens_seen"]) == (1, 130944, 131072)
assert all(math.isfinite(r[k]) and r[k] > 0 for k in ("loss", "grad_norm", "lr"))
ckpt = torch.load(run / "checkpoint.pt", weights_only=True, map_location="cpu", mmap=True)
assert ckpt["config"] == config and ckpt["smoke"] == smoke and ckpt["step"] == 1
assert ckpt["sampler"]["cursor"] == 128
arm = ckpt["arms"]["full"]
assert arm["adam"]["state"] and arm["muon"] and set(arm["rng"]) == {"cpu", "cuda"}
sizes = [arm["model"][f"slot_gates.{i}.weight"].shape[0] for i in range(9)]
assert sizes == list(range(8, 41, 4))
print("PASS full step 1", json.dumps(r))
print("first data, common initialization, gates, optimizers, RNG, sampler, TB and checkpoint verified")
