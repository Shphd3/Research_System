"""Run the exact formal frozen evaluator on the real-data smoke checkpoint."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from a0_formal import import_native, sha, write
from detail_model import RankOneDetailA0
from run_detail import frozen_eval, read_rows
from train import prepare_rank_shapes

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True, type=Path)
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
cfg = json.loads(args.config.read_text())
device = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
native, *_ = import_native(cfg)
checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
assert checkpoint["config_digest"] == sha(args.config)
model = RankOneDetailA0(native(cfg["a0_reference"]["native_contract"]["model"]), cfg)
prepare_rank_shapes(model, checkpoint["ranks"])
model.load_state_dict(checkpoint["model"], strict=True)
model.to(device)
step, tokens = checkpoint["step"], checkpoint["tokens"]
del checkpoint
result, _ = frozen_eval(model, cfg, 0, device, step, tokens, args.out, None)
assert model.training and result["bias_unchanged"]
reference = Path(cfg["run"]["out_dir"]).parent / "receipts/a0_200_positions.npz"
with np.load(reference) as replay:
    a0 = replay["results"].sum(axis=0)
    a0_tokens = int(replay["tokens"])
known = next(row for row in read_rows(cfg["evaluation"]["paired_a0_eval"])
             if row.get("tokens_seen") == a0_tokens and row.get("bins"))
assert all(row["occurrences"] == candidate["occurrences"] == int(a0[i+1, 1])
           for i, (row, candidate) in enumerate(zip(known["bins"], result["bins"])))
assert math.isclose(float(a0[0, 0]/a0[0, 1]), known["lm_loss"], abs_tol=1e-3)
assert math.isclose(float(a0[1, 0]/a0[1, 1]), known["bins"][0]["nll"], abs_tol=1e-3)
write(args.out / "qualification.json", dict(status="PASS", config_sha256=sha(args.config),
      evaluator_sha256=sha(Path(__file__).with_name("paired_readout.py")),
      runner_sha256=sha(Path(__file__).with_name("run_detail.py")), validation=result))
print(json.dumps(result), flush=True)
