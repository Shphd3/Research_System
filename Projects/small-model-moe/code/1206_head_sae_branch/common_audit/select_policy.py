"""Use held-out frozen evidence to qualify a frequency policy, with parent lineage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def judge(confirmation, live=None):
    a = read(confirmation)
    if not a["fixed_gates"] or not a["panel"].startswith("confirm") or not any(
            rank for pair in a["rankone"].values() for rank in pair):
        raise ValueError("Policy qualification requires independent post-extraction confirmation.")
    n, g = a["nll"][0], a["gradient_coherence"][0]
    no_material_loss = n["ci95"][1][0][1] <= .001 and n["ci95"][1][1][1] <= .002
    tail_gain = n["ci95"][1][1][1] < 0
    alignment_gain = (g["ci95"][0][1][1] > 0 and
                      g["excess_over_random_delta_ci95"][0][1] > 0)
    # The frozen study and the continuation have separate questions. A
    # bounded, meaningful intervention can be a mature continuation candidate
    # even when its frozen quality improvement remains inconclusive.
    credible_gradient_harm = (g["ci95"][1][1][1] < 0 and
                              g["excess_over_random_delta_ci95"][1][1] < 0)
    measurable_reroute = a["average_switch_fraction"] > 0
    live_safe = None
    if live:
        b = read(live)
        live_safe = b["ci95"][1][0][1] <= .001 and b["ci95"][1][1][1] <= .002
    deployment_safe = no_material_loss and not credible_gradient_harm and measurable_reroute
    return dict(replace=deployment_safe and live_safe is not False,
                scientific_gain=tail_gain or alignment_gain,
                credible_gradient_harm=credible_gradient_harm, reroute_fraction=a["average_switch_fraction"],
                no_material_loss=no_material_loss, tail_gain=tail_gain, gradient_gain=alignment_gain,
                live_gate_preserves_accuracy=live_safe, strengths=a["strengths"], onset=a["onset"],
                source_checkpoint=a["checkpoint"], fixed_gate_report=str(confirmation),
                live_gate_report=str(live) if live else None)


def freeze(args):
    evidence = judge(args.confirmation, args.live)
    if not args.smoke and not (evidence["replace"] and evidence["live_gate_preserves_accuracy"]):
        raise RuntimeError(f"Evidence does not qualify a frozen replacement: {evidence}")
    # The torch preparation environment is needed only for the tiny weights file.
    import torch
    table=torch.load(args.confirmation.parent/"frequency.pt",map_location="cpu",weights_only=False)
    assert table["strengths"] == evidence["strengths"]
    manifest=read(args.parent/"manifest.json")
    assert manifest["complete"]
    args.out.mkdir(parents=True,exist_ok=True)
    weights=args.out/"feature_weights.npz"
    np.savez(weights,weights=table["weights"].numpy())
    config = dict(kind="per_head_top2_frequency", strength=evidence["strengths"], onset=evidence["onset"],
                  weights_file=weights.name, weights_sha256=sha(weights),
                  parent_checkpoint=str(args.parent.resolve()),parent_step=manifest["optimizer_step"],
                  parent_state_sha256=next(i["sha256"] for i in manifest["files"] if i["path"]=="state.pt"),
                  load_balance_weight=0, evidence=evidence,
                  calibration_checkpoint=table["checkpoint"],
                  calibration_sha256=table["state_sha256"])
    (args.out/"common_policy.json").write_text(json.dumps(config,indent=2)+"\n")
    return config


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    a=parser.parse_args()
    print(json.dumps(freeze(a) if a.parent else judge(a.confirmation,a.live),indent=2))
