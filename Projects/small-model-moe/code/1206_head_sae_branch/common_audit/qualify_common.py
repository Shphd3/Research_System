"""Tie an exact exported score policy and release to a completed resume test."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from select_policy import judge


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def verify(root, release, smoke, policy):
    receipt=read(policy)
    evidence=receipt["evidence"]
    check=judge(Path(evidence["fixed_gate_report"]),Path(evidence["live_gate_report"]))
    assert check["replace"] and check["live_gate_preserves_accuracy"]
    smoke_dir=smoke/"detail"
    s=read(smoke_dir/"resolved_config.json")
    sampled=s["router_common_policy"]
    assert sampled["weights_sha256"]==receipt["weights_sha256"]
    assert s["branch"]["load_balance_weight"]==0
    assert s["native"]["target_tokens"]==50_000_000_000 and s["physical_ranks"]==1
    a=[json.loads(x) for x in (smoke_dir/"history.jsonl").read_text().splitlines()]
    p0=sampled["parent_step"]
    assert [x["optimizer_step"] for x in a]==[p0+1,p0+2]
    assert all(x["effective_tokens_per_update"]==262144 and x["gamma"]==.1 for x in a)
    assert all(math.isfinite(x["train_lm_loss"]) and math.isfinite(x["gradient_norm"]) for x in a)
    assert all(x["detail_gradient_norms"] and all(v>0 for group in x["detail_gradient_norms"].values()
                                                 for v in group) for x in a)
    original=read(smoke_dir/f"restore_detail_{p0:08d}_rank0.json")
    restored=read(smoke_dir/f"restore_detail_{p0+1:08d}_rank0.json")
    assert all(x["data_exact"] and x["logical_cuda_rng_exact"] for x in (original,restored))
    assert all(min(x["rankone_ranks"].values())>=1 for x in a)
    assert all(set(x["residual_lr"].values())=={.0006} for x in a)
    artifact=root/"receipts"/f"release_{release}.sha256"
    subprocess.run(["sha256sum","--check","--quiet",str(artifact)],cwd=root/f"release_{release}",check=True)
    out=dict(status="PASS", release_manifest_sha256=sha(artifact), policy_sha256=sha(policy),
             evidence=check, smoke=str(smoke), smoke_steps=[p0+1,p0+2],
             formal_parent_step=receipt["parent_step"], peak_reserved_gib=max(x["peak_reserved_gib"] for x in a))
    dest=root/"receipts"/f"qualification_{release}.json"
    with dest.open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print(dest)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","smoke","policy"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--release",required=True)
    a=p.parse_args()
    verify(a.root,a.release,a.smoke,a.policy)
