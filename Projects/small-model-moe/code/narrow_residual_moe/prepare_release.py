"""Freeze one AFS execution package from locally checked project sources."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
EXPERIMENTS = Path("/data/250010109/MoE_Router/experiments")
A0 = EXPERIMENTS / "20261031_dense_order_aligned_moe_baseline"
SD = EXPERIMENTS / "1125_sd_moe"
FILES = ["config.json", "narrow_moe.py", "train_candidate.py", "worker.py", "heldout.py", "run_acp_worker.sh", "local_check.py"]
DEPENDENCIES = [A0 / f"moe_baseline/{name}" for name in ("model.py", "train.py", "token_policy.py", "data_stream.py")]
DEPENDENCIES += [A0 / "configs/formal.json", A0 / "audit/frozen_sources.json", A0 / "audit/dense10b_expected_fingerprints.json"]
DEPENDENCIES += [A0 / f"inputs/rng_rank_{rank:05d}.pt" for rank in range(4)]
DEPENDENCIES += [SD / "multinode.py", SD / "rdma.py"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_root", type=Path)
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    qualification = json.loads((root / "evidence/local_cpu_check_final.json").read_text())
    assert qualification["status"] == "PASS" and qualification["config_sha256"] == sha256(HERE / "config.json")
    location = root / "release"
    location.mkdir()
    for name in FILES:
        shutil.copyfile(HERE / name, location / name)
    dependencies = {str(path): sha256(path) for path in DEPENDENCIES}
    frozen_a0 = json.loads((A0 / "audit/frozen_sources.json").read_text())["sha256"]
    for filename, expected in frozen_a0.items():
        path = A0 / filename
        assert sha256(path) == expected, path
        dependencies[str(path)] = expected
    manifest = {name: sha256(location / name) for name in FILES} | dependencies
    (location / "release.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"release={location} sha256={sha256(location / 'release.json')}")


if __name__ == "__main__":
    main()
