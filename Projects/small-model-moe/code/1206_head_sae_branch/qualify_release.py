"""Bind local engineering evidence to the exact release submitted to ACP."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def qualify(root, release, smoke, architecture):
    receipts = root / "receipts"
    manifest = receipts / f"release_{release}.sha256"
    subprocess.run(["sha256sum", "--check", "--quiet", str(manifest)], cwd=root / f"release_{release}", check=True)
    training = root / smoke
    fade, detail = training / "fade", training / "detail"
    source = load(fade / "source_forward.json")
    migration = load(detail / "migration.json")
    bounded = load(detail / "completion.json")
    pure = load(receipts / architecture)
    evals = rows(detail / "frozen_eval.jsonl")
    restored = load(detail / "restore_detail_00003819_rank0.json")
    f, d = rows(fade / "history.jsonl"), rows(detail / "history.jsonl")
    assert source["logits_bitwise_equal"] and source["step"] == 3816
    assert source["tokens"] == 1_000_000_000
    assert f[-1]["alpha"] == 0 and f[-1]["optimizer_step"] == migration["step"] == 3818
    assert migration["status"] == "PASS" and migration["parameters"] == 522_669_056
    assert migration["residual_optimizer_ages"] == [3818] * 8
    assert migration["new_optimizer_state_entries"] == 0
    assert pure["status"] == "PASS" and pure["parameters"] == 522_669_056
    assert pure["forced_rank_one"]["residual_lr_multiplier"] == 2.
    assert pure["dense_equivalent_top2_gradient"]
    assert pure["router_unit"]["output_gradient_expert_and_head"] == [[3, 6]]
    assert all(all(g > 0 for g in layer["encoder_per_head"])
               for layer in pure["pure_next_token_gradient"].values())
    assert restored["data_exact"] and restored["logical_cuda_rng_exact"]
    assert [a["optimizer_step"] for a in d] == [3819, 3820]
    assert [a["gamma"] for a in d] == [.05, .1]
    assert bounded["status"] == "PASS" and Path(bounded["checkpoint"]).is_dir()
    assert evals[-1]["optimizer_step"] == bounded["optimizer_step"] == 3820
    assert evals[-1]["valid_tokens"] == 2_097_152 and evals[-1]["lowest_bin_activations"] == 567_585
    assert math.isfinite(evals[-1]["overall_nll"]) and math.isfinite(evals[-1]["lowest_bin_nll"])
    for row in f + d:
        assert row["effective_tokens_per_update"] == 262_144
        assert all(math.isfinite(row[key]) for key in ("train_lm_loss", "train_total_loss", "gradient_norm"))
    assert "PASS: two CPU DDP ranks" in (receipts / "ddp_02.log").read_text()
    evidence = dict(status="PASS", release_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    smoke=smoke, architecture=str(receipts / architecture),
                    detail_relaunch=restored, eval=evals[-1], migration=migration,
                    peak_cuda_reserved_gib=max(a["peak_reserved_gib"] for a in f + d),
                    physical_smoke_gpus=1, smoke_partition="four logical A0 lanes on one H100 MIG",
                    two_rank_gloo_check=str(receipts / "ddp_02.log"),
                    micros=[load(fade / "resolved_config.json")["native"]["micro_batch_size"],
                            load(detail / "resolved_config.json")["native"]["micro_batch_size"]])
    path = receipts / f"qualification_{release}.json"
    with path.open("x") as file:
        json.dump(evidence, file, indent=2, allow_nan=False)
        file.write("\n")
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--release", required=True)
    p.add_argument("--smoke", required=True)
    p.add_argument("--architecture", required=True)
    a = p.parse_args()
    qualify(a.root, a.release, a.smoke, a.architecture)
