"""End-to-end numerical and inventory checks for all thirty completed E03 micro runs."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import numpy as np
import pandas as pd

from micro_model import ARMS, CONTROL_SOURCE
from micro_summary import SEEDS, OUT
from micro_train import write_json


def digest(file):
    with file.open("rb") as stream:
        h=hashlib.sha256()
        for piece in iter(lambda:stream.read(2**20),b""):
            h.update(piece)
    return h.hexdigest()


def audit_one(item):
    path,arm,seed=item
    run=path/f"{arm}_{seed}"
    meta=json.loads((run/"complete.json").read_text())
    config=json.loads((run/"config.json").read_text())
    assert meta["arm"]==arm and meta["seed"]==seed and meta["steps"]==1000 and meta["batch"]==32
    assert config["capacity"]["active"]==17628448 and meta["prediction_tokens"]==32000
    assert digest(run/"model.pt")==meta["checkpoint_sha256"]
    update=pd.read_csv(run/"updates.csv")
    assert np.array_equal(update.step.to_numpy(),np.arange(1,1001))
    assert np.isfinite(update[["lm","total","grad_norm"]].to_numpy()).all()
    assert len(list(run.glob("val_*.npz")))==21
    cache=pd.read_csv(run/"monitor/cache.csv")
    assert sorted(cache.step.unique())==sorted({*range(0,1001,50),75,525,575,625,675})
    assert np.isfinite(cache[["top1","erank_energy","erank_sv"]].to_numpy()).all()
    expected=[f"{choice}_{distance}.npz" for choice in ["orig","key_edit","irrel_edit","matched_ctrl_orig","matched_ctrl_edit"] for distance in [0,128,256]]
    assert set(expected)=={p.name for p in (run/"predictions").glob("*.npz")}
    maxerr=0;disagreements=0
    for f in expected:
        with np.load(run/"predictions"/f) as data:
            assert len(data["gold"])==4096 and np.array_equal(data["row_id"],np.arange(4096))
            assert data["scores_four"].shape==(4096,4) and data["scores16"].shape==(4096,16)
            assert np.array_equal(data["pred"],data["scores_four"].argmax(1))
            maxerr=max(maxerr,float(data["direct_maxerr"].max()))
            disagreements+=int((data["direct_pred"]!=data["pred"]).sum())
    return dict(arm=arm,seed=seed,hardware=config["hardware"],order=config["row_order_sha256"],
                prefix_tokens=meta["prefix_tokens"],prediction_tokens=meta["prediction_tokens"],views=len(expected),
                correct_checksum=True,max_fp32_difference=maxerr,fp32_argmax_disagreements=disagreements)


def audit(root):
    with ThreadPoolExecutor(max_workers=3) as pool:
        runs=list(pool.map(audit_one,[(root,arm,s) for arm in ARMS for s in SEEDS]))
    for s in SEEDS:
        assert len({r["order"] for r in runs if r["seed"]==s})==1
    assert len({r["prefix_tokens"] for r in runs})==1
    a=root/"analysis"
    source=pd.read_csv(a/"control_load_audit.csv")
    assert len(source)==len(SEEDS)*len(CONTROL_SOURCE)*16 and source.equal_load.all()
    assert source[source.scope=="every_training_batch"].n.sum()==9000
    curves=pd.read_csv(a/"validation_curves_paired.csv")
    assert len(curves)==len(ARMS)*21*2
    cases=pd.read_csv(a/"case_pairs_all_predictions.csv")
    assert len(cases)==len(ARMS)*len(SEEDS)*8*15
    for s in SEEDS:
        case=pd.read_csv(a/f"same_dossier_wording_{s}.csv")
        assert len(case)==len(ARMS)*24
    for tag in ["patch128","patch128_fp32trunk","patch128_exactsign"]:
        t=pd.read_csv(a/f"{tag}_simultaneous16.csv")
        assert len(t)==16 and set(t.family_size)=={16} and set(t.draws)=={1000}
    for arm in ["G2","G4"]:
        for s in SEEDS:
            d=json.loads((root/f"{arm}_{s}/readout_patch_128_exactsign/receipt.json").read_text())
            assert d["n"]==128 and d["relative_norm_rounding_error_p95"]==0.
    residual=pd.read_csv(a/"metrics.csv")
    assert np.isfinite(residual[["mean","lo","hi"]].to_numpy()).all()
    assert (residual.lo<=residual.hi).all()
    manifest=dict(checkpoints=len(runs),actual_model_sha256_verified=True,each_active_parameters=17628448,
                  cumulative_valid_targets_per_run=32000,unpadded_prefix_tokens_per_run=runs[0]["prefix_tokens"],
                  train_order_paired_per_seed=True,test_rows_per_run=4096*15,all_fp32_rows=sum(4096*r["views"] for r in runs),
                  maximum_four_candidate_fp32_discrepancy=max(r["max_fp32_difference"] for r in runs),
                  candidate_argmax_disagreements=sum(r["fp32_argmax_disagreements"] for r in runs),
                  random_matched_training_batches=9000,random_matched_test_panels=135,
                  primary_spectral_snapshots_per_run=26,training_updates_per_run=1000,
                  prespecified_case_predictions=len(cases),supplementary_same_dossier_predictions=720,
                  layer_patch_models_seeds=6,patch_panel_questions_per_seed=128,
                  exact_sign_per_coordinate_test=True,runs=runs)
    write_json(a/"verification.json",manifest)
    print("all 30 runs verified",manifest["candidate_argmax_disagreements"],"argmax differences",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=OUT);audit(p.parse_args().root)
