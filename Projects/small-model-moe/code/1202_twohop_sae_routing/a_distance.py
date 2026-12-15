"""Distance and edit audit of a gated-out endpoint predictor, distinct from A2 answer accuracy."""
import argparse
import json
import os
import numpy as np
from a_curriculum import prepare_runtime, evaluate
from a_data import OUT, Dataset
from a_model import LookupModel
from a_stage2 import gate_status
from train_split import dump


def run(seed):
    prepare_runtime()
    gate=gate_status()
    if not gate or not gate["complete"] or gate["passed"]:raise RuntimeError("Wrong branch")
    model=LookupModel.from_checkpoint(gate["checkpoints"][str(seed)])
    out=OUT/"endpoint_distance"/str(seed);out.mkdir(parents=True,exist_ok=True)
    summaries={}
    for dist in (0,128,256):
        for variant in ("","flip","ctrl"):
            target=f"d{dist}_{variant or 'orig'}";path=out/(target+".npz")
            if path.exists():continue
            rows=Dataset("test",variant,dist)
            m,r=evaluate(model,rows,gate["mode"],"cuda",128 if not dist else 48)
            temp=out/(target+".tmp.npz")
            np.savez_compressed(temp,pred=r["z_pred"],labels=r["end"],combo=r["combo"],freq=r["freq"],
                                base_id=r["base_id"],logits=r["z_scores"])
            os.replace(temp,path)
            summaries[target]=m
    dump(out/"result.json",dict(arm="failed_gate_endpoint_diagnostic",seed=seed,metrics=summaries))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);run(p.parse_args().seed)
