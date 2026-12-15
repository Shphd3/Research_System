"""Evaluate the known family permutation after two genuinely model-predicted lookup values."""
import argparse
import os
import numpy as np
from a_data import OUT, Dataset, ANSWERS
from a_model import LookupModel
from a_curriculum import prepare_runtime,evaluate
from a_stage2 import SEEDS, gate_status
from data_panel import CODE, CANDIDATES
from train_split import dump


def run(seed):
    prepare_runtime();gate=gate_status();assert gate["passed"]
    model=LookupModel.from_checkpoint(gate["checkpoints"][str(seed)])
    out=OUT/"fixed_rule"/str(seed);out.mkdir(parents=True,exist_ok=True)
    for distance in (0,128,256):
        for variant in ("","flip","ctrl"):
            target=out/f"d{distance}_{variant or 'orig'}.npz"
            if target.is_file():continue
            panel=Dataset("test",variant,distance)
            if not distance and not variant:
                with np.load(OUT/f"{gate['mode']}_{seed}"/"test_predictions.npz") as d:r=dict(d)
            else:
                _,r=evaluate(model,panel,gate["mode"],"cuda",128 if not distance else 32)
            # Family privileges identical to oracle experts. Only u is generated into
            # the prompt. Mapping predicted z to y below needs no further Qwen forward.
            mapped=np.asarray([ANSWERS[CANDIDATES.index(CODE[int(f)][int(z)])] for f,z in zip(panel.d["family"],r["z_pred"])])
            temp=out/f"d{distance}_{variant or 'orig'}.tmp.npz"
            np.savez_compressed(temp,pred=mapped,labels=panel.d["labels"],u_pred=r["u_pred"],z_pred=r["z_pred"],
                              u_gold=r["middle"],z_gold=r["end"],combo=r["combo"],freq=r["freq"],base_id=r["base_id"])
            os.replace(temp,target)
    dump(out/"result.json",dict(seed=seed,method="analytic known rule applied to predicted endpoint, no supplied z"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);run(p.parse_args().seed)
