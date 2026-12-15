"""Verify retrieval still works at the shared, hinted A2 prompt before any y update."""
import argparse
import numpy as np
import torch
from a_data import OUT, Dataset, DIGITS
from a_stage2 import stage2_ids
from a_curriculum import prepare_runtime, family_ci
from a_model import LookupModel
from train_split import dump


def run(mode,seed):
    prepare_runtime()
    base=OUT/f"{mode}_{seed}"
    model=LookupModel.from_checkpoint(base/"adapter.pt")
    panel=Dataset("val");rows=[]
    with torch.inference_mode():
        for i in range(0,len(panel),128):
            r=panel.take(np.arange(i,min(i+128,len(panel))))
            ids,pos=stage2_ids(model,r,mode,"cuda",True)
            rows.append(model.scores(ids,pos,DIGITS)[:,0].cpu().numpy())
    pred=np.concatenate(rows).argmax(1);ok=pred==panel.d["end"]
    np.savez_compressed(base/"hint_check_val.npz",pred=pred,gold=panel.d["end"],combo=panel.d["combo"])
    dump(base/"hint_check.json",dict(n=len(ok),accuracy=float(ok.mean()),ci=family_ci(ok,panel.d["combo"]),
                            family_text=True,provided_u=False,provided_z=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",required=True);p.add_argument("--seed",type=int,required=True)
    a=p.parse_args();run(a.mode,a.seed)
