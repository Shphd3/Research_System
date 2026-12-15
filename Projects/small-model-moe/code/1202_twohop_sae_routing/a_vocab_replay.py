"""Recompute dense FP32 vocabulary decisions against the archived four-row projections."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from a_data import OUT, Dataset, ANSWERS, DIGITS, inputs,tensor
from a_model import LookupModel
from a_curriculum import prepare_runtime
from a_stage2 import ARMS, stage2_ids,answer_prompt,AnswerIntervention,answer_scores,gate_status


def wait_checkpoint(path):
    for _ in range(120):
        if path.exists():return
        time.sleep(3)
    raise FileNotFoundError(path)


@torch.inference_mode()
def run(seed):
    prepare_runtime();gate=gate_status();model=LookupModel.from_checkpoint(gate["checkpoints"][str(seed)])
    mode=gate["mode"]
    out=OUT/"fp32_dense_recheck"/str(seed);out.mkdir(parents=True,exist_ok=True)
    metrics=[]
    def verify(name,key,index,truth,reference,choices,collector):
        four=[];tops=[]
        bs=32
        for i in range(0,len(index),bs):
            logits=collector(index[i:i+bs])
            four.append(logits[:,choices].cpu().numpy())
            tops.append(logits.argmax(1).cpu().numpy())
        scores=np.concatenate(four);top=np.concatenate(tops);pred=choices[scores.argmax(1)];baseline=choices[reference.argmax(1)]
        metrics.append(dict(arm=name,panel=key,seed=seed,n=len(index),different_choices=int(np.sum(pred!=baseline)),
                     max_abs_difference=float(np.abs(scores-reference).max()),candidate_correct=int(np.sum(pred==truth)),
                     full_vocab_correct=int(np.sum(top==truth)),vocab_size=model.fp32_head.shape[0]))
        np.savez_compressed(out/f"{name}_{key}.npz",base_id=index,four_dense=scores,top_full=top,truth=truth)
    base=Dataset("test");ids_all=np.arange(len(base))
    d=dict(np.load(OUT/f"{mode}_{seed}"/"test_predictions.npz"))
    def first(ix):
        ids,pos=stage2_ids(model,base.take(ix),mode,"cuda",False)
        return model.scores(ids,pos)[:,0]
    verify("A1","d0_orig",ids_all,DIGITS[d["end"]],d["z_scores"],DIGITS,first)
    for arm in ARMS:
        folder=OUT/"A2_suffix"/f"{arm}_{seed}"
        wait_checkpoint(folder/"result.json")
        state=torch.load(folder/"resume.pt",weights_only=False,map_location="cuda");assert state["step"]==500
        inter=AnswerIntervention(model,arm,seed);inter.load_state_dict(state["weights"])
        for dist in (0,128,256):
            for variant in ("","flip","ctrl"):
                panel=Dataset("test",variant,dist);key=f"d{dist}_{variant or 'orig'}"
                index=ids_all if not dist and not variant else np.concatenate([np.flatnonzero(base.d["combo"]==i)[:4] for i in range(16)])
                with np.load(folder/(key+".npz")) as ref:
                    scores=ref["logits"][index];truth=ref["labels"][index]
                with np.load(OUT/"fixed_rule"/str(seed)/(key+".npz")) as source:
                    generated=source["u_pred"]
                def dense(ix):
                    rows=panel.take(ix);ids,at,_=answer_prompt(model,rows,mode,"cuda",generated_middle=generated[ix])
                    return answer_scores(model,inter,ids,at,rows,"cuda")[:,0]
                verify(arm,key,index,truth,scores,ANSWERS,dense)
        del inter,state
    with (out/"metrics.csv").open("w") as file:
        wr=csv.DictWriter(file,fieldnames=list(metrics[0]));wr.writeheader();wr.writerows(metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);run(p.parse_args().seed)
