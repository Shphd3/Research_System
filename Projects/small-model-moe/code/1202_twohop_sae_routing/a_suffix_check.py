"""Measure prefix invariance on 2048 unseen validation tables for each frozen checkpoint."""
import argparse
import numpy as np
import torch
from a_data import OUT, Dataset, DIGITS, TOK
from a_model import LookupModel
from a_curriculum import prepare_runtime, family_ci
from a_stage2 import answer_prompt,stage2_ids
from train_split import dump


def run(seed):
    prepare_runtime();base=OUT/f"explicit_{seed}"
    model=LookupModel.from_checkpoint(base/"adapter.pt");panel=Dataset("val")
    records=[[],[],[]]
    with torch.inference_mode():
        for i in range(0,len(panel),128):
            r=panel.take(np.arange(i,min(i+128,len(panel))))
            bare,bp=stage2_ids(model,r,"explicit","cuda",False)
            extended,yp,zp=answer_prompt(model,r,"explicit","cuda")
            assert torch.equal(bp,zp) and torch.equal(bare,extended[:,:bare.shape[1]])
            before=model.scores(bare,bp,DIGITS)[:,0]
            after=model.scores(extended,torch.cat((zp,yp),1),DIGITS)
            for v,vals in zip((before,after[:,0],after[:,1]),records):vals.append(v.cpu().numpy())
    bare,at_z,at_y=map(np.concatenate,records);gold=panel.d["end"]
    def acc(x):return float((x.argmax(1)==gold).mean())
    summary=dict(n=len(gold),suffix_text=TOK.decode(extended[0,bare_length(zp):].tolist()),
        prefix_tokens_verified_identical=True,bit_identical_digits=bool(np.array_equal(bare,at_z)),
        max_abs_logit_difference=float(np.max(np.abs(bare-at_z))),argmax_agreement=float((bare.argmax(1)==at_z.argmax(1)).mean()),
        untouched_z_accuracy=acc(bare),extended_at_z_accuracy=acc(at_z),extended_at_answer_digit_accuracy=acc(at_y),
        prefix_ci=family_ci(at_z.argmax(1)==gold,panel.d["combo"]))
    np.savez_compressed(base/"suffix_prefix_check.npz",original=bare,suffix_at_z=at_z,suffix_at_y=at_y,gold=gold)
    dump(base/"suffix_prefix_check.json",summary)


def bare_length(pos):
    return int(pos[0,0])+1


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);run(p.parse_args().seed)
