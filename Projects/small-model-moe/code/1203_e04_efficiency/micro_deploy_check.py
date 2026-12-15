"""Verify the inference contract under falsified out-of-band family metadata, independent of natural-language evidence."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from micro_panel import ROOT,PREP,SEEDS,read_panel
from micro_network import TwoHop
from micro_score import pack,take
from micro_run import rows_after
from micro_train import write_json

@torch.no_grad()
def run(arm,seed):
    root=ROOT/'results/micro_pilot'/f'{arm}bind_{seed}'
    if not (root/'complete.json').is_file():return
    dest=root/'inference_metadata_audit.json'
    if dest.exists():return
    torch.set_num_threads(2);weights=TwoHop(arm,seed).eval()
    weights.load_state_dict(torch.load(root/'model.pt',map_location='cpu',weights_only=True))
    val=read_panel('val');sample=rows_after(val,112,2);row=take(val,sample)
    m=json.loads((PREP/'manifest.json').read_text());fam=torch.from_numpy(row['family_id'].astype(np.int64));wrong=(fam+1)%4
    x,pos=pack(row,m,'cpu')
    z,ra,_,_=weights.decode(x,pos,fam);w,rb,_,_=weights.decode(x,pos,wrong)
    a=weights.project(z[:,0]);b=weights.project(w[:,0]);umax=float((a-b).abs().max())
    emitted=a.argmax(-1).numpy();x,pos=pack(row,m,'cpu',emitted)
    z,_,_,_=weights.decode(x,pos,fam,prepared_route=ra);w,_,_,_=weights.decode(x,pos,wrong,prepared_route=rb)
    ya=weights.project(z[:,1]);yb=weights.project(w[:,1]);ymax=float((ya-yb).abs().max())
    same=int((ra==rb).sum());assert (same==len(fam) and umax==0 and ymax==0) if arm in ('G1','G2','G5gate') else same==0
    write_json(dest,dict(arm=arm,seed=seed,n=len(fam),fake_family='true family plus one modulo four',
                 equal_routes=same,full_vocab_u_logit_max_abs_difference=umax,full_vocab_y_logit_max_abs_difference=ymax,
                 position='Teacher-free native model, first-hop unmasked full-space generation, same self-generated u supplied to compare y readout',validation_indices=sample.tolist()))

if __name__=='__main__':
    for s in SEEDS:
        for a in ('G1','G2','G3','G4','G5gate'):run(a,s)
