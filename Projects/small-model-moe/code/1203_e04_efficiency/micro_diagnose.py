"""Which native training targets are retrieved at the two actual test positions? Frozen CPU checkpoints."""
import argparse
import itertools
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from micro_panel import OUT,PREP,SEEDS,GROUPS,phrase,read_panel
from data_generate import Codec,lines
from data_panel import load_text
from micro_network import TwoHop
from micro_score import pack,take
from micro_model import heads,WIDTH,HEAD_DIM
from micro_run import ARMS,rows_after


@torch.no_grad()
def assess(arm,seed,threads=2,overwrite=False,binding=False):
    path=(OUT.parent/'micro_pilot'/f'{arm}bind_{seed}') if binding else OUT/f'{arm}_{seed}' ;dest=path/'native_head_audit.csv'
    if dest.exists() and not overwrite:return
    if not (path/'complete.json').is_file():return
    torch.set_num_threads(threads)
    model=TwoHop('G1' if arm=='G1plain' else arm,seed).eval()
    model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True));meta=json.loads((PREP/'manifest.json').read_text())
    records=[];panels={v:read_panel('test',variant=v) for v in ('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit')}
    # The final 8 of each 256-row combination; separate from the training/validation/probe populations.
    ix=rows_after(panels['orig'],248,8)
    documents=load_text('test');codec=Codec()
    for v,p in panels.items():
        roles={}
        for row_id in ix:
            doc=documents[row_id];cursor=0;positions=[[],[]]
            for sentence in lines(doc,v):
                pieces,binding,f,level=phrase(sentence,codec)
                if f==doc['family_id']:positions[level].extend(cursor+x[0] for x in binding)
                cursor+=len(pieces)
            assert tuple(map(len,positions))==(3,4)
            roles[row_id]=positions
        with np.load(path/'predictions'/f'{v}_0.npz') as f:pred=dict(f)
        for start in range(0,len(ix),16):
            take_ids=ix[start:start+16];b=take(p,take_ids)
            ids,pos=pack(b,meta,'cpu',pred['u_pred'][take_ids])
            rows=torch.arange(len(ids))[:,None];native=model.in_proj(model.embed(ids));timeline=torch.arange(ids.size(1))
            # Same native Q/K weights; FP32 read-only diagnostic is separate from the recorded BF16 deployment probabilities.
            for layer in range(5):
                block=model.layers[layer];before=native;native,k,_=block(before,model.rope,timeline)
                if layer!=4:continue
                q=F.linear(block.n1(before[rows,pos]),block.qkv.weight[:WIDTH])
                q=model.rope(heads(q),pos)
                logits=q@k.transpose(2,3)/HEAD_DIM**.5
                mass=logits.masked_fill(timeline[None,None,None,:]>pos[:,None,:,None],-torch.inf).softmax(-1).numpy()
                for j,rowid in enumerate(take_ids):
                    for h in range(4):
                        for hop in (0,1):
                            ev=int(b['evidence_pos'][j,hop]);distribution=mass[j,h,hop]
                            candidates=b['u_choices'][j] if hop==0 else b['choices'][j]
                            same=np.flatnonzero(np.isin(b['input_ids'][j,:b['lengths'][j]],candidates));other=same[same!=ev]
                            same_role=np.array(roles[int(rowid)][hop]);assert ev in same_role
                            wrong=same_role[same_role!=ev]
                            hit=pred['pred'][rowid]==pred['gold'][rowid];right_u=pred['u_pred'][rowid]==pred['u_gold'][rowid]
                            records.append(dict(arm=arm,seed=seed,view=v,row_id=rowid,family=b['family_id'][j],frequency=b['frequency'][j],
                                layer=4,head=h,decision=('u' if hop==0 else 'y'),supervised_pointer_head=h==2,source_position=ev,
                                distance=int(pos[j,hop])-ev,mass=float(distribution[ev]),top1=int(distribution.argmax())==ev,
                                argmax=int(distribution.argmax()),same_family_distractor_mean=float(distribution[other].mean()) if len(other) else np.nan,
                                other_count=len(other),same_role_distractor_mean=float(distribution[wrong].mean()),
                                same_role_count=len(wrong),role_total_mass=float(distribution[same_role].sum()),
                                role_argmax_correct=bool(same_role[distribution[same_role].argmax()]==ev),u_correct=right_u,final_y_correct=hit))
    pd.DataFrame(records).to_csv(dest,index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--binding',action='store_true');p.add_argument('--threads',type=int,default=2);p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    for arm,seed in itertools.product([a.arm] if a.arm else (GROUPS if a.binding else ARMS),[a.seed] if a.seed else SEEDS):
        assess(arm,seed,a.threads,a.overwrite,a.binding)
