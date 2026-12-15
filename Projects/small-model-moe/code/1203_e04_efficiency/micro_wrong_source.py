"""Post-training counterfactual value read: the other value in the same respectively clause."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from micro_panel import ROOT,OUT,PREP,SEEDS,phrase,read_panel
from data_generate import Codec,lines
from data_panel import OPTIONS,load_text
from micro_network import TwoHop
from micro_score import pack,take
from micro_run import rows_after
import json


@torch.no_grad()
def examine(binding,seed,threads):
    base=(ROOT/'results/micro_pilot'/f'G2bind_{seed}') if binding else OUT/f'G2_{seed}'
    if not (base/'complete.json').exists():return
    dest=base/'frozen_same_clause_value_patch.csv'
    if dest.exists():return
    torch.set_num_threads(threads);model=TwoHop('G2',seed).eval()
    model.load_state_dict(torch.load(base/'model.pt',map_location='cpu',weights_only=True))
    panel=read_panel('test');ix=rows_after(panel,248,8);codec=Codec();meta=json.loads((PREP/'manifest.json').read_text());docs=load_text('test')
    with np.load(base/'predictions/orig_0.npz') as f:deployed=dict(f)
    records=[]
    for k in range(0,len(ix),16):
        rows=ix[k:k+16];sample=take(panel,rows);where=[];foil=[];whole=[]
        for rid in rows:
            document=docs[rid];cur=0;gold=int(panel['evidence_pos'][rid,1])
            for sentence in lines(document,'orig'):
                pieces,owners,rule,level=phrase(sentence,codec)
                pos=[cur+v[0] for v in owners]
                if level==1 and gold in pos:
                    assert len(pos)==2 and rule==document['family_id']
                    other=next(v for v in pos if v!=gold)
                    where.append((gold,other))
                    foil.append(np.flatnonzero(panel['choices'][rid]==panel['input_ids'][rid,other]).item())
                    whole.append(sentence)
                    break
                cur+=len(pieces)
        source=torch.tensor(where);ids,loc=pack(sample,meta,'cpu',deployed['u_pred'][rows])
        rr=torch.arange(len(rows));fam=torch.tensor(sample['family_id'].astype(np.int64))
        outs={}
        for name in ['native','force_gold','force_other']:
            state={}
            def store(module,args,out):state['v']=out.view(len(rows),ids.size(1),3,4,64)[:,:,2,2]
            def inject(module,args):
                x=args[0].clone();target=source[:,int(name=='force_other')];x[rr,loc[:,1],128:192]=state['v'][rr,target];return (x,)
            handles=[] if name=='native' else [model.layers[4].qkv.register_forward_hook(store),model.layers[4].o.register_forward_pre_hook(inject)]
            try:z,_,_,_=model.decode(ids,loc,fam)
            finally:
                for h in handles:h.remove()
            logits=model.project(z[:,1]);scores=logits.gather(1,torch.tensor(sample['choices'].astype(np.int64)))
            outs[name]=scores.double().softmax(-1).numpy()
        for j,rid in enumerate(rows):
            f=int(fam[j]);g=sample['labels'][j];v=foil[j]
            for name,o in outs.items():
                cur=o[j];records.append(dict(arm='G2bind' if binding else 'G2',seed=seed,id=docs[rid]['id'],row_id=rid,family=f,
                    freq=sample['frequency'][j],clause=whole[j],gold=OPTIONS[f][g],foil=OPTIONS[f][v],gold_pos=where[j][0],
                    foil_pos=where[j][1],absolute_distance_gap=abs(where[j][0]-where[j][1]),intervention=name,
                    p_gold4=float(cur[g]),p_foil4=float(cur[v]),pred=OPTIONS[f][cur.argmax()],
                    correct=cur.argmax()==g,foil_pred=cur.argmax()==v,deployed_u_correct=deployed['u_pred'][rid]==deployed['u_gold'][rid]))
    pd.DataFrame(records).to_csv(dest,index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    for bound,seed in itertools.product((False,True),[a.seed] if a.seed else SEEDS):examine(bound,seed,a.threads)
