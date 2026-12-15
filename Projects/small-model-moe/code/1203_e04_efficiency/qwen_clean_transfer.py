"""Confirm the old weights on independent counterbalanced four-person worlds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from qwen_common import OUT,ROOT,SEEDS,ARMS,LookupModel,qualified,candidates,panel,digest,jread,init,immutable_json,compressed,take,tensor,cpu,active_root,use_data
from qwen_clean_auxiliary import measure as full_code_start
from qwen_measure import bank,put_state,cache_inputs,outputs,project_choices

STEPS=(0,20,40,80,120,160,240,320,400,600)
CLEAN=ROOT/'data_qwen_balanced_people'
DST=OUT/'balanced_transfer'

@torch.inference_mode()
def score(seed):
    reg=OUT/'person_audit/person_gate.json'
    if jread(reg)['requires_clean_replication']:
        raise ValueError('The registered gate calls for independent training on clean worlds')
    receipt=ROOT/'receipts/clean_panel_verified.json'
    if not jread(receipt)['verified'] or jread(receipt)['data_manifest_sha256']!=digest(CLEAN/'data_manifest.json'):raise ValueError('Unverified four-person dataset')
    chosen=jread(OUT/'selection.json')['seeds'][str(seed)]['checkpoints']
    cp,_=qualified(seed)
    model=LookupModel.from_checkpoint(cp)
    classes=candidates(panel('train'))
    fit=OUT/f'fit_{seed}'
    stats=torch.load(fit/'normalizer.pt',map_location='cuda',weights_only=False)
    weights={};bias={}
    for step in STEPS:
        path=fit/f'step_{step:03}/adapters.pt'
        if digest(path)!=chosen[str(step)]:raise ValueError(str(path))
        st=torch.load(path,map_location='cuda',weights_only=False)
        w=bank(seed);put_state(w,st);weights[step]=w;bias[step]=st['bias']
    dest=DST/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
    immutable_json(dest/'source.json',dict(source_selection=digest(OUT/'selection.json'),weights=chosen,
        frozen_data=digest(CLEAN/'data_manifest.json'),independent_clean_receipt=digest(receipt),audit_gate=digest(reg),source_sha=digest(Path(__file__))))
    full_code_start(seed,model=model,old_transfer=True)
    for variant in ('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit'):
        for dist in (0,128,256):
            steps=STEPS if dist==0 and variant in ('orig','key_edit') else (600,)
            previous=active_root();use_data(CLEAN)
            try:p=panel('test',variant,dist)
            finally:use_data(previous)
            pending=[s for s in steps if not (dest/f'{variant}_{dist}_{s:03}.npz').is_file()]
            if not pending:continue
            preds={s:defaultdict(list) for s in pending}
            for off in range(0,len(p['row_id']),24):
                ix=np.arange(off,min(off+24,len(p['row_id'])));row=take(p,ix)
                c,base=cache_inputs(model,row);label=tensor(row['family_id'])[:,None]
                perm=tensor(np.random.default_rng(206700+seed+off).permutation(len(ix)))
                common=project_choices(model,{'course':c.native},row,classes)['course']
                for s in pending:
                    hs,rr,policy=outputs(model,c,base,weights[s],stats,bias[s],label,perm)
                    scores=project_choices(model,{a:hs[a] for a in ARMS},row,classes)
                    for a,z in {'course':common,**scores}.items():
                        for k,arr in z.items():preds[s][a+'__'+k].append(arr)
                        route=cpu(rr[a][:,0]).astype(np.int8) if a not in ('course','shared') else np.full(len(ix),-1,np.int8)
                        preds[s][a+'__route'].append(route)
                    preds[s]['gate__probs'].append(cpu(policy['gate'][1][:,0]))
                del common
            for s in pending:
                values={name:np.concatenate(arrs) for name,arrs in preds[s].items()}
                # Keep the original four-choice and gate column names for existing readers.
                values.update({a:values[a+'__pred4'] for a in ARMS})
                values['gate_route']=values['gate__route']
                meta={k:v for k,v in p.items() if k!='input_ids' and isinstance(v,np.ndarray) and v.ndim and len(v)==len(p['row_id'])}
                compressed(dest/f'{variant}_{dist}_{s:03}.npz',**values,**meta)
    immutable_json(dest/'complete.json',dict(seed=seed,checkpoints=list(STEPS),source=digest(dest/'source.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args();init(a.seed);score(a.seed)
