"""Frozen calibration diagnostic: keep every dossier and code fixed, change query spaces only."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
from qwen_common import *
from qwen_course import entity_score

BASE=ROOT/'data_qwen'

def calibration():
    rows=[json.loads(l) for l in (BASE/'val.jsonl').open()][:1024]
    result=[]
    for v in ('orig','key_edit'):
        with np.load(BASE/('val.npz' if v=='orig' else 'val_key_edit.npz')) as a:
            p={k:a[k][:len(rows)] for k in a.files}
        normal=[p['input_ids'][i,:n] for i,n in enumerate(p['lengths'])]
        changed=[]
        for i,d in enumerate(rows):
            text=d['versions'][v]['text']
            ref=np.array(TOK.encode(text,add_special_tokens=False).ids)
            assert np.array_equal(ref,normal[i])
            if d['frequency']==1:
                a,b=d['cue_parts'];new=d['question'].replace('(','( ').replace('/',' / ').replace(')',' )')
                assert text.count(d['question'])==1
                text=text.replace(d['question'],new)
            changed.append(TOK.encode(text,add_special_tokens=False).ids)
        lens=np.array(list(map(len,changed)),dtype=int)
        ids=np.zeros((len(rows),lens.max()),np.int32)
        for i,x in enumerate(changed):ids[i,:len(x)]=x
        result.append((p,dict(p,input_ids=ids,lengths=lens)))
    return list(zip(*result))

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--seed',type=int,default=17);cli.add_argument('--marks',nargs='+',type=int,default=[0,250,1000]);args=cli.parse_args()
    init(args.seed)
    panels=calibration();cl=np.asarray(jread(BASE/'vocab.json')['codebook_ids'])
    folder=OUT/'spacing_diagnostic';folder.mkdir(exist_ok=True)
    measures=[]
    checkpoints=[(str(k),OUT/f'course_{args.seed}'/f'course_step_{k}.pt') for k in args.marks]
    repair=OUT/f'course_repair_{args.seed}'/'result.json'
    if repair.exists():
        docs=jread(repair);best=max(docs['all_candidates'],key=lambda x:x['rare_both'])
        checkpoints.append((f"repair_{best['step']}",repair.parent/f"course_step_{best['step']}.pt"))
    model=LookupModel(args.seed,rank=16)
    for marker,path in checkpoints:
        if not path.exists():continue
        model.updates.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state'])
        for (p,kp),label in zip(panels,('original','whitespace')):
            ix=np.flatnonzero(np.isin(p['frequency'],[16,1]))
            aa=entity_score(model,p,ix,cl);bb=entity_score(model,kp,ix,cl)
            for family in (-1,0,1,2,3):
                for freq in (1,16):
                    use=(p['frequency'][ix]==freq)
                    if family>=0:use &= p['family_id'][ix]==family
                    h=aa['pred4'][use]==p['answer_ids'][ix][use];k=bb['pred4'][use]==kp['answer_ids'][ix][use]
                    measures.append(dict(seed=args.seed,checkpoint=marker,variant=label,frequency=freq,family=family,n=int(use.sum()),orig=int(h.sum()),key=int(k.sum()),both=int((h&k).sum())))
            compressed(folder/f'{marker}_{label}_{args.seed}.npz',row=p['row_id'][ix],frequency=p['frequency'][ix],family=p['family_id'][ix],
                       orig=aa['pred4'],key=bb['pred4'],orig_gold=p['answer_ids'][ix],key_gold=kp['answer_ids'][ix])
    with (folder/f'counts_{args.seed}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(measures[0]));w.writeheader();w.writerows(measures)
    print([x for x in measures if x['family']==-1],flush=True)
if __name__=='__main__':main()
