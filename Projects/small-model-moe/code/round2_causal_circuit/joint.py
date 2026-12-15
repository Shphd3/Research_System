"""Measure the actual joint bidirectional transfer of eight selected heads."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from proof_cases import OUT, BASE, content, save_csv
from frozen import Replay, append
from measure import load, delta, signed_head, metric


@torch.inference_mode()
def run(model):
    replay = Replay(model)
    cases = content(OUT/'proofwriter_verified.jsonl')
    assignments = {r['id']:r for r in content(OUT/'head_assignments.jsonl') if r['model']==model}
    path = OUT/f'joint_{model}.jsonl'
    done = {r['id'] for r in load(path)}
    with path.open('a') as out:
        for c in cases:
            if c['id'] in done:
                continue
            row,state = replay.baseline(c,True)
            ids,pos,_,_,capture,*_ = state
            hooks = []
            by_layer = defaultdict(list)
            keys = ('crossfit_heads','same_layer_control')
            for job,key in enumerate(keys):
                for layer,head in assignments[c['id']][key]:
                    by_layer[layer].append((job,head))
            for layer,pairs in by_layer.items():
                mod = replay.modules[layer]
                dim = mod.head_dim
                donor = capture[layer][[2,3,0,1],1:]
                def hook(mod,args,dim=dim,donor=donor,pairs=pairs):
                    x = args[0].clone()
                    for job,h in pairs:
                        cols = slice(h*dim,(h+1)*dim)
                        x[4*job:4*job+4,1:,cols] = donor[:,:,cols]
                    return (x,)
                hooks.append(mod.o_proj.register_forward_pre_hook(hook))
            try:
                values = replay.evaluate(ids[:2].flatten(0,1).repeat(len(keys),1),
                                         [p for group in pos[:2] for p in group],
                                         torch.arange(4).repeat(len(keys)),None,c['gold'])
            finally:
                for hook in hooks:
                    hook.remove()
            row['joint'] = {key:dict(orig_donor_flip=values[2*i],flip_donor_orig=values[2*i+1])
                            for i,key in enumerate(keys)}
            append(out,row)
            print(model,c['id'],flush=True)


def analyze():
    raw,stats = [],[]
    for model in BASE:
        data = load(OUT/f'joint_{model}.jsonl')
        records = []
        for r in data:
            total = delta(r,'flip_premise')-delta(r,'orig')
            a,b = [signed_head(r,r['joint'][g]) for g in ('crossfit_heads','same_layer_control')]
            record = dict(model=model,id=r['id'],family=r['family'],group=r['group'],flip=total,
                          core_transfer=a,random_transfer=b,
                          core_recovery=a/total if abs(total)>=.25 else None,
                          random_recovery=b/total if abs(total)>=.25 else None)
            raw.append(record)
            if abs(total)>=.25:
                records.append(record)
        for group in ('all','wrong','correct'):
            rows = [r for r in records if group=='all' or r['group']==group]
            fam = [r['family'] for r in rows]
            for key in ('core_recovery','random_recovery'):
                metric(stats,key,[r[key] for r in rows],fam,model=model,group=group)
            metric(stats,'core_minus_random_recovery',
                   [r['core_recovery']-r['random_recovery'] for r in rows],fam,model=model,group=group)
    save_csv(OUT/'joint_head_raw.csv',raw)
    save_csv(OUT/'joint_head_bootstrap.csv',stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model',choices=[*BASE,'analyze'])
    args = parser.parse_args()
    analyze() if args.model=='analyze' else run(args.model)


if __name__=='__main__':
    main()
