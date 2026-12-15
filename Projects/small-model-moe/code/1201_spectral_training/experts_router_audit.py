"""What the frozen four-way tail-write routing picks up in held-out synthetic prompts."""
import argparse
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score

from experts_train import ROOT, dump, route_report, npz


def fields(z):
    return {'first_table':z['combo']//4,'second_table':z['combo']%4,'rule_family':z['family'],
        'start_state':z['start'],'middle_state':z['middle'],'end_state':z['end'],
        'gold_answer':np.argmax(z['labels'][:,None]==z['choices'],1)}


def run(root,kind):
    router=root/'experts'/'routers'/kind
    routes=npz(router/'assignments.npz')
    endpoint=kind=='plain_endpoint'
    panels={s:npz(root/'data'/(s+('_oracle' if endpoint else '')+'.npz')) for s in ('train','val','test')}
    stats={}
    split='test'
    test=panels[split]
    for name, target in fields(test).items():
        train=fields(panels['train'])[name]
        counts=np.zeros((4,4),dtype=int)
        np.add.at(counts,(routes['train'],train),1)
        match=counts.argmax(1)[routes['test']]==target
        stats[name]={'heldout_accuracy_train_majority_per_cluster':float(match.mean()),
                'heldout_adjusted_mutual_information':float(adjusted_mutual_info_score(target,routes['test']))}
    examples=[]
    records=[json.loads(s) for s in (root/'data'/'test.jsonl').read_text().splitlines()]
    for label in range(4):
        ids=np.flatnonzero(routes['test']==label)
        if not len(ids):continue
        i=ids[0]; alternatives=ids[test['family'][ids]!=test['family'][i]]
        for idx in [i]+([alternatives[0]] if len(alternatives) else []):
            doc=records[int(idx)]
            prompt=doc['prompt'][:-2]+f" end {doc['gold']['end']} =" if endpoint else doc['prompt']
            examples.append(dict(route=label,row=int(idx),id=doc['id'],family=doc['gold']['family'],
                     ordered_query=doc['read_tables'],prompt=prompt,edges=doc['edges'],answer=doc['answer']))
    audit=dict(roles=stats,routing=route_report(test,routes['test']),examples=examples,
        frequency_load_control_verified=all(
            np.array_equal(np.bincount(routes[s][z['freq']==level],minlength=4),
                           np.bincount(routes[s+'_load_random'][z['freq']==level],minlength=4))
            for s,z in panels.items() for level in (1,3,8,16)))
    dump(router/'heldout_router_audit.json',audit)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--kind',choices=['plain','sae','plain_endpoint'],default='plain')
    args=p.parse_args();run(args.root,args.kind)
