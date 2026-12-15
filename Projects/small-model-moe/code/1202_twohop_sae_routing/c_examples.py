"""Representative texts from fixed held-out assignments, balancing available renderings per cluster."""
import json
import numpy as np
from c_common import OUT,SEEDS,folder,json_rows,text_row


def select(assignments,rows,seed,method):
    rng=np.random.default_rng(seed+810)
    result=[]
    for cluster in range(4):
        pools={t:list(rng.permutation(np.flatnonzero(z==cluster))) for t,z in assignments.items()}
        selected=[]
        for t in ('base','paraphrase'):
            if pools[t]:
                choices=[i for i in pools[t] if i not in [x for _,x in selected]]
                if choices:selected.append((t,choices[0]))
        remaining=[(t,i) for t,p in pools.items() for i in p]
        rng.shuffle(remaining)
        for t,i in remaining:
            if len(selected)==3:break
            if i not in [x for _,x in selected]:selected.append((t,i))
        for t,i in selected:
            r=rows[i]
            result.append(dict(method=method,cluster=cluster,template=t,id=r['id'],family=r['gold']['family'],prompt=text_row(r,t),answer=r['answer']))
    return result


def run():
    rows=json_rows('test')
    for panel in ('endpoint','full'):
        for s in SEEDS:
            path=folder(panel,s)
            if not (path/'routes.npz').exists():continue
            examples=[]
            with np.load(path/'routes.npz') as f:
                for m in ('c1','c2'):
                    examples.extend(select({'base':f['test_'+m],'paraphrase':f['test_'+m+'_paraphrase']},rows,s,m))
            (path/'cluster_examples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in examples))
    p=OUT/'natural_transfer'
    if (p/'routes.npz').exists():
        with np.load(p/'routes.npz') as f:examples=select({k:f['test_'+k+'_17'] for k in ('base','paraphrase')},rows,17,'c3')
        (p/'examples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in examples))

if __name__=='__main__':run()
