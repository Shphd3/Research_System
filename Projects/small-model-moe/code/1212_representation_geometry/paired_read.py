"""Cross-tabulate native scores and predictions. Match questions at identical context and position."""
from pathlib import Path
import argparse
import json
import numpy as np
from summarize import weights,ci

def main(root):
    rows=[json.loads(x) for x in (root/'inputs/stories.jsonl').read_text().splitlines()]
    data=np.load(root/'full/stories.npz')
    q=np.array([r['query'] for r in rows])
    keys=data['qk'][:,19,4]
    idx=np.arange(len(q))
    mate=idx ^ 8
    assert np.all(q[mate]==(q^2))
    open_ok=np.array([data['top'][i]==r['cids'][r['answer']] for i,r in enumerate(rows)])
    hit=keys[idx,q]>np.sort(keys,axis=-1)[:,2]
    same=np.zeros_like(hit)
    for i,r in enumerate(rows):
        s=rows[mate[i]]
        assert r['family']==s['family'] and r['style']==s['style'] and r['flip']==s['flip']
        assert r['ids'][:r['question']]==s['ids'][:s['question']]
        same[i]=len(r['ids'])==len(s['ids'])
    output={}
    w=weights(128,302)
    for st in ('name','use'):
        mask=np.array([r['family']>=0 and r['style']==st for r in rows])
        keep=(idx<mate)&same
        d={}
        d['joint_counts_rows_head_miss_hit_columns_open_miss_hit']=[[int((mask&(hit==i)&(open_ok==j)).sum())
            for j in (0,1)] for i in (0,1)]
        d['pairs_total']=int((mask&(idx<mate)).sum())
        d['pairs_equal_length']=int((mask&keep).sum())
        def group(x):
            return x[mask].reshape(128,16).sum(1)
        for field,x in [('both_located',hit),('both_open',open_ok)]:
            success=x&x[mate]&keep
            d[field]=dict(count=int((mask&success).sum()),rate=ci(group(success),w,group(keep)).tolist())
        d['example_qk']=dict()
        for i,r in enumerate(rows[:32]):
            if r['style']==st and r['flip']==0:
                d['example_qk'][r['text'].split('Question: ')[1].split('?')[0]]=dict(
                    scores=keys[i].tolist(),gold=r['colors'][r['answer']],located=bool(hit[i]),open_ok=bool(open_ok[i]))
        output[st]=d
    (root/'analysis/paired_read.json').write_text(json.dumps(output,indent=2))
    for s,d in output.items():
        print(s,{k:v for k,v in d.items() if k!='example_qk'})
        print(d['example_qk'])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    main(a.parse_args().root)
