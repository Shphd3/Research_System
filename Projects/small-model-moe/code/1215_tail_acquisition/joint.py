"""Retrospective counts from already scored dev observations. No model evaluation."""
from pathlib import Path
import sys,csv
from collections import defaultdict
run,out=map(Path,sys.argv[1:])
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
detail=[]
for x in read(out/'guard_audit.csv'):
    if x['form']!='held':continue
    t=read(run/'dev'/x['seed']/x['target']/x['arm']/x['lr']/'rounds.csv')
    oldok=int(x['same_wrong'])==0
    postany=any(int(v['post_hit']) for v in t)
    ever=any(int(v['immediate_hit']) for v in t)
    drop=sum(int(v['immediate_hit'])==1 and int(v['post_hit'])==0 for v in t)
    hit=sum(int(v['immediate_hit']) for v in t)
    three=int(t[-1]['streak3'])
    detail.append(dict(**{k:x[k] for k in ['seed','target','arm','lr']},
        ever_after=int(ever),ever_post=int(postany),only_immediate=int(ever and not postany),loss_events=drop,immediate_events=hit,
        passed=int(x['passed']),pass_and_same=int(int(x['passed']) and oldok),
        last3=three,last3_and_same=int(three and oldok),
        last3_and_all=int(three and oldok and int(x['other_wrong'])==0)))
save(out/'joint_by_rule.csv',detail)
pool=[]
for seed in ['all']+sorted({x['seed'] for x in detail}):
    for lr in ('0.01','0.03','0.1'):
        for arm in 'ABC':
            q=[x for x in detail if x['arm']==arm and x['lr']==lr and (seed=='all' or seed==x['seed'])]
            pool.append(dict(seed=seed,lr=lr,arm=arm,n=len(q),**{k:sum(x[k] for x in q) for k in list(q[0])[4:]}))
save(out/'joint.csv',pool)
