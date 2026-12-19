"""Derived protocol tables from saved E03 trajectories. No forward or training."""
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json,csv,sys,shutil
run=Path(sys.argv[1])
out=Path(sys.argv[2])
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(f):return json.loads(f.read_bytes())
def one(item):
    path,r=item
    p=path/r['target']/r['arm']/r['lr']
    seq=table(p/'rounds.csv')
    q=read(p/'result.json')
    curves=np.array([[float(x[k] or 0) for k in keys] for x in seq])
    guards=np.array([q['regular_by_round'][str(j)] for j in ticks])
    assert q['R']==int(r['R']) and curves.shape==(64,len(keys))
    return r,curves,guards,seq if r['seed']=='2026121502' and r['target']=='128' else []
keys=['pre','immediate','post','pre_hit','immediate_hit','post_hit','pre_prob','immediate_prob','post_prob','G','D','net','shadow','train_acc','streak3','post_gap']
ticks=[0,8,16,32,48,64]
example=[]
elig=[]
guards=[]
rows=[]
totals=[]
worlds=[]
stream=[]
diagnosis=[]
for stage in ('dev','confirm'):
    if not (run/stage).exists():continue
    all_rows=defaultdict(list)
    for d in sorted((run/stage).iterdir()):
        if not d.is_dir():continue
        sr=table(d/'scores.csv')
        with ThreadPoolExecutor(6) as pool:
            for r,c,g,x in pool.map(one,[(d,item) for item in sr]):
                all_rows[float(r['lr']),r['arm']].append((r,c,g))
                if x:example.extend(x)
        if d.name=='2026121502':
            manifest=read(d/'manifest.json')['world']
            def sentence(code):
                z,t=divmod(int(code),4)
                v,u=manifest['templates'][t]
                return 'In {}, the {} {} the depot and {} the {}.'.format(manifest['towns'][z//16],manifest['roles'][z%16],v,u,manifest['tools'][manifest['answers'][z]])
            ary=np.load(d/'streams.npz')
            ix=list(ary['target']).index(128)
            for rnd in range(64):
                stream.append(dict(epoch=rnd+1,goal=sentence(ary['goal'][ix,rnd]),A=sentence(ary['A'][ix,rnd,0,0]),
                         B=sentence(ary['B'][ix,rnd,0,0]),test=sentence(128*4+3)))
    for (lr,arm),obs in sorted(all_rows.items()):
        records,series,ordinary=zip(*obs)
        s=np.array(series)
        g=np.array(ordinary)
        avg=s.mean(0)
        hit=s[:,:,5]
        R=np.array([int(x['R']) for x in records])
        meta=dict(stage=stage,lr=lr,arm=arm,n=len(records))
        assert len(records)==(168 if stage=='dev' else 504)
        for j,line in enumerate(avg):
            row=dict(**meta,epoch=j+1,tokens=(j+1)*(14 if arm=='C' else 560),passed=int((R<=j+1).sum()),
                     share=(R<=j+1).mean(),correct=int(hit[:,j].sum()),**dict(zip(keys,line)))
            if arm!='A' or j>=8:row['shadow']=''
            rows.append(row)
        for j,line in zip(ticks,g.mean(0)):
            guards.append(dict(**meta,epoch=j,tokens=j*(14 if arm=='C' else 560),reg_nll=line[0],reg_acc=line[1],held_nll=line[2],held_acc=line[3]))
        rd=dict(**meta,first=np.mean([int(x['first']) for x in records]),R=R.mean(),five=np.mean([int(x['five']) for x in records]),
            early=int((R<=4).sum()),passed=int((R<=64).sum()),failed=int((R>64).sum()),last=int(sum(hit[:,-1])),
            regular=g[:,-1,1].mean(),reg_test=g[:,-1,3].mean(),start=avg[0,0],last_loss=avg[-1,2],G=avg[:8,9].mean(),D=avg[:8,10].mean(),
            replay=avg[:8,10].mean()-avg[:8,12].mean() if arm=='A' else '',train_acc=avg[-1,13])
        totals.append(rd)
        diagnosis.append(dict(**meta,immediate_any=int((s[:,:,4].sum(1)>0).sum()),post_any=int((hit.sum(1)>0).sum()),
            lost_within_gap=int(((s[:,:,4]==1)&(hit==0)).sum()),gained_within_gap=int(((s[:,:,4]==0)&(hit==1)).sum()),
            last_immediate=int(s[:,-1,4].sum()),last_post=int(hit[:,-1].sum()),last_prob=s[:,-1,8].mean(),
            initial_prob=s[:,0,6].mean(),final_margin=s[:,-1,-1].mean(),reverted=int(((R<=64)&(hit[:,-1]==0)).sum())))
        for seed in sorted({x['seed'] for x in records}):
            ids=[j for j,x in enumerate(records) if x['seed']==seed]
            assert len(ids)==42
            worlds.append(dict(stage=stage,seed=seed,lr=lr,arm=arm,R=R[ids].mean(),passed=int((R[ids]<=64).sum()),early=int((R[ids]<=4).sum()),
                G=s[ids,:8,9].mean(),D=s[ids,:8,10].mean(),replay=(s[ids,:8,10]-s[ids,:8,12]).mean() if arm=='A' else '',
                reg=g[ids,-1,1].mean(),reg_test=g[ids,-1,3].mean(),final_acc=hit[ids,-1].mean()))
    for l in sorted(set(k[0] for k in all_rows)):
        ab=[x for x in totals if x['stage']==stage and x['lr']==l and x['arm']!='C']
        reg=min(x['regular'] for x in ab)
        early=max(x['early']/x['n'] for x in ab)
        late=min(x['passed']/x['n'] for x in ab)
        elig.append(dict(stage=stage,lr=l,min_reg=reg,max_early=early,min_late=late,
                         eligible=(reg>=.95 and early<=.8 and late>=.2),A_minus_B=ab[0]['R']-ab[1]['R']))
for name,obs in [('curves',rows),('guards',guards),('totals',totals),('paired',worlds),('qualification',elig),
                 ('ivy',example),('sentences',stream),('exploratory',diagnosis)]:write(name+'.csv',obs)
print(*elig,sep='\n')
