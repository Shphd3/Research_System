"""Independent readback of saved E03 rails, trajectories and decisions. No model forward."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import csv,sys,hashlib,math,json,struct
import numpy as np
import torch
from tensorboard.compat.proto.event_pb2 import Event

run=Path(sys.argv[1]).resolve()
reg=run.parent/'registered'/run.name
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))
def field(x,k):
    return float(x[k])
def near(a,b):
    assert abs(a-b)<1e-5,(a,b)
def events(p,s):
    (f,)=p.glob('tensorboard/events.*')
    raw=f.read_bytes()
    j=pos=tok=0
    while pos<len(raw):
        n=struct.unpack_from('<Q',raw,pos)[0]
        event=Event.FromString(raw[pos+12:pos+12+n])
        pos+=n+16
        if j>0:
            vals={v.tag:v.simple_value for v in event.summary.value}
            assert all(math.isfinite(x) for x in vals.values())
            step=(j+1)//2
            inc=14 if s['arm']=='C' or step%4==1 else 182
            if j%2:
                tok+=inc
                assert event.step==tok and vals['progress/optimizer_step']==step
                loss=vals['tokens/train_lm_loss']
                assert loss==vals['tokens/train_total_loss']
            else:
                assert event.step==step and vals['progress/tokens_seen']==tok
                assert vals['progress/effective_tokens_per_update']==inc and loss==vals['updates/train_lm_loss']
                near(vals['updates/learning_rate'],s['lr']/(13 if inc==14 else 1))
        j+=1
    near(loss,s['train_loss'])
    assert j==s['steps']*2+1 and tok==s['tokens'] and pos==len(raw)

def trace(data):
    d,row,msha,n,first=data
    p=d/row['target']/row['arm']/row['lr']
    s=read(p/'result.json')
    assert all(str(s[k])==v for k,v in row.items())
    assert s['manifest_sha256']==msha
    t=table(p/'rounds.csv')
    assert len(t)==n and s['tokens']==n*(14 if row['arm']=='C' else 560)
    assert s['steps']==n*(1 if row['arm']=='C' else 4)
    hit=''
    for i,r in enumerate(t):
        assert all(r[k]==row[k] for k in ['seed','arm','lr','target','manifest_sha256'])
        assert int(r['epoch'])==i+1 and int(r['tokens'])==(i+1)*s['tokens']//n
        b,j,e=[field(r,k) for k in ('pre','immediate','post')]
        if i: near(b,field(t[i-1],'post'))
        near(b-j,field(r,'G'))
        near(e-j,field(r,'D'))
        near(b-e,field(r,'net'))
        near(math.exp(-e),field(r,'post_prob'))
        hit+=r['post_hit']
        assert int(r['streak3'])==hit.endswith('111')
        if row['arm']=='C': near(j,e)
        assert bool(r['shadow'])==(row['arm']=='A' and i<8)
    for k,times in [('first',1),('R',3),('five',5)]:
        pattern='1'*times
        assert s[k]==(hit.index(pattern)+times if pattern in hit else n+1)
    assert s['success']==int('111' in hit)
    for k in ('G','D'):
        near(s[k],np.mean([field(r,k) for r in t[:8]]))
    if row['arm']=='A':near(s['replay'],s['D']-np.mean([field(r,'shadow') for r in t[:8]]))
    near(s['reg'],s['regular_by_round'][str(n)][1])
    near(s['reg_test'],s['regular_by_round'][str(n)][3])
    events(p,s)
    for name,ep in [('state_%03d.pt'%(n//2),n//2),('final.pt',n)]:
        assert (p/name).stat().st_size>0
        if first:
            state=torch.load(p/name,map_location='cpu',weights_only=True)
            for k in ('seed','target','lr','arm','manifest_sha256'):assert state[k]==s[k]
            assert state['heads']==1 and state['step']==s['steps']*ep//n
            assert state['tokens']==s['tokens']*ep//n and state['epoch']==state['stream_offset']==ep
            assert all(torch.isfinite(x).all() for x in state['model'].values())
            assert state['optimizer']=='SGD' and not state['opt_state'] and len(state['rng'])==2
    agg=dict(**{k:s[k] for k in ('seed','arm','lr','target','R','first','five','success','reg','reg_test','D','G','replay','tokens','steps','final_acc','train_loss','before','first_loss','start_hit')})
    agg.update(train_acc=float(t[-1]['train_acc']),gap=field(t[-1],'post_gap'))
    return agg

def world(d,stage,rates):
    assert (d/'DONE').exists()
    root=read(d/'manifest.json')
    assert root['heads']==1 and root['streams']==digest(d/'streams.npz')
    s=read(d/'start.json')
    assert s['scores']['old_acc']>=.95 and s['scores']['macro_acc']<=.05
    a=np.load(d/'streams.npz')
    goals,A,B=a['goal'],a['A'],a['B']
    assert np.all(goals%4<3) and np.all(goals//4==a['target'][:,None])
    assert np.all(A%4<3) and np.array_equal(A%4,B%4)
    assert np.all(A[...,1:]==B[...,1:]) and np.all(A[...,0]//64==B[...,0]//64)
    assert np.all(A[...,0]//4%16==a['target'][:,None,None]%16)
    assert np.all(B[...,0]//4%16==a['other'][:,None,None])
    rows=table(d/'scores.csv')
    n=4 if stage=='smoke' else 64
    assert len(a['target'])==(2 if stage=='smoke' else 42)
    pairs=defaultdict(list)
    for r in rows:pairs[int(r['target']),float(r['lr'])].append(r)
    assert set(pairs)=={(z,l) for z in a['target'] for l in rates}
    for k,g in pairs.items():
        assert sorted(x['arm'] for x in g)==['A','B','C']
        for x in g: near(field(x,'first_loss'),field(g[0],'first_loss'))
    sig=digest(d/'manifest.json')
    with ThreadPoolExecutor(6) as pool:
        res=list(pool.map(trace,[(d,r,sig,n,int(r['target'])==a['target'][0]) for r in rows]))
    return res

def stats(stage,rows):
    rows2=[]
    for l in sorted({r['lr'] for r in rows}):
        for seed in [0]+sorted({r['seed'] for r in rows}):
            for arm in 'ABC':
                a=[r for r in rows if (not seed or r['seed']==seed) and r['lr']==l and r['arm']==arm]
                assert len(a)>0
                mean=lambda k:float(np.mean([x[k] for x in a]))
                rows2.append(dict(stage=stage,lr=l,seed=seed,arm=arm,n=len(a),early=sum(x['R']<=4 for x in a),
                      passed=sum(x['success'] for x in a),**{k:mean(k) for k in ['R','first','five','reg','reg_test','D','G','replay','final_acc','train_loss','before','first_loss','start_hit','train_acc','gap']}))
    return rows2

config=read(reg/'acquisition/frozen.json')
sel=read(run/'selection.json')
assert digest(reg/'code.sha256')==sel['code'] and digest(reg/'acquisition/frozen.json')==sel['config']
assert (run/'DONE').exists()
work=[('smoke',[config['engineering']],[.03]),('dev',config['development'],config['rates'])]
if sel['eligible']:
    dec=read(run/'decision.json')
    work.append(('confirm',config['confirmation'],[sel['eta']]))
else:assert (run/'DEV_ONLY').is_file() and not (run/'confirm').exists()
report=dict(selection=sel['eta'],checks='all streams and rounds; per-step TB readback for every trajectory; two state loads per world, arm, rate at first target; hashes all via registry',stages={})
byworld=[]
for stage,seeds,rates in work:
    obs=[]
    for seed in seeds:
        d=run/stage/str(seed)
        if stage!='smoke':
            x=next(q for q in (sel if stage=='dev' else dec)['ids'] if q['seed']==seed)
            assert x['scores']==digest(d/'scores.csv') and x['manifest']==digest(d/'manifest.json')
        obs.extend(world(d,stage,rates))
        print('verified',d,flush=True)
    report['stages'][stage]=dict(worlds=len(seeds),trajectories=len(obs),checkpoints_loaded=6*len(seeds)*len(rates),
       tokens=sum(q['tokens'] for q in obs),steps=sum(q['steps'] for q in obs),rounds=(4 if stage=='smoke' else 64)*len(obs),
       min_last_loss=min(q['train_loss'] for q in obs),max_last_loss=max(q['train_loss'] for q in obs))
    if stage!='smoke':byworld+=stats(stage,obs)

eligible={}
for l in config['rates']:
    ab=[x for x in byworld if x['stage']=='dev' and not x['seed'] and x['arm']!='C' and x['lr']==l]
    ok=all(x['reg']>=.95 and x['early']/x['n']<=.8 and x['passed']/x['n']>=.2 for x in ab)
    assert ok==sel['development'][str(l)]['eligible']
    if ok:eligible[l]=abs(sum(x['R'] for x in ab)/2-32)
assert sel['eta']==min(eligible,key=lambda l:(eligible[l],l),default=None)
if sel['eligible']:
    data={(x['seed'],x['arm']):x for x in byworld if x['stage']=='confirm'}
    diff=[data[w,'A']['R']-data[w,'B']['R'] for w in config['confirmation']]
    near(np.mean(diff),dec['AB']['delta'])
    support=sum(x>0 for x in diff)>=10 and np.mean(diff)>=2
    ok=all(data[0,a]['reg']>=.95 and data[0,a]['early']/504<=.8 and data[0,a]['passed']/504>=.2 for a in 'AB')
    a=data[0,'A']
    assert (ok and support and a['R']>data[0,'C']['R'] and a['D']>0 and a['replay']>0)==dec['proceed']
with (run/'worlds.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=byworld[0]);writer.writeheader();writer.writerows(byworld)
report['byworld']=digest(run/'worlds.csv')
(run.parent/('checked-'+run.name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=1))
