"""Post hoc S5: matched bags of words in 3 different orders. CPU only."""
import os,json,time,multiprocessing as mp
from pathlib import Path
import torch,numpy as np
from world import *
from synthetic import setup,warm,train_run,evaluate,TOKEN
from s2 import configure,makeworld,annotate,LR
from telemetry import check_events,write_json
from positions import check,ROOT
import pandas as pd
ORDER={'normal':list(range(15)),
       'moved':[0,1,2,4,5,6,7,8,3,9,10,11,12,13,14],
       'late':[0,4,5,6,7,8,1,2,3,9,10,11,12,13,14]}
WORK=ROOT/os.environ.get('SYNTAX','syntax-c1')
def make(seed,seq):
    w=makeworld(seed,'cpu','normal')
    w.order=seq
    dest=w.text[:,:,ORDER[seq]].copy(order='C')
    assert np.array_equal(np.sort(dest,axis=-1),np.sort(w.text,axis=-1))
    assert np.array_equal(dest[:,:,ANSWER+1:],w.text[:,:,ANSWER+1:])
    w.text=dest
    w.bank=torch.tensor(dest.reshape(-1,15))
    return w
def one(args):
    seed,seq=args
    start=time.monotonic()
    w=make(seed,seq)
    d=WORK/f'seed{seed}'/seq
    d.mkdir(parents=True)
    b=warm(w,d/'pre')
    init=evaluate(b,w)
    eligible=init['old_acc']>=.95
    write_json(d/'setting.json',annotate(w))
    a=setup(b,w,'o')
    v=setup(b,w,'v')
    plans=[('value',8),('read',1),('dense',8)]
    order=[plans[j]for j in np.random.default_rng(seed+111).permutation(3)]
    write_json(d/'order.json',order)
    rows=[];worlds=[]
    for k,r in order:
        loc=d/(k+f'_x{r}')
        block='v'if k=='value'else 'o'
        y=train_run(w,b,v if k=='value'else a,loc,'syntax','S',k,LR,trace_check=True,factory=configure(k,r))
        assert y['tokens']==688128 and abs(y['init']['tail']-init['tail'])<1e-6
        events=check_events(loc,768,688128)
        key=dict(generator='s5',condition=seq,seed=seed,arm=k,config=loc.name,tuned=True)
        met=dict(**key,eligible=eligible,init_hit=init['old_acc'],init_tail=init['tail'],init_old=init['old'],phase=y['hist'][-3]['step'],confirm=y['confirm'],seconds=y['train_s'],tokens=y['tokens'])
        assert met['phase']==640
        for step,num in [('mix',-3),('end',-1)]:
            for s in ['old','tail','macro_acc','unseen','general']:
                met[step+'_'+s]=y['hist'][num][s]
        worlds.append(met)
        if k!='dense':
            measurements,_=check(w,loc,block,key)
            for row in measurements:
                j=row['slot']
                town={'normal':2,'moved':2,'late':7}[seq]
                job={'normal':5,'moved':4,'late':2}[seq]
                row['word']='all' if j<0 else 'town'if j==town else 'job'if j==job else VOCAB[w.text[0,0,j]]
                if row['action']=='town'and 0<=j<town:assert abs(row['tail'])<2e-5
            rows+=measurements
    pd.DataFrame(rows).to_csv(d/'intervention.csv',index=False)
    write_json(d/'measure.json',worlds)
    print(seed,seq,'ok',round(time.monotonic()-start,2),flush=True)
    return len(worlds)
def smoke():
    w=make(15000,'late')
    b=warm(w,WORK/'smoke',True)
    assert (WORK/'smoke/resume.pt').is_file()
    ss=setup(b,w,'v')
    r=train_run(w,b,ss,WORK/'smoke/value','syntax','S','value',LR,steps=8,trace_check=True,factory=configure('value',8))
    assert r['tokens']==8*TOKEN
    check_events(WORK/'smoke/value',8,8*TOKEN)
    x,_=check(w,WORK/'smoke/value','v',dict(seed=w.seed))
    print('qual',len(x),flush=True)
if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    if len(sys.argv)>1 and sys.argv[1]=='smoke':
        WORK.mkdir()
        smoke()
        (WORK/'smoke/DONE').write_text('ok\n')
    else:
        assert (WORK/'smoke/DONE').exists()
        cases=[(seed,seq)for seed in range(15101,15113)for seq in ORDER]
        with mp.get_context('fork').Pool(6)as pool:
            status=list(pool.imap_unordered(one,cases,chunksize=1))
        assert sum(status)==108
        (WORK/'DONE').write_text('108\n')
