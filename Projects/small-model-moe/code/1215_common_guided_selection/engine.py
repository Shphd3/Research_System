"""Token-counted updates and deterministic checkpoint checks for E10."""
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from data import load_world, train_x, write, sha
from readout import Model,curve,dataset,smoke_tests,readout

TAGS=['tokens/train_lm_loss','updates/train_lm_loss','tokens/train_total_loss','updates/learning_rate',
      'progress/tokens_seen','progress/optimizer_step','progress/effective_tokens_per_update']

def lr_for(step):
    if step<=32:
        return step/32*0.001
    return .0001+.00045*(1+math.cos(math.pi*(step-32)/992))

def checkpoint(path,model,opt,step,init,data_hash,full):
    state=dict(model=model.state_dict(),step=step,tokens=step*64,initial=init,input_sha=data_hash,config=model.cfg.to_dict())
    if full:
        state.update(optimizer=opt.state_dict(),rng=torch.get_rng_state(),numpy=np.random.get_state(),
                     python=random.getstate(),cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                     cursor=step*64,schedule=dict(lr=lr_for(step),warmup=32,end=1024))
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)
    return dict(file=path.name,step=step,tokens=step*64,full=full,size=path.stat().st_size,sha256=sha(path))

def restore(model,opt,path,init,data_hash):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    step=saved['step']
    assert saved['input_sha']==data_hash and saved['initial']==init
    assert saved['tokens']==saved['cursor']==64*step and saved['schedule']['lr']==lr_for(step)
    model.load_state_dict(saved['model'])
    opt.load_state_dict(saved['optimizer'])
    random.setstate(saved['python'])
    np.random.set_state(saved['numpy'])
    torch.set_rng_state(saved['rng'])
    if saved['cuda'] is not None:
        torch.cuda.set_rng_state(saved['cuda'])
    return step

def verify_tb(out,losses):
    events=EventAccumulator(str(out/'tensorboard'),size_guidance={'scalars':0}).Reload()
    n=len(losses)
    for tag in TAGS:
        history=events.Scalars(tag)
        unit=64 if tag.startswith('tokens/') or tag=='progress/optimizer_step' else 1
        assert [e.step for e in history]==list(range(unit,n*unit+1,unit)),tag
        vals=[e.value for e in history]
        assert np.isfinite(vals).all()
        if 'loss' in tag:
            np.testing.assert_allclose(vals,losses,atol=1.e-6)
    return n

def step_once(model,opt,step,x,y):
    model.train()
    lr=lr_for(step)
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    idx=slice(64*(step-1),64*step)
    pred=model(x[idx])
    assert pred.shape==(64,71)
    loss=F.cross_entropy(pred,y[idx])
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    if not torch.isfinite(loss):
        raise ArithmeticError('nonfinite CE')
    opt.step()
    return float(loss),float(norm),lr

def t_cross(history,threshold):
    for i in range(2,len(history)):
        if min(history[i-1]['group'],history[i]['group'])>=threshold:
            return history[i]['tokens']
    return None

def train(out,seed,arm,material,device,smoke=False):
    train_data,panels,meta=material
    digest=meta['inputs'][arm]
    ckpt=out/'checkpoints'
    ckpt.mkdir(parents=True)
    random.seed(seed)
    np.random.seed(seed)
    model=Model(seed,arm)
    init=model.digest()
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=0,betas=(.9,.95),eps=1.e-8,weight_decay=0,foreach=False)
    x=torch.as_tensor(train_x(train_data,arm),device=device,dtype=torch.long)
    y=torch.as_tensor(train_data['y'],device=device,dtype=torch.long)
    cv=dataset(panels['curve'],device)
    end=8 if smoke else 1024
    hist,losses,files=[],[],[]
    report=dict(seed=seed,arm=arm,device=str(device),init=init,input_sha=digest,smoke=smoke,
        params=sum(p.numel() for p in model.parameters()),valid_per_step=64,config=model.cfg.to_dict())
    write(out/'config.json',report)
    start=time.monotonic()
    # Save independent unmodified states. One checkpoint per milestone.
    def save(step):
        full=smoke or step%256==0
        files.append(checkpoint(ckpt/f'step{step:04d}.pt',model,opt,step,init,digest,full))
        write(ckpt/'members.json',files)

    def measure(step):
        hist.append(dict(step=step,tokens=step*64,per_rare=step//32,**curve(model,cv)))
        with open(out/'curves.csv','w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=hist[0])
            w.writeheader()
            w.writerows(hist)
    save(0)
    if not smoke:
        measure(0)
    with SummaryWriter(str(out/'tensorboard'),flush_secs=3) as writer, open(out/'updates.csv','w') as f:
        print('step,tokens,ce,norm,lr',file=f)
        for step in range(1,end+1):
            loss,norm,lr=step_once(model,opt,step,x,y)
            losses.append(loss)
            print(step,step*64,loss,norm,lr,sep=',',file=f)
            for k,(value,at) in enumerate([(loss,step*64),(loss,step),(loss,step*64),(lr,step),
                                           (step*64,step),(step,step*64),(64,step)]):
                writer.add_scalar(TAGS[k],value,at)
            if step==1 or step==end or step%128==0:
                print('TRAIN',seed,arm,step,'tokens',step*64,'CE',round(loss,5),'elapsed',
                      round(time.monotonic()-start,2),flush=True)
                f.flush()
                writer.flush()
            if step%(4 if smoke else 32)==0:
                save(step)
                if not smoke:
                    measure(step)
    elapsed=time.monotonic()-start
    report.update(tokens=end*64,step=end,elapsed=elapsed,targets_per_second=64*end/elapsed,
                  last_loss=losses[-1],tb_events_per_tag=verify_tb(out,losses),final=model.digest())
    if smoke:
        # Rebuild the optimizer and model, including all state that affects steps 5-8.
        replay=Model(seed,arm).to(device)
        op=torch.optim.AdamW(replay.parameters(),foreach=False)
        at=restore(replay,op,ckpt/'step0004.pt',init,digest)
        repeated=[step_once(replay,op,i,x,y)[0] for i in range(at+1,end+1)]
        assert repeated==losses[4:] and replay.digest()==model.digest()
        report.update(restored=True,checks=smoke_tests(model,x[:64],y[:64]))
    else:
        report.update(cross={str(q):t_cross(hist,q/100) for q in (70,80,90)},curve_end=hist[-1])
    write(out/'train.json',report)
    return model,report

def evaluate(out,model,panels,device):
    import pandas as pd
    tables=[]
    metrics={}
    for panel in ('regular','rare'):
        frame,stat=readout(model,dataset(panels[panel],device))
        frame['panel']=panel
        tables.append(frame)
        metrics[panel]=stat
        print('EVAL',out.parent.name,out.name,panel,'native_hit',stat['raw']['hit'],
              'answer',stat['raw']['answer'],'G',stat['G']['hit'],'F',stat['F']['hit'],flush=True)
    pd.concat(tables,ignore_index=True).to_parquet(out/'retrieval.parquet',index=False)
    write(out/'readout.json',metrics)
    return metrics

def smoke(input_root,out,device):
    material=load_world(input_root/'81000')
    results={}
    for arm in 'UPCD':
        model,results[arm]=train(out/arm,81000,arm,material,device,True)
    assert len({results[k]['init'] for k in 'UPC'})==1
    # Operational check of the complete route and file interface on a dummy subset.
    test={k:dataset({name:v[:64] for name,v in d.items()},device) for k,d in material[1].items() if k=='rare'}
    sample,_=readout(model,test['rare'])
    sample.to_parquet(out/'engineering.parquet',index=False)
    write(out/'smoke.json',dict(passed=True,arms=results))
    print('SMOKE PASS',flush=True)

