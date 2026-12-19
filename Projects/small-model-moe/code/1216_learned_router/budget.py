"""Equal update budgets for a single longer fit versus a short race and continuation."""
import sys
import numpy as np
import torch
from engine import fit,launch
from panels import ROOT,read,public_codes,sha,CODES,write_json
from prefix import make,calibrate,objective,as_float,evaluate,B4
from budget_data import SEEDS,CASES


def process(task):
    stage,seed,case,init,specs=task
    torch.set_num_threads(1)
    smoke=stage.startswith('smoke')
    folder=ROOT/stage/f'{seed}_{case}_{init}'
    folder.mkdir()
    data=read(seed,case,'train','budget_inputs')
    assert set(data)=={'h','j','y'} and len(np.unique(data['h'],axis=0))==4096
    public,loo=public_codes(data['j'],data['y'])
    cfg=calibrate(specs['strong'],loo,data['y'])
    h,x,y=as_float(data['h']),as_float(CODES[loo]),as_float(CODES[data['y']])
    digest=sha(ROOT/'budget_inputs'/f'{seed}_{case}_train.npz')
    path=folder/'strong'
    states=[]
    @torch.no_grad()
    def inspect(m):
        states.append({k:v.detach().clone() for k,v in m.state_dict().items()})
        loss=objective(m,cfg,h,x,y,1)[0].mean().item()
        return dict(nll=loss)
    valid=(data['y']>=0)&(data['y']<256)
    model,info=fit(path,cfg,seed+init*100000,digest,lambda:make(cfg),
                   lambda m,t:objective(m,cfg,h,x,y,t),valid,inspect,smoke)
    bystep=dict(zip(info['trace'],states))
    assert len(bystep)==len(states)
    np.savez(path/'frames.npz',steps=list(bystep),
             **{k:np.stack([w[k].numpy() for w in states]) for k in model.state_dict()})
    row=dict(seed=seed,case=case,init=init,train=info)
    if not smoke:
        test=read(seed,case,'test','budget_inputs')
        torch.manual_seed(seed+init*100000)
        initial=make(cfg).eval().router
        row['results']={}
        for t in [96,192]:
            model.load_state_dict(bystep[t])
            row['results'][t]=evaluate(model,public,test,initial,seed,case,path/f'eval{t}.npz')
        print(seed,case,init,round(info['trace'][32]['nll'],4),flush=True)
    write_json(folder/'metrics.json',row)
    return row


if __name__=='__main__':
    smoke=sys.argv[1]=='smoke'
    assert sys.argv[1] in ('smoke','confirm')
    keys=[(821601,'rewire',0)] if smoke else [(s,c,k) for s in SEEDS['confirm'] for c in CASES for k in range(4)]
    launch('smoke_e' if smoke else 'confirm_budget',keys,dict(strong=dict(B4['strong'],steps=192)),
           process,source='budget_inputs',workers=6)

