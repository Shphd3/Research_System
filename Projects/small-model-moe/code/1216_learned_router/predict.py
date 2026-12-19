"""Run B4 on a new 16-bit prefix. Reads only train data, training scores and fitted weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from panels import ROOT,read,public_codes,sha,CODES,encode
from prefix import make


@torch.no_grad()
def predict(seed, prefix, item, init=None):
    if len(prefix)!=16 or set(prefix)-set('01') or not 0<=item<256:
        raise ValueError('Expected 16 binary digits and a zero-based item in [0,255].')
    folder=ROOT/'confirm_prefix'
    entries=[folder/f'{seed}_rewire_{i}'/'strong' for i in range(4)]
    # No evaluation record is needed to select a model.
    train=read(seed,'rewire','train','prefix_inputs')
    public,loo=public_codes(train['j'],train['y'])
    input_sha=sha(ROOT/'prefix_inputs'/f'{seed}_rewire_train.npz')
    h=torch.Tensor(train['h'].astype(float))
    x=torch.Tensor(CODES[loo])
    y=torch.Tensor(CODES[train['y']])
    from learn import route_loss
    candidates=[]
    for i in (range(4) if init is None else [init]):
        path=entries[i]/'final.pt'
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['input_sha256']==input_sha and saved['step']==96
        m=make(saved['config']).eval()
        m.load_state_dict(saved['model'])
        pred,gate=m(h,x)
        score=route_loss(pred,y,gate).mean().item()
        candidates.append((score,i,m))
    score,i,m=min(candidates,key=lambda t:t[:2])
    obs=torch.Tensor([[2*int(b)-1 for b in prefix]])
    probs=m.router(obs).softmax(1)[0]
    route=int(probs.argmax())
    base=int(public[item])
    v=torch.Tensor(CODES[base]).view(1,1,-1)
    if route:
        logit=2*v+v@m.delta[route-1]
        out=int(encode(logit.numpy()).item())
    else:
        out=base
    return dict(seed=seed,init=i,train_nll=score,prefix=prefix,item=item,default=base,
                probability=probs.tolist(),route=route,prediction=out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prefix')
    p.add_argument('item',type=int)
    p.add_argument('--seed',type=int,default=622001)
    p.add_argument('--init',type=int,choices=range(4))
    print(json.dumps(predict(**vars(p.parse_args()))))

