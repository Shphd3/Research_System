"""Post-gate development comparison. Never reads or creates confirmation worlds."""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
import torch

from run import (device, rank, root, read, branch, init, setup, adam, objective, evaluate, BLOCKS,
                 World, MIX, WARM, BATCH, TOKEN, Events, check_events, save_state, write_json, store_rng)
from world import digest
from telemetry import load_rng
from diagnose import decompose


def extra(w,j):
    rng=np.random.default_rng(w.seed+5000+j)
    seq=rng.choice(w.reg,MIX*BATCH)
    temp=rng.integers(0,3,MIX*BATCH)
    slots=rng.permutation(MIX*BATCH)[:1024]
    seq[slots]=rng.choice(w.rare,len(slots),p=w.prob)
    ids=(4*seq+temp).reshape(MIX,BATCH)
    n=np.bincount(seq,minlength=192)
    assert n[w.rare].sum()==1024
    return torch.as_tensor(ids,device=device),dict(stream=digest(ids),exposures=n.tolist())


def extend(m,w,folder,ck,lr):
    # Test an actual one-step optimizer reload before advancing a scored state.
    opt=adam(m.parameters(),lr,device)
    assert ck['step']==640 and ck['tokens']==640*TOKEN
    assert all(int(t['step'])==640 for t in ck['opt']['state'].values())
    def reset():
        import copy
        m.load_state_dict(ck['model'])
        opt.load_state_dict(copy.deepcopy(ck['opt']))
        load_rng(ck['rng'])
    def train(indices):
        ids=w.bank[indices]
        opt.zero_grad(set_to_none=True)
        loss=objective(m(ids[:,:-1]),ids)
        loss.backward()
        opt.step()
        return loss.detach()
    reset()
    first=train(extra(w,1)[0][0])
    rec=[p.detach().clone() for p in m.parameters()]
    reset()
    ev=Events(folder)
    curve={'640':evaluate(m,w)}
    streams=[]
    for j in (1,2,3):
        batch,info=extra(w,j)
        w.exposures+=np.array(info['exposures'])
        streams.append(info)
        for s,idx in enumerate(batch,1):
            loss=train(idx)
            step=MIX*j+s
            if step==641:
                assert torch.equal(first,loss)
                assert all(torch.equal(p,q) for p,q in zip(rec,m.parameters()))
            if s==1 or s%16==0:
                ev.log(step,step*TOKEN,TOKEN,loss.item(),lr)
            if s%64==0:
                curve[str(step)]=evaluate(m,w,by_cell=(step==2560))
        print('continued',w.seed,step,curve[str(step)]['macro_acc'],flush=True)
    ev.close()
    write_json(folder/'extra_streams.json',streams)
    save_state(folder/'final.pt',dict(seed=w.seed,step=step,tokens=step*TOKEN,opt=opt.state_dict(),
        model=m.state_dict(),rng=store_rng(device),lr=lr,heads=1))
    write_json(folder/'result.json',dict(seed=w.seed,step=step,tokens=step*TOKEN,train_loss=loss.item(),
        lr=lr,curve=curve,resumed=True,events=check_events(folder,step,step*TOKEN)))


def main():
    print('extension',rank,torch.__version__,torch.cuda.get_device_name())
    old=root.parent/'r1'
    assert (old/'DEV_ONLY').exists() and (old/'DONE').exists()
    rates=read(old/'rates.json')
    lr=read(old/'mix.json')['lr']
    assert lr==.001
    seed=2026121501+rank
    w=World(seed,device)
    src=old/str(seed)
    manifest=read(src/'warm/manifest.json')
    for field in ('bank','stream','discovery','answers','rare'):
        assert manifest[field]==w.manifest()[field]
    base=init(seed,device)
    base.load_state_dict(torch.load(src/'warm/warm.pt',map_location=device,weights_only=True)['model'])
    ck=torch.load(src/'mix0.001/final.pt',map_location=device,weights_only=True)
    m=init(seed,device)
    m.load_state_dict(ck['model'])
    dirs={k:setup(base,w,k) for k in BLOCKS}
    assert all(dirs[k]['indices']==read(src/'directions.json')[k]['indices'] for k in BLOCKS)
    for label in ('early','long'):
        dst=root/label/str(seed)
        dst.mkdir(parents=True)
        if label=='long':
            m.requires_grad_(True)
            extend(m,w,dst/'mix0.001',ck,lr)
            decompose(m,w,dirs,dst)
        initial=evaluate(m,w,by_cell=True)
        write_json(dst/'start.json',initial)
        for k in BLOCKS:
            for mode in ('shared','half','split','random'):
                branch(m,w,dst,k,mode,rates[k])
            print('extension arms',label,seed,k,flush=True)
        (dst/'DONE').write_text(label+'\n')


if __name__=='__main__':
    main()
