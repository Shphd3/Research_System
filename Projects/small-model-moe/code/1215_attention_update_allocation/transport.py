"""Exact X-only cross-example transport. Keep gradients per group and fixed maps. No expert search."""
import math,time,os
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from qwen import Model, BLOCKS, load_doc, qa_bank, query_rows, flip, portion,TAGS
from real import load_bases,dump
from split import DEFS, dense_gates,partition

def inputs(ds):
    write=[r for r in ds if r['split']=='tail_fit' and r['order']==0]
    alt=[r for r in ds if r['split']=='tail_fit' and r['order']==1]
    high=[r for r in ds if r['split']=='common_fit' and r['order']==0]
    for a in [write,alt,high]:
        assert all(x['group']==y['group'] and x['prompt'].split('Question:')[0]==y['prompt'].split('Question:')[0] for x,y in zip(a[::2],a[1::2]))
    assert all(a['fact']==b['fact']for a,b in zip(write,alt))
    return {'write':write,'alt':alt,'cf':list(map(flip,write)),'high':high}

def per_example(m,panel,bases,gate,rx):
    cache={}
    def grad_hook(layer,args,y):
        cache['x']=args[0].detach()
        cache['y']=y.requires_grad_(True)
    hh=m.block.register_forward_hook(grad_hook)
    try:l,_=m.loss(panel)
    finally:hh.remove()
    de=torch.autograd.grad(l.sum(),cache['y'])[0].detach()
    x=cache['x']
    assert float(de[~panel['valid']].abs().sum())==0.
    g=dense_gates(F.linear(F.layer_norm(x,(x.size(-1),)),gate))
    # Entire operator energy without allocating a full dense per-row gradient.
    full=((de@de.transpose(-2,-1))*(x@x.transpose(-2,-1))).sum((1,2))
    res={}
    for key,(u,v) in bases.items():
        # m-by-r low-rank factors for each selected expert, including the gate once
        local=(de-(de@u)@u.T).transpose(-1,-2)
        vp=x@v
        b=local[:,None]@(vp[:,None]*g.transpose(1,2).unsqueeze(-1))
        if rx:
            manual=(de.transpose(-1,-2)@x)
            h0,x0,z0=partition(manual,u,v)
            rel=torch.linalg.vector_norm(b.sum(1)@v.T-x0)/manual.norm()
            assert rel<1.e-4,float(rel)
            assert (full-manual.square().sum((1,2))).abs().max()/(full.max()+1e-12)<.0001
        H=(de@u).transpose(-1,-2)@x
        H2=H.square().sum((1,2))
        X2=b.sum(1).square().sum((1,2))
        res[key]=(b,torch.stack([full,H2,X2,full-H2-X2],1))
    return res,l.detach(),g[torch.arange(len(x),device=x.device),panel['q']]

def collect(m,bases,ds,gate):
    groups,losses,energies,loads={},{},{},{}
    for kind,rows in ds.items():
        feats=[]
        for beg in range(0,len(rows),8):
            panel=m.qa(rows[beg:beg+8])
            feats.append(per_example(m,panel,bases,gate,beg==0))
        groups[kind]={k:torch.cat([z[0][k][0]for z in feats])for k in bases}
        energies[kind]={k:torch.cat([z[0][k][1]for z in feats])for k in bases}
        losses[kind]=torch.cat([z[1]for z in feats])
        loads[kind]=torch.cat([z[2]for z in feats])
        print('factored',m.name,kind,len(rows),float(losses[kind].mean()))
    return groups,losses,energies,loads

def pair(a,b):
    # a and b have [question, expert, d_out, r]. First index is receiver.
    shared=a.sum(1).flatten(1)@b.sum(1).flatten(1).T
    expert=a.flatten(1)@b.flatten(1).T
    ac=a-a.mean(1,keepdim=True)
    bc=b-b.mean(1,keepdim=True)
    centered=ac.flatten(1)@bc.flatten(1).T
    err=(shared*.25+centered-expert).norm()/expert.norm().clamp_min(1e-18)
    assert err<1.e-4,float(err)
    return torch.stack([shared,expert,centered],-1)
@torch.no_grad()
def finite(m,d,groups,ds,gate):
    u,v=d
    b=groups['write'][:8].mean(0)
    op=(b@v.T)
    v0=op.sum(0)
    trials={}
    for recv in ('write','alt','cf','high'):
        batch=m.qa(ds[recv][:8])
        start=m.loss(batch)[0].double()
        theo=pair(groups[recv][:8],groups['write'][:8])[:,:,:2].mean((0,1))
        res=dict(predicted=theo.tolist())
        for vname,D in [('shared',(v0,None)),('expert',(torch.zeros_like(v0),op))]:
            est=[]
            for step in [0.0016,0.0004]:
                minus=m.loss(batch,tuple(-step*x if x is not None else None for x in D),gate)[0].double()
                plus=m.loss(batch,tuple(step*x if x is not None else None for x in D),gate)[0].double()
                est.append(dict(eta=step,gain=float((start-minus).mean()),central=float((plus-minus).mean()/(2*step))))
            res[vname]=est
        trials[recv]=res
    return trials

def work(root,out,rank,stage):
    name=BLOCKS[rank]
    m=Model(name)
    check=m.verify(load_doc(root,'sae_dev',2)[0])
    dirs=load_bases(root/os.environ.get('REP_VERSION','rep-r2')/f'basis_{name}.pt')
    ds=inputs(qa_bank(root))
    _,gate=m.initial(False,expert=False)
    groups,loss,energy,loads=collect(m,dirs,ds,gate)
    checks={}
    rows={key:[{a:r[a] for a in ('stratum','fact','group','order')}for r in orig] for key,orig in ds.items()}
    dump(out/f'questions_{name}.json',rows)
    for k in dirs:
        z={n:g[k]for n,g in groups.items()}
        co={f'{i}_{j}':pair(z[i],z[j]).cpu().numpy()for i,j in [('write','write'),('alt','write'),('cf','write'),('alt','high')]}
        co.update({f'energy_{i}':e[k].cpu().numpy()for i,e in energy.items()})
        co.update({f'loss_{i}':y.cpu().numpy()for i,y in loss.items()})
        co.update({f'gate_{i}':p.cpu().numpy()for i,p in loads.items()})
        np.savez(out/f'{name}_{k}.npz',**co)
        checks[k]=finite(m,dirs[k],z,ds,gate)
        print('X transport',rank,k)
    dump(out/f'finite_{name}.json',checks)
    return dict(model_check=check,receivers=len(ds['write']),shared_source_groups=len(ds['high'])//2)
