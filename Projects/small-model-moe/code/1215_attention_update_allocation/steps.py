"""Finite mixed and sham edits of only the public-input, complementary-output map X."""
import time,os,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from qwen import Model, BLOCKS, TAGS, load_doc, qa_bank, portion
from real import load_bases,dump
from transport import collect
from split import dense_gates

GRID=[0.,.0004]+[.0016*2**i for i in range(11)]
ARMS=['shared','expert','aligned']
R=4
def corpus(ds):
    def rows(split,order):return [z for z in ds if z['split']==split and z['order']==order]
    ret={a+'_w':rows('tail_'+a,0) for a in ('fit','eval')}
    ret['high']=rows('common_fit',0)
    rec={a+'_rev':rows('tail_'+a,1) for a in ('fit','eval')}
    hot=rows('common_eval',1)
    # One question per two-question group; no reuse of any evaluation fact inside a receiver batch.
    warm=[q for q in hot[::2]][:80]
    assert len({v['group']for v in warm})==80
    rec['old']=warm
    for a in ('fit','eval'):
        assert len(ret[a+'_w'])==len(rec[a+'_rev'])==80
        assert all(x['fact']==y['fact']for x,y in zip(ret[a+'_w'],rec[a+'_rev']))
        assert all(x['group']==y['group']for x,y in zip(ret[a+'_w'][::2],ret[a+'_w'][1::2]))
    return ret,rec
def draw(group,seed):
    rng=np.random.default_rng(seed)
    types=np.array([r['stratum']for r in group]).reshape(-1,2)
    assert (types[:,0]==types[:,1]).all()
    ids=np.stack([rng.choice(np.flatnonzero(types[:,0]==t),size=(80,R))for t in TAGS],axis=2)
    return (ids[:,:,:,None]*2+np.arange(2)).reshape(80,R,8)
def pack(m,rows):
    return [m.qa(rows[j:j+8])for j in range(0,len(rows),8)]
def repeat(batch):
    return {k:v.repeat_interleave(R,dim=0)for k,v in batch.items()}
def directions(groups,k,ix,part):
    b=groups[k+'_w']['F'][:,None]
    # Never stack all 80 x R x 8 sources of a full matrix.
    src=groups['high']['F']
    other=torch.stack([src[x].sum(1)for x in torch.as_tensor(ix,device=src.device)])
    if part=='sham':return other/9
    if part=='write':return b.expand_as(other)/9
    return (other+b)/9
def factor(b,arm):
    w=b.sum(2)
    if arm=='shared':return w[:,:,None]
    if arm=='expert':return b
    ratio=w.flatten(2).norm(dim=2)/b.flatten(2).norm(dim=2).clamp_min(1e-18)
    return b*ratio[:,:,None,None,None]
@torch.no_grad()
def edited(m,vs,gate,left,batch,eta):
    # h_i is the unaltered input of a single projection. Different rows receive independent one-step updates.
    def hook(module,args,out):
        x=args[0]
        p=dense_gates(F.linear(F.layer_norm(x,(x.shape[-1],)),gate)) if left.size(1)>1 else None
        z=x@vs
        if p is None:y=torch.bmm(z,left[:,0].transpose(1,2))
        else:
            y=0.
            for e in range(4):y=y+torch.bmm(z,left[:,e].transpose(1,2))*p[:,:,e:e+1]
        return out-eta*y
    h=m.block.register_forward_hook(hook)
    try:
        return m.loss(batch)[0]
    finally:h.remove()
@torch.no_grad()
def verify(m,row,gate,left,v):
    for arm in ['shared','expert']:
        z=factor(left,arm)
        # Same 8 inputs and same shape for both calculations, common matrix to every receiver.
        L=z[0,0]
        c=L@v.T
        other=(c[0],None)if arm=='shared'else (torch.zeros_like(c[0]),c)
        mat=m.loss(row,tuple(None if vv is None else -0.0016*vv for vv in other),gate)[0]
        bat=edited(m,v,gate,L[None].expand(8,-1,-1,-1),row,.0016)
        err=float((mat-bat).abs().max())
        print('paired',arm,err)
        assert err<.0002
@torch.no_grad()
def study(m,gate,v,panels,updates,choices=None):
    table={}
    for arm in ARMS:
        eta=GRID if choices is None else list(dict.fromkeys([.0016,choices[arm]]))
        f=factor(updates,arm)
        out=[]
        for j,batch in enumerate(panels):
            a=f[8*j:8*j+8].flatten(0,1)
            batch=repeat(batch)
            st=m.loss(batch)[0]
            cols=[st]
            for lr in eta:
                if lr==0:cols.append(st)
                else:cols.append(edited(m,v,gate,a,batch,lr))
            out.append(torch.stack(cols,dim=1))
        x=torch.cat(out).reshape(80,R,len(eta)+1)
        assert x.isfinite().all()
        table[arm]=dict(start=x[:,:,0].tolist(),rates=eta,ce=x[:,:,1:].tolist(),
                        norm=f.flatten(2).norm(dim=2).tolist())
    return table
def work(root,out,rank,stage):
    name=BLOCKS[rank]
    m=Model(name)
    check=m.verify(load_doc(root,'sae_dev',2)[0])
    Fpair=load_bases(root/'rep-r2'/f'basis_{name}.pt')['F']
    _,gate=m.initial(False,expert=False)
    source,target=corpus(qa_bank(root))
    groups,_,_,_=collect(m,{'F':Fpair},source,gate)
    meta={name:[{k:r[k] for k in ('stratum','group','fact','order')}for r in data]for name,data in {**source,**target}.items()}
    dump(out/f'meta_{name}.json',meta)
    fit=pack(m,target['fit_rev'])
    pick=draw(source['high'],121501)
    ix=draw(source['high'],121502)
    np.savez(out/f'draw_{name}.npz',fit=pick,eval=ix)
    left=directions(groups,'fit',pick,'mix')
    verify(m,fit[0],gate,left,Fpair[1])
    dev=study(m,gate,Fpair[1],fit,left)
    choice={arm:GRID[int(np.asarray(d['ce']).mean((0,1)).argmin())]for arm,d in dev.items()}
    dump(out/f'dev_{name}.json',dev)
    dump(out/f'choice_{name}.json',choice)
    print('R5',name,choice)
    alt=target['eval_rev']
    rec={'reverse':pack(m,alt),'other':pack(m,[alt[i^1] for i in range(80)]),'old':pack(m,target['old'])}
    for part in ('mix','sham','write'):
        left=directions(groups,'eval',ix,part)
        for key,panel in rec.items():
            measured=study(m,gate,Fpair[1],panel,left,choice)
            dump(out/f'eval_{name}_{key}_{part}.json',measured)
            print('evaluated',name,part,key)
    return dict(name=name,n=80,draws=R,check=check,rates=choice)
