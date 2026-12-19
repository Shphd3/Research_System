"""Diagnose repeated-token self-alignment without intervening on the copy path."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from allocation_capture import PLAN, KEYS
from confirm import restore
from real_results import verify, dump
from util import sha, ROOT, seal, save, HERE

LEVELS = (0., .125, .25, .5, 1.)
EXPERIMENTS = [('f10',2803,0,3), ('f5b',2785,1,4), ('f5b',2785,1,2), ('f5b',2785,1,3)]
COLS = ('native','group_cost','fresh','low','target_credit','max_credit','gated') + tuple('delta_'+str(k) for k in LEVELS)


def observation_credit(U, x, details):
    D, r = details['D'], details['r']
    assert r.shape == (*x.shape, 1) and D.shape[:2] == x.shape
    unit = U.float()[x].square().sum(-1)
    gamma, strength = details['gamma'], details['strength']
    if x.shape[1] > 1:
        unit = unit * torch.cat((gamma[:, :1], gamma[:, 1:] * strength.squeeze(-1)), 1)
    gain = r.squeeze(-1).float() * torch.rsqrt(D.cumsum(1).square().mean(-1) + 1.e-5)
    return gain, unit


def algebra(x, y, lp, unit, gain):
    """Return g for y and for unique prefix tokens. Each word contributes exactly once to Z."""
    eq = x[:, :, None].eq(x[:, None, :])
    initial = ~eq.tril(-1).any(-1)
    occurs = initial[:, None, :].expand_as(eq).tril()
    seen = torch.where(occurs, (eq * unit[:, :, None]).cumsum(1), 0.)
    g = seen * gain[..., None]
    p = lp.gather(-1, x[:, None, :].expand_as(eq)).exp() * occurs
    matched = y[:, :, None].eq(x[:, None, :]).tril()
    gy = (matched * unit[:, None, :]).sum(-1)*gain
    assert torch.isfinite(gy).all() and gy.min() >= 0
    return g, p, gy, ~matched.any(-1)


def change(g,p,gy,posterior,level):
    # Only the vocabulary probability at the target changes. Keep normalized pointer distributions fixed.
    lognorm = torch.log1p((p.double()*torch.expm1(-level*g.double())).sum(-1))
    lp_delta = -level*gy.double()-lognorm
    weight = posterior.clamp(0.,1.).double()
    delta = -torch.logaddexp(weight.log()+lp_delta,torch.log1p(-weight))
    return delta.float()


@torch.inference_mode()
def run_batch(m, x, y, bucket, check=False):
    with torch.autocast('cuda',torch.bfloat16):
        public, parts, d = m.traces(x)
        raw, responsibilities, _ = m.target(parts,x,y,details=True)
    assert torch.equal(parts[1],public[1]) and torch.equal(parts[2],public[2])
    gain, unit = observation_credit(m.study_u,x,d)
    g,p,gy,new = algebra(x,y,parts[0],unit,gain)
    low = bucket[y] >= 2
    if check:
        dense = torch.zeros_like(parts[0]).scatter_add_(2,x[...,None],unit[...,None]).cumsum(1)*gain[...,None]
        torch.testing.assert_close(gy, dense.gather(-1,y[...,None]).squeeze(-1),atol=4.e-5,rtol=1.e-5)
        assert dense.min() >= 0
    out=[]
    for k in LEVELS:
        value = change(g,p,gy,responsibilities[...,0],k)
        if check:
            alt=(parts[0]-k*dense).log_softmax(-1)
            loss=-m.target((alt,*parts[1:]),x,y)
            torch.testing.assert_close(value,loss+raw,atol=2.e-4,rtol=2.e-5)
        out.append(value)
    assert out[0].abs().amax()<1.e-5
    # The mass of fresh vocabulary types, with the public gate held fixed.
    t = torch.arange(x.shape[1],device=x.device)
    first=x.new_full((len(x),len(bucket)),len(t))
    first.scatter_reduce_(1,x,t[None].expand_as(x),reduce='amin',include_self=True)
    seen=first[:,None,:]<=t[None,:,None]
    assert torch.equal(~seen.gather(-1,y[...,None]).squeeze(-1),new)
    penalty = public[0].masked_fill(seen,-torch.inf).logsumexp(-1)-parts[0].masked_fill(seen,-torch.inf).logsumexp(-1)
    return torch.stack([-raw,penalty,new,low,gy,g.amax(-1),responsibilities[...,0],*out],-1).float()


def stats(v, name):
    a={k:v[...,i].astype('float64') for i,k in enumerate(COLS)}
    assert np.isfinite(v).all()
    new, low = [a[k].astype(bool) for k in ('fresh','low')]
    condition={'all':low|~low,'tail':low,'tail_new':low&new,'tail_seen':low&~new,
               'freq':~low,'new':new,'seen':~new}
    rows=[]
    for half in ('A','B'):
        sub = np.broadcast_to((np.arange(4096)<2048 if half=='A' else np.arange(4096)>=2048)[:,None],new.shape)
        for k in LEVELS:
            diff = a['delta_'+str(k)]
            entry=dict(model=name, half=half, strength=k)
            for label,mask in condition.items():
                take=mask&sub
                entry[label]=float(diff[take].mean())
                entry[label+'_n']=int(take.sum())
            mask = low&new&sub
            entry['group_cost']=float(a['group_cost'][mask].mean())
            entry['removed']=-entry['tail_new']/entry['group_cost'] if entry['group_cost']>0 else None
            entry['seen_credit']=float(a['target_credit'][low&(~new)&sub].mean())
            entry['valid']=int(entry['all']<=0 and entry['tail']<0 and entry['tail_new']<0 and entry['tail_seen']<=.01)
            rows.append(entry)
    return rows


def run(out):
    data=ROOT/'text'
    verify(data)
    docs=np.load(data/'dev.npy')
    assert docs.shape==(4096,257)
    out.mkdir(exist_ok=True)
    material=dict(program=sha(__file__),data=sha(data/'manifest.json'),labels=list(COLS))
    if (out/'source.json').exists():
        assert json.load(open(out/'source.json'))==material
    else:
        save(out/'source.json',material)
    shutil.copy(__file__,out)
    tok=torch.from_numpy(docs.astype('int64')).cuda()
    types=torch.from_numpy(np.load(data/'groups.npy').astype('int64')).cuda()
    rows, proof=[],[]
    for stage, seed, i, j in EXPERIMENTS:
        name=f'{stage}_{j}'
        folder=ROOT/'remote'/stage/'results/train'
        d=folder/f's{seed}_{PLAN[i][j]}'
        metrics=json.load(open(d/'metrics.json'))
        parent=json.load(open(folder/'manifest.json'))['files']
        assert parent[d.name+'/final.pt']==metrics['checkpoint']['sha256']==sha(d/'final.pt')
        assert metrics['budget']==metrics['tensorboard']['last_token']==52650496
        assert json.load(open(d/'config.json'))['dataset_sha256']==material['data']
        f=out/(name+'.npy')
        if not f.exists():
            m=restore(d)
            interval=8 if torch.cuda.mem_get_info()[0]>4.5e9 else 4
            chunks=[]
            for t,q in enumerate(tok.split(interval)):
                v=run_batch(m,q[:,:-1],q[:,1:],types,t==0)
                chunks.append(v.cpu().numpy())
                if t%max(1,1024//interval)==0:print('batch',name,t*interval,flush=True)
            del m
            with f.with_suffix('.partial').open('xb') as src:np.save(src,np.concatenate(chunks))
            f.with_suffix('.partial').rename(f)
        v=np.load(f)
        assert v.shape==(4096,256,len(COLS))
        reference=np.load(ROOT/'a13'/f.name,mmap_mode='r')
        np.testing.assert_allclose(reference[...,KEYS.index('loss')],v[...,0],rtol=1.e-5,atol=3.e-5)
        for col in ('fresh','low'):
            assert np.array_equal(reference[...,KEYS.index(col)],v[...,COLS.index(col)])
        rows.extend(stats(v,name))
        proof.append(dict(name=name,model=d.name,sha=sha(d/'final.pt'),trace=sha(f)))
        print(name,'verified',flush=True)
    dump(out/'credits.csv',rows)
    save(out/'models.json',proof)
    seal(out,dict(half=2048,docs=len(docs),levels=LEVELS,models=len(proof)))


if __name__=='__main__':run(ROOT/sys.argv[1])

