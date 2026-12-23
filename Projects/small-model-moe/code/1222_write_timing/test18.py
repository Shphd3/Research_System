"""H18. Actual V7 forward captures x5 and the four available slots; recompute only the suffix on scored positions."""
from replay import (boot, Replay, unit_rms, native_sdpa, gpu, rep, nll, npdict, merge, hashed)
from pathlib import Path
import torch, os, time, math, sys, numpy as np
O=Path(os.environ['TW_OUT'])
arms=['A','B','C','D','D6','Drop','Past','Self']
def capture(n,f,x,idx):
    layers=[];kv={};mask={};mem={};queries={}
    pf=n._proj_kv;flex=f.__globals__['_flex_attn_compiled']
    def cap(s):
        layers.append(s)
        return unit_rms(s)
    def project(a,c,s,wk,wv,t,j):
        k,v=pf(a,c,s,wk,wv,t,j);kv[t]=(k,v)
        return k,v
    def attend(q,k,v,score_mod,block_mask,enable_gqa):
        t=len(mask);mask[t]=block_mask
        if t in [6,7]:mem[t]=(k,v);queries[t]=q
        return flex(q,k,v,score_mod,block_mask,enable_gqa)
    try:
        n._proj_kv=project
        f.__globals__.update(unit_rms=cap,_flex_attn_compiled=attend)
        p=Replay(n,f,x,idx)
    finally:
        n._proj_kv=pf
        f.__globals__.update(unit_rms=unit_rms,_flex_attn_compiled=flex)
    assert tuple(kv)==(0,1,2,4,7) and len(layers)==11
    assert n.swa_loops==set([0,1,2,3,5,6,8]) or list(n.swa_loops)==[0,1,2,3,5,6,8]
    assert all(torch.equal(mask[t][idx],p.m8[:,0] if t in [6,8] else p.m9[:,0]) for t in range(6,10))
    h5=layers[6];h6=layers[7];src=[unit_rms(x) for x in layers[:7]]
    # No access to h6 in either early writer. In D, use h5 twice as specified.
    inputs={'B':p.an(6,h5,src),'D':p.an(7,h5,src+[src[-1]]),'Drop':p.an(7,h5,src),
            'A':p.an(7,h6,src+[unit_rms(h6)])}
    t=x.size(1);cos=n.cos[:,:,:t];sin=n.sin[:,:,:t]
    slots=[kv[j][1] for j in [0,1,2,4]]
    def write(u):
        k,v=n._proj_kv(u,cos,sin,n.body_wk[2],n.body_wv[2],7,2)
        gate=n.slot_gates[3](u).unflatten(-1,(4,5)).softmax(-1).transpose(1,2)
        fused=sum(gate[...,i:i+1]*v0 for i,v0 in enumerate(slots+[v]))
        return k,torch.cat((slots[0],fused),-1)
    stores={key:write(u) for key,u in inputs.items()}
    assert all(torch.equal(z,y) for z,y in zip(stores['A'],mem[7]))
    assert torch.equal(queries[6],n._proj_q(inputs['B'],cos,sin,n.body_wq[1],6,1))
    assert torch.equal(layers[7][:,-1],p.track[:,6])
    assert torch.equal(mem[6][0],kv[4][0])
    stores.update(C=stores['B'],D6=stores['D'],old=mem[6])
    p.a6=h5[p.i,idx];p.a7=h6[p.i,idx];p.s5=[a[p.i,idx] for a in src]
    return p,stores
def mixed(q,main,diag,p,m):
    # Keep the true diagonal for Past. Self reverses the two versions.
    k,v=main;kd,vd=diag
    score=q@rep(k).transpose(-2,-1)/math.sqrt(128)
    idx=p.idx[:,None,:,None].expand(-1,8,-1,1)
    ks=rep(kd).gather(2,idx.expand(-1,-1,-1,128))
    score=score.scatter(-1,idx,(q*ks).sum(-1,True)/math.sqrt(128))
    a=score.masked_fill(~m,-torch.inf).softmax(-1)
    return a@rep(v)+a.gather(-1,idx)*rep(vd-v).gather(2,idx.expand(-1,-1,-1,256))
def suffix(p,stores,arm):
    advance=arm in ('C','D6')
    h,s=(p.a6,p.s5.copy()) if advance else (p.a7,p.s5+[unit_rms(p.a7)])
    for t in range(6 if advance else 7,10):
        u=p.an(t,h,s);q=p.project_q(t,u)
        m=p.m8 if t in (6,8) else p.m9
        if arm=='Past':y=mixed(q,stores['D'],stores['A'],p,m)
        elif arm=='Self':y=mixed(q,stores['A'],stores['D'],p,m)
        else:y=native_sdpa(q,*stores[arm],m)
        x=h+p.project(t,u,y)
        h=x+p.ffn(t,x,s)
        s.append(unit_rms(h))
    return h
def full(n,f,x,arm,stores,p):
    # Independent full-length check. Intervene at attention, not inside the suffix implementation.
    seen=[];layers=[];orig=f.__globals__['_flex_attn_compiled']
    def cap(z):layers.append(z);return unit_rms(z)
    def replace(q,k,v,score_mod,block_mask,enable_gqa):
        t=len(seen);seen.append(t)
        if arm!='A' and t>=(6 if arm in ('C','D6') else 7):
            if arm in ('Past','Self'):
                ka,va=stores['A'];kd,vd=stores['D']
                aa=q@rep(ka).transpose(-2,-1);dd=q@rep(kd).transpose(-2,-1)
                eye=torch.eye(x.shape[1],device=x.device,dtype=torch.bool)
                target=eye if arm=='Self' else ~eye
                prob=(torch.where(target,dd,aa)/math.sqrt(128)).masked_fill(~block_mask,-torch.inf).softmax(-1)
                return (prob*target)@rep(vd)+(prob*~target)@rep(va)
            k,v=stores[arm]
        return orig(q,k,v,score_mod,block_mask,enable_gqa)
    try:
        f.__globals__.update(unit_rms=cap,_flex_attn_compiled=replace)
        h=f(n,x)[7]  # h9 follows h8 in the reference tuple
    finally:f.__globals__.update(unit_rms=unit_rms,_flex_attn_compiled=orig)
    if arm not in ('C','D6'):assert torch.equal(layers[7][p.i,p.idx],p.a7)
    return h[p.i,p.idx]
@torch.no_grad()
def batch(n,f,ids,verify):
    x,y=ids[:,:-1],ids[:,-32:]
    idx=torch.arange(x.size(1)-32,x.size(1),device=x.device)[None].expand(len(x),-1)
    p,stores=capture(n,f,x,idx)
    truth=p.logits(p.h9).log_softmax(-1)
    def loss(z):return -z.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    z={'target':y,'native':loss(truth)}
    for arm in arms:
        h=suffix(p,stores,arm)
        logp=p.logits(h).log_softmax(-1)
        z[arm]=loss(logp)
        z['top_'+arm]=logp.argmax(-1)
        z['kl_'+arm]=(truth.exp()*(truth-logp)).sum(-1)
        if verify:
            hh=full(n,f,x,arm,stores,p)
            err=(loss(p.logits(hh).log_softmax(-1))-z[arm]).abs().mean().item()
            print('full reference',arm,err,flush=True)
            assert err<.0001
    assert (z['native']-z['A']).abs().mean()<.0001
    return npdict(z)
if __name__=='__main__':
    step=int(sys.argv[1]);n,f=boot(f'base-{step}')
    for split in sys.argv[2:]:
        start=time.monotonic()
        target=O/f'{step}_{split}.npz'
        assert not target.exists()
        ids=gpu(np.load(O/(split+'.npz'))['ids'])
        chunks=[]
        for j,part in enumerate(ids.split(8 if split=='confirm' else 16)):
            chunks.append(batch(n,f,part,j==0))
            if j%16==0:print(step,split,j,round(time.monotonic()-start,2),'GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
        z=merge(target,chunks)
        print('finished',step,split,len(ids),hashed(target),time.monotonic()-start,flush=True)
