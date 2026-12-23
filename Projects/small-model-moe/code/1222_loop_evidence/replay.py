"""H16, frozen selected-query suffix replay. shapes: B,Hkv=4,time,D=128; Q has eight heads."""
import os, math, time, csv, json, hashlib, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import engine
from engine import Replay, gpu, tok, enc, cos, unit_rms, npdict, save, merge, native_sdpa
from model import apply_rope_q
out=Path(os.environ['EV_OUT']);log=Path(os.environ['EV_LOG']);report=Path(os.environ['EV_REPORT'])
def boot(case):
    engine.setup(122211)
    torch.cuda.set_per_process_memory_fraction(.65)
    n,f=engine.start(case)
    n.requires_grad_(False)
    assert not any(v.requires_grad for v in n.parameters())
    assert n.head.weight is n.emb.weight
    return n,f
def rep(x):return x.repeat_interleave(2,1)
def score(q,k):return q@rep(k).transpose(-2,-1)/math.sqrt(q.shape[-1])
def att(q,k,m):return score(q,k).masked_fill(~m,-torch.inf).softmax(-1)
def read(a,b):return a@rep(b)
def norm(x):return torch.linalg.vector_norm(x,dim=-1,keepdim=True)
def same(x,b):return x*norm(b)/norm(x).clamp_min(1.e-12)
def rnglike(x,seed):
    g=torch.Generator(device=x.device).manual_seed(seed)
    return torch.randn(x.shape,dtype=x.dtype,device=x.device,generator=g)
def grouped(x):return x.unflatten(-2,(4,32))
def center(x):return (grouped(x)-grouped(x).mean(-2,keepdim=True)).flatten(-3,-2)
def blocks(x):
    e=grouped(x)
    return e.mean(-2,keepdim=True).expand_as(e).flatten(-3,-2)
def shift(x):return grouped(x).roll(1,-3).flatten(-3,-2)
def wrong(x):return grouped(x).roll(16,-2).flatten(-3,-2)
def cg(x,heads=4):return x.reshape(x.shape[0],heads,-1,x.shape[-1])
def gram(x): # heads before all sampling axes
    x=cg(x).transpose(0,1).flatten(1,-2)
    return torch.bmm(x.transpose(1,2).double(),x.double())
def perblock(a,v):
    # v: [B,4,128,D], a: [B,8,Q,T]. result [B,8,Q,4,D].
    return (a[...,:128].unflatten(-1,(4,32)).transpose(2,3)@grouped(rep(v))).transpose(2,3)
def nll(logits,y):return torch.logsumexp(logits,-1)-logits.gather(-1,y.unsqueeze(-1)).squeeze(-1)
def statfile(name,rows):
    with open(log/name,'w',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def hashed(f):
    h=hashlib.sha256()
    with open(f,'rb') as fd:
        for x in iter(lambda:fd.read(2**20),b''):h.update(x)
    return h.hexdigest()
def getdata(name):return np.load(out/(name+'.npz'))['ids']
def peak():return round(torch.cuda.max_memory_allocated()/1e9,3)
class Matrix(Replay):
    """Capture actual L4 and L7 caches from the saved V7 forward and selected earlier states."""
    def __init__(self,n,f,x,idx,verify=False):
        raw=f.__globals__['unit_rms']; normal=f.__globals__['_flex_attn_compiled']
        original=n._proj_kv
        kv={}; post=[];self.qa={}; self.banks={};self.slot={}
        def proj(a,c,s,wk,wv,t,j):
            k,v=original(a,c,s,wk,wv,t,j)
            kv[t]=v
            if t in [4,7] and n.arm!='latest':
                self.slot[t]=n.slot_gates[len(kv)-2](a).unflatten(-1,(4,len(kv))).softmax(-1).transpose(1,2)
            return k,v
        def cap(z):post.append(z);return raw(z)
        def flex(q,k,v,score_mod,block_mask,enable_gqa):
            t=len(self.qa)
            self.qa[t]=q.transpose(1,2)[torch.arange(x.shape[0],device=x.device)[:,None],idx].transpose(1,2)
            if t in [4,7]:self.banks[t]=(k,v)
            return normal(q,k,v,score_mod,block_mask,enable_gqa)
        try:
            n._proj_kv=proj
            f.__globals__.update(unit_rms=cap,_flex_attn_compiled=flex)
            super().__init__(n,f,x,idx,verify)
        finally:
            f.__globals__.update(unit_rms=raw,_flex_attn_compiled=normal)
            n._proj_kv=original
        assert len(post)==11 and tuple(kv)==(0,1,2,4,7)
        self.x6=post[7][self.i,idx]
        self.x3=post[4][self.i,idx]
        self.post=[v[self.i,idx] for v in post]
        self.k4,self.v4=self.banks[4]
        self.f4=self.v4[...,128:]
        self.f7=self.v[...,128:]
        self.v0=self.v[...,:128]
        self.raw=kv
        self.s6=self.s[:-1]
        self.xn7=self.an(7,self.x6,self.s6)
        self.att={t:att(self.q[t],self.k,self.m8 if t==8 else self.m9) for t in (7,8,9)}
        self.r9true=native_sdpa(self.q[9],self.k,self.v,self.m9)
        assert all(torch.equal(self.q[t],self.qa[t]) for t in (7,8,9))
        if verify:
            for t in (4,7):
                target=self.banks[t][1][...,128:]
                fnew=sum(self.slot[t][...,i:i+1]*v for i,(j,v) in enumerate(kv.items()) if j<=t) if n.arm!='latest' else kv[t]
                assert (fnew-target).abs().max()<2e-6
            for t in [7,8,9]:
                r=read(self.att[t],self.v)
                ref={7:self.r7,8:self.r8,9:self.r9true}[t]
                assert (r-ref).abs().mean()<1e-5
            assert (self.x6-self.post[7]).abs().max()==0
    def features(self,begin=0,end=128):
        c=self.n.cos[:,:,:self.k.size(-2)];s=self.n.sin[:,:,:self.k.size(-2)]
        def unrotate(k):return apply_rope_q(k,c,-s)
        return {key:v[:,:,begin:end] for key,v in dict(K4=unrotate(self.k4),F4=self.f4,V0=self.v0,K7=unrotate(self.k),F7=self.f7).items()}
    def final(self,h):
        # h is selected x8. Downstream keys never change.
        return self.finish(h)
    def swap(self,ffs,begin=0,active=(7,8,9),partial=False):
        """Per-key intervention in past F, recomputing states, attention, gates, routing & FFN through L9."""
        titles=list(ffs); nrep=len(titles);b=self.x.shape[0]
        def tile(y):return torch.cat([y]*nrep,0) if nrep>1 else y
        k=tile(self.k); ref=tile(self.v)
        v=torch.cat(list(ffs.values()),0)
        assert begin+v.size(-2)<=int(self.idx.min())
        vf=torch.cat([ref[...,:128],torch.cat([ref[:,:,:begin,128:],v,ref[:,:,begin+v.size(-2):,128:]],2)],-1)
        src=[tile(v) for v in self.s6]
        h=tile(self.x6);c=tile(self.c);sn=tile(self.sn)
        for t in (7,8,9):
            xn=self.an(t,h,src)
            if t==7:q=tile(self.q[7])
            else:q=self.n._proj_q(xn,c,sn,self.n.body_wq[2],t,2)
            m=tile(self.m8 if t==8 else self.m9)
            val=vf if t in active else ref
            if torch.is_grad_enabled() and v.requires_grad:
                r=read(att(q,k,m),val)
            else:r=native_sdpa(q,k,val,m)
            a=self.project(t,xn,r)
            h=h+a
            h=h+self.ffn(t,h,src)
            src.append(unit_rms(h))
        return dict(zip(titles,h.chunk(nrep,0)))
    def swap8(self,reads,delta=False):
        names=list(reads); b=len(names)
        s=[x.repeat(b,1,1) for x in self.s]
        h=self.z.repeat(b,1,1)+self.project(8,self.xn.repeat(b,1,1),torch.cat(list(reads.values())))
        hh=h+self.ffn(8,h,s)
        return dict(zip(names,hh.chunk(b,0)))
    def ce(self,h,y):return nll(self.logits(h),y)
def panel(net,f,batch,verify=False,lastq=32):
    idx=torch.arange(batch.size(1)-1-lastq,batch.size(1)-1,device='cuda').expand(batch.shape[0],-1)
    return Matrix(net,f,batch[:,:-1],idx,verify),batch[:,-lastq:]
def chunks(d,k):
    names=list(d)
    for j in range(0,len(names),k):yield {n:d[n] for n in names[j:j+k]}
def measure(p,y,h,orig):return p.ce(h,y)-orig
def make_pilot(case):
    n,f=boot(case);data=gpu(getdata('pilot'))
    p,y=panel(n,f,data,True)
    v=p.features()
    rot=apply_rope_q(v['K7'],n.cos[:,:,:128],n.sin[:,:,:128])
    null=p.swap({'true':v['F7'],'true2':v['F7']})
    diff=(p.logits(null['true'])-p.logits(p.h9)).abs()
    q=data.clone();q[:,145:]=q.flip(0)[:,145:]
    pert,_=panel(n,f,q)
    first=17
    fc=p.swap({'mm':v['F7']-center(v['F7'])})['mm']
    dc=pert.features()['F7']
    vc=pert.swap({'mm':dc-center(dc)})['mm']
    dat=dict(case=case,native_mae=p.err,full_mae=diff.mean().item(),full_max=diff.max().item(),full_nll_mae=(p.ce(null['true'],y)-p.ce(p.h9,y)).abs().mean().item(),
             double_max=(null['true']-null['true2']).abs().max().item(),unrotate_max=(rot-p.k[:,:,:128]).abs().max().item(),
             future_cache=(p.f7[:,:,:128]-pert.f7[:,:,:128]).abs().max().item(),future_change=(p.h9[:,:first]-pert.h9[:,:first]).abs().mean().item(),
             future_pooled=(fc[:,:first]-vc[:,:first]).abs().mean().item(),masks_agree=bool(torch.equal(p.m8,p.m9)),peak_GB=peak())
    print(json.dumps(dat),flush=True)
    assert max(dat[k] for k in ['full_mae','native_mae','future_cache','future_change','future_pooled','unrotate_max','double_max'])<.001 and dat['masks_agree']
    return dat
if __name__=='__main__':
    with torch.no_grad():
        statfile('replay.csv',[make_pilot(case) for case in sys.argv[1:]])
