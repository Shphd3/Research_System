"""Answer-position Q/O expert transfer with immutable causal fact caches.

Each scored token is a separate deployment decision. Its adapted hidden state is
never substituted for the cached prefix of another scored token, including Wiki.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from qwen_train import LookupModel
from split_model import HEAD,H,KV,WIDTH,rms

ARMS=("shared","readout","oracle","gate","random_oracle","random_gate")
ROOT_LAYER=12
LAST_LAYER=17


class Pair(nn.Module):
    """Q input/right span and O output/left span remain computable from r-column factors."""
    def __init__(self,rank):
        super().__init__()
        self.qin=nn.Parameter(torch.empty(rank,WIDTH).uniform_(-WIDTH**-.5,WIDTH**-.5))
        self.qout=nn.Parameter(torch.zeros(H*HEAD,rank))
        self.oin=nn.Parameter(torch.zeros(rank,H*HEAD))
        self.oout=nn.Parameter(torch.empty(WIDTH,rank).uniform_(-rank**-.5,rank**-.5))

    def q(self,x):
        return F.linear(F.linear(x,self.qin.to(x.dtype)),self.qout.to(x.dtype))

    def o(self,z):
        return F.linear(F.linear(z,self.oin.to(z.dtype)),self.oout.to(z.dtype))

    def basis(self):
        return torch.stack([torch.linalg.qr(m,mode='reduced').Q for m in (self.qin.T,self.oout)])


class Roots(nn.Module):
    def __init__(self,single):
        super().__init__()
        self.root=Pair(4 if single else 2)
        self.leaves=nn.ModuleList([] if single else [Pair(2) for _ in range(4)])


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(WIDTH,72,bias=False)
        self.up=nn.Linear(72,WIDTH,bias=False);nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return F.linear(F.linear(x,self.down.weight.to(x.dtype)),self.up.weight.to(x.dtype))


def dispatched(leaves,field,x,route):
    """Exactly one leaf forward per position. Nonselected leaves have no task gradient."""
    a=x.flatten(0,1);r=route.flatten()
    dim=H*HEAD if field=="q" else WIDTH
    y=a.new_zeros(len(a),dim)
    for lab,m in enumerate(leaves):
        rows=(r==lab).nonzero(as_tuple=True)[0]
        if rows.numel():
            inp=a.index_select(0,rows)
            out=m(inp) if field=="read" else getattr(m,field)(inp)
            y=y.index_copy(0,rows,out)
    return y.reshape(*x.shape[:2],dim)


class Expert(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        self.arm=arm
        # Equal-order initial routing network for every arm.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+20001)
            self.gate=nn.Sequential(nn.Linear(WIDTH,8),nn.Tanh(),nn.Linear(8,4))
            torch.manual_seed(seed+32101)
            if arm=="readout":
                self.read=nn.ModuleList([Readout() for _ in range(4)])
            else:
                self.layers=nn.ModuleList([Roots(arm=="shared") for _ in range(6)])
        self.n_control=sum(p.numel() for p in self.gate.parameters())
        self.active=self.n_control+147456
        if self.n_control!=8236:raise AssertionError(self.n_control)

    def policy(self,start,train=False,temp=1.,noise=None):
        # Shared scalar controls all adapters, so the router-sized network is
        # also active and differentiable in every control.
        logits=self.gate(F.layer_norm(start.detach().float(),(WIDTH,)))
        gain=1+.15*torch.tanh(logits).mean(-1,keepdim=True)
        probs=(logits/temp).softmax(-1)
        selected=(logits/temp+noise).argmax(-1) if train and noise is not None else logits.argmax(-1)
        return gain,probs,selected

    def orth(self):
        if self.arm=="readout" or self.arm=="shared":return self.gate[0].weight.new_zeros(())
        # Q: right span in input hidden space. O: left span in residual space.
        # Differentiation only uses structural leaf factors of size 1024x2.
        q=torch.stack([torch.stack([torch.stack([p.qin.T,p.oout]) for p in m.leaves]) for m in self.layers])
        u=torch.linalg.qr(q,mode="reduced").Q
        terms=[]
        for i in range(4):
            for j in range(i):
                v=u[:,i].transpose(-1,-2)@u[:,j]
                terms.append(v.square().sum((-2,-1)).mean()/u.shape[-1])
        return torch.stack(terms).mean()


def select(x,pos):
    return x[torch.arange(len(x),device=x.device)[:,None],pos]


@dataclass
class Cache:
    start: torch.Tensor
    positions: torch.Tensor
    rope: tuple
    kv: list
    native: torch.Tensor


@torch.no_grad()
def prepare_cache(model,ids,pos):
    """Prefix and all off-query rows always follow the frozen course model."""
    x=model.embed(ids);rope=model.rope(ids);kv=[];start=None
    for i,block in enumerate(model.layers):
        pre=rms(x,block.pre)
        if i==ROOT_LAYER:start=select(x,pos)
        flat=block.attn.qkv(pre)
        if str(i) in model.updates:flat=flat+model.updates[str(i)](pre)
        q,k,v=block.attn.qkv_heads(flat,rope)
        if i>=ROOT_LAYER:
            kv.append((k.repeat_interleave(H//KV,1),v.repeat_interleave(H//KV,1)))
        # final hidden is retained for an independent zero-update/native check
        x=block.finish(x,block.attn.o_proj(block.attn.attend(q,k,v)))
    cos,sin=rope
    qr=(cos[0,0][pos][:,None],sin[0,0][pos][:,None])
    return Cache(start,pos,qr,kv,rms(select(x,pos),model.norm))


def query_read(q,kself,vself,k,v,pos):
    """Predict each target with original prefix K/V and its own adapted self key/value."""
    # q has [B,H,Q,D], where Q can be every scored position of a Wiki excerpt.
    rr=pos[:,None,:,None];positions=torch.arange(k.shape[2],device=k.device)[None,None,None,:]
    dot=(q@k.transpose(-2,-1)).float()/math.sqrt(HEAD)
    self_key=kself.repeat_interleave(H//KV,1);self_val=vself.repeat_interleave(H//KV,1)
    self_score=(q*self_key).float().sum(-1,keepdim=True)/math.sqrt(HEAD)
    dot=torch.where(positions==rr,self_score,dot).masked_fill(positions>rr,-torch.inf)
    w=dot.softmax(-1).to(v.dtype)
    at=pos[:,None,:,None].expand(-1,H,-1,1)
    old=v.gather(2,at.expand(-1,-1,-1,HEAD))
    values=w@v+w.gather(-1,at)*(self_val-old)
    return values.transpose(1,2).flatten(-2)


def run(model,cache,expert,route,gain,straight=None):
    """Frozen tokenwise cache replay, identical for every stage-2 arm."""
    x=cache.start; arm=expert.arm if expert is not None else "none"
    for j,i in enumerate(range(ROOT_LAYER,len(model.layers))):
        block=model.layers[i];pre=rms(x,block.pre);att=block.attn;flat=att.qkv(pre)
        if i<=LAST_LAYER:flat=flat+model.updates[str(i)](pre)
        k,v=cache.kv[j]
        if i>LAST_LAYER or arm in ("none","readout"):
            q,ks,vs=att.qkv_heads(flat,cache.rope)
            write=att.o_proj(query_read(q,ks,vs,k,v,cache.positions))
        else:
            m=expert.layers[j];baseq,basekv=flat.split([H*HEAD,2*KV*HEAD],-1)
            g=gain.to(x.dtype)
            qroot,ks,vs=att.qkv_heads(torch.cat([baseq+g*m.root.q(pre),basekv],-1),cache.rope)
            zr=query_read(qroot,ks,vs,k,v,cache.positions)
            write=att.o_proj(zr)+g*m.root.o(zr)
            if arm!="shared":
                dq=dispatched(m.leaves,"q",pre,route)
                qleaf,_,_=att.qkv_heads(torch.cat([baseq+g*dq,basekv],-1),cache.rope)
                zl=query_read(qleaf,ks,vs,k,v,cache.positions)
                # Root and selected leaf independently read the same K/V.
                # Average their full native writes. Residual adapters start at zero.
                leaf=(att.o_proj(zl-zr)*.5+g*dispatched(m.leaves,"o",zl,route))
                write=write+leaf*(straight.to(x.dtype) if straight is not None else 1.)
        x=block.finish(x,write)
    h=rms(x,model.norm)
    if arm=="readout":h=h+gain.to(h.dtype)*dispatched(expert.read,"read",h,route)
    return h


def final_readout(h,expert,route,gain):
    return h+gain.to(h.dtype)*dispatched(expert.read,"read",h,route)
