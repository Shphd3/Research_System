"""Qwen3-0.6B frozen forward with one spectrally split middle attention block."""
from pathlib import Path
import os
import torch
from torch import nn
from torch.nn import functional as F

MODEL = Path(os.environ.get("QWEN_BASE", "/data/250010109/model_cache/Qwen3-0.6B-Base-official"))
HEAD = 128
H = 16
KV = 8
WIDTH = 1024
LAYER = 13


def frozen_linear(w):
    m = nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
    m.weight = nn.Parameter(w, requires_grad=False)
    return m


def rms(x, weight):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * weight


def rotate(x, cos, sin):
    left, right = x.chunk(2, -1)
    return x * cos + torch.cat((-right, left), -1) * sin


class BaseAttention(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.qkv = frozen_linear(torch.cat([w(k+"_proj.weight") for k in "qkv"]))
        self.o_proj = frozen_linear(w("o_proj.weight"))
        self.register_buffer("q_norm", w("q_norm.weight"))
        self.register_buffer("k_norm", w("k_norm.weight"))

    def qkv_heads(self, flat, rope):
        b,t,_ = flat.shape
        q,k,v = [z.reshape(b,t,-1,HEAD).transpose(1,2) for z in flat.split([H*HEAD, KV*HEAD, KV*HEAD], -1)]
        q = rotate(rms(q, self.q_norm), *rope)
        k = rotate(rms(k, self.k_norm), *rope)
        return q,k,v

    @staticmethod
    def attend(q,k,v):
        # Right-padded batches: no padding token can precede a valid query.
        z = F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),is_causal=True)
        return z.transpose(1,2).reshape(q.shape[0],q.shape[2],-1)

    def forward(self, x, rope):
        return self.o_proj(self.attend(*self.qkv_heads(self.qkv(x),rope)))


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.attn = BaseAttention(lambda k:w("self_attn."+k))
        self.register_buffer("pre", w("input_layernorm.weight"))
        self.register_buffer("post",w("post_attention_layernorm.weight"))
        self.gate_up = frozen_linear(torch.cat([w("mlp.gate_proj.weight"),w("mlp.up_proj.weight")]))
        self.down = frozen_linear(w("mlp.down_proj.weight"))

    def finish(self, x, write):
        x = x + write
        gate,up = self.gate_up(rms(x,self.post)).chunk(2,-1)
        return x + self.down(F.silu(gate)*up)


class HeadAdapters(nn.Module):
    def __init__(self, seed):
        super().__init__()
        gen=torch.Generator(device='cpu').manual_seed(seed)
        self.a=nn.Parameter(torch.empty(H+2*KV,4,WIDTH).uniform_(-WIDTH**-.5,WIDTH**-.5,generator=gen))
        self.b=nn.Parameter(torch.zeros(H+2*KV,HEAD,4))

    def forward(self,x):
        mid=F.linear(x,self.a.flatten(0,1).to(x.dtype)).reshape(*x.shape[:-1],-1,4)
        return torch.einsum("bthr,hdr->bthd",mid,self.b.to(x.dtype)).flatten(-2)


class LayerSplit(nn.Module):
    def __init__(self, base, arm, seed):
        super().__init__()
        self.base=base
        self.arm=arm
        self.adapters=HeadAdapters(seed).to(base.qkv.weight.device)
        self.rank_audit = {}
        if arm!="A":
            hbank=[];tbank=[]; raw=base.qkv.weight.detach().reshape(-1,HEAD,WIDTH)
            gen=torch.Generator(device='cpu').manual_seed(seed+73001)
            for idx,wh in enumerate(raw):
                # SVD is one-time, independent of the training GPU and token stream.
                w=wh.float().cpu()
                u,s,vh=torch.linalg.svd(w,full_matrices=False)
                keep=s>s[0]*torch.finfo(torch.float32).eps*max(w.shape)
                rank=int(keep.sum());perm=torch.randperm(len(s),generator=gen) if arm=="D" else torch.arange(len(s))
                high=perm[:8];tail=perm[8:]
                sv=s.clone()
                if arm in ('C','D'):
                    sv[keep]=torch.sqrt(s[keep].square().mean());sv[~keep]=0
                made=[(u[:,ids]*sv[ids])@vh[ids] for ids in (high,tail)]
                hbank.append(made[0]);tbank.append(made[1])
                self.rank_audit[str(idx)]={"rank":rank,"head_indices":high.tolist(),
                    "original_frob":float(w.norm()),"new_frob":float((made[0]+made[1]).norm()),
                    "decomposition_relative_error":float(((u*s)@vh-w).norm()/w.norm())}
            self.register_buffer("w_head",torch.cat(hbank).to(raw))
            self.register_buffer("w_tail",torch.cat(tbank).to(raw))
        self.capture=False;self.delta_fn=None;self.recombine=False;self.trace=None

    @staticmethod
    def select(x,lengths):
        return x[torch.arange(x.shape[0],device=x.device),lengths-1]

    def forward(self,x,rope,lengths):
        if self.recombine:
            return self.base.o_proj(self.base.attend(*self.base.qkv_heads(
                F.linear(x,self.w_head)+F.linear(x,self.w_tail),rope)))
        flat=self.base.qkv(x) if self.arm=='A' else F.linear(x,self.w_tail)
        flat=flat+self.adapters(x)
        qt,kt,vt=self.base.qkv_heads(flat,rope)
        zt=self.base.attend(qt,kt,vt)
        zh=None; high=None
        if self.arm!='A':
            high=self.base.qkv_heads(F.linear(x,self.w_head),rope)
            zh=self.base.attend(*high)
        write=self.base.o_proj(zt if zh is None else zt+zh)
        if self.capture or self.delta_fn is not None:
            self.tail_write_current=self.base.o_proj(self.select(zt,lengths))
            self.head_write_current=self.base.o_proj(self.select(zh,lengths)) if zh is not None else None
            self.live=(x,rope,flat,qt,kt,vt)
            if self.capture:
                self.trace=dict(tail=(qt,kt,vt),head=high)
            if self.delta_fn is not None:
                delta=self.delta_fn(x,lengths)
                write=write.clone()
                write[torch.arange(x.shape[0],device=x.device),lengths-1]+=delta.to(write.dtype)
        return write

    def expert_forward(self,x,lengths,q_delta,v_delta):
        """Only final Q and that expert's revisited prefix V change. Return write difference."""
        _,rope,flat,qt,kt,vt=self.live
        ids=torch.arange(len(x),device=x.device);at=lengths-1
        cos,sin=rope
        qraw=self.select(flat[:,:,:H*HEAD],lengths)
        cv,sv=cos[0,0,at].unsqueeze(1),sin[0,0,at].unsqueeze(1)
        q_new=rotate(rms((qraw+q_delta.to(x.dtype)).reshape(-1,H,HEAD),self.base.q_norm),cv,sv)
        k=kt.repeat_interleave(2,1)
        def read(q,v):
            scores=(q.unsqueeze(-2)@k.transpose(-1,-2)).squeeze(-2).float()/HEAD**.5
            scores.masked_fill_(torch.arange(x.shape[1],device=x.device)[None,None,:]>=lengths[:,None,None],-torch.inf)
            weights=scores.softmax(-1).to(x.dtype)
            return torch.einsum('bht,bhtd->bhd',weights,v.repeat_interleave(2,1)).flatten(1)
        v_new=vt+v_delta.reshape(len(x),x.shape[1],KV,HEAD).transpose(1,2).to(x.dtype)
        return self.base.o_proj(read(q_new,v_new)-read(qt[ids,:,at],vt))


class SplitModel(nn.Module):
    def __init__(self,arm='C',seed=17,dtype=torch.bfloat16,device='cuda'):
        super().__init__()
        from safetensors import safe_open
        self.device=torch.device(device)
        with safe_open(str(MODEL/'model.safetensors'),framework='pt',device='cpu') as src:
            def load(n):return src.get_tensor(n).to(device=device,dtype=dtype)
            self.embed=nn.Embedding.from_pretrained(load('model.embed_tokens.weight'),freeze=True)
            self.layers=nn.ModuleList([Block(lambda k,i=i:load(f'model.layers.{i}.{k}')) for i in range(28)])
            self.register_buffer("norm",load("model.norm.weight"))
        self.attn=LayerSplit(self.layers[LAYER].attn,arm,seed)
        self.arm=arm
        inv=1./(1000000.**(torch.arange(0,HEAD,2,device=device).float()/HEAD))
        self.register_buffer('inv',inv)
        self.eval()

    def rope(self,ids):
        ang=torch.arange(ids.shape[1],device=ids.device,dtype=torch.float32)[:,None]*self.inv[None,:]
        ang=torch.cat([ang,ang],-1)[None,None]
        return ang.cos().to(self.embed.weight.dtype),ang.sin().to(self.embed.weight.dtype)

    def run(self,ids,lengths,stop_at_split=False):
        x=self.embed(ids);rope=self.rope(ids)
        for i,layer in enumerate(self.layers):
            normed=rms(x,layer.pre)
            write=self.attn(normed,rope,lengths) if i==LAYER else layer.attn(normed,rope)
            if stop_at_split and i==LAYER:return
            x=layer.finish(x,write)
        return F.linear(rms(self.attn.select(x,lengths),self.norm),self.embed.weight).float()

    def logits(self,ids,lengths,delta_fn=None):
        self.attn.delta_fn=delta_fn
        try:return self.run(ids,lengths)
        finally:
            self.attn.delta_fn=None
            if not self.attn.capture:self.attn.live=None

    @torch.no_grad()
    def features(self,ids,lengths):
        self.attn.capture=True
        try:
            self.run(ids,lengths,True)
            return dict(x=self.attn.live[0],tail_write=self.attn.tail_write_current,head_write=self.attn.head_write_current)
        finally:self.attn.capture=False;self.attn.trace=None;self.attn.live=None

    @torch.no_grad()
    def inspect(self,ids,lengths,query_indices):
        self.attn.capture=True
        try:
            self.run(ids,lengths,True)
            result={};rows=torch.arange(len(ids),device=ids.device)[:,None]
            for name,features in self.attn.trace.items():
                if features is None:continue
                q,k,v=features;q=q.transpose(1,2)[rows,query_indices]
                scores=torch.einsum('bjhd,bhtd->bjht',q.float(),k.repeat_interleave(2,1).float())*HEAD**-.5
                scores.masked_fill_(torch.arange(ids.shape[1],device=ids.device)[None,None,None,:]>query_indices[:,:,None,None],-torch.inf)
                probs=scores.softmax(-1)
                z=torch.einsum('bjht,bhtd->bjhd',probs.to(v.dtype),v.repeat_interleave(2,1))
                result[name]=dict(q=q,k=k.transpose(1,2),v=v.transpose(1,2),probs=probs,write=self.attn.base.o_proj(z.flatten(-2)))
            return result
        finally:self.attn.capture=False;self.attn.trace=None;self.attn.live=None

    def adapter_state(self):return {k:v.detach().cpu().clone() for k,v in self.attn.adapters.state_dict().items()}
    def load_adapter(self,state):self.attn.adapters.load_state_dict(state)
