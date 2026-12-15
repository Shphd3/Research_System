"""Ten-layer causal decoder and the equal-active-parameter E03 comparison."""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

WIDTH, HEADS, HEAD_DIM, EMB, RANK = 256, 4, 64, 64, 16
VOCAB = 151936
ARMS = ("G1","G2","G3","G4","G4free","G5gate","G5cluster","G6gate","G6cluster","G6oracle")
QO_ARMS = set(ARMS[3:])
CONTROL_SOURCE = {"G6gate":"G5gate","G6cluster":"G5cluster","G6oracle":"G4"}


def linear(a,b):
    return nn.Linear(a,b,bias=False)


class RMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(WIDTH))
    def forward(self,x):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)*self.weight).to(x.dtype)


class Rope(nn.Module):
    def __init__(self):
        super().__init__()
        angles=torch.outer(torch.arange(2048,dtype=torch.float32),10000**(-torch.arange(0,HEAD_DIM,2).float()/HEAD_DIM))
        self.register_buffer("cos",angles.cos(),persistent=False)
        self.register_buffer("sin",angles.sin(),persistent=False)
    def forward(self,x,positions):
        p=positions if positions.ndim==2 else positions[None]
        c=self.cos[p][:,None].to(x.dtype)
        s=self.sin[p][:,None].to(x.dtype)
        a,b=x[...,::2],x[...,1::2]
        return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)


def heads(x):
    return x.unflatten(-1,(HEADS,HEAD_DIM)).transpose(1,2)

def merge(x):
    return x.transpose(1,2).reshape(x.shape[0],x.shape[2],WIDTH)

def sdpa(q,k,v,mask=None,causal=False):
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal)


class MLP(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.up=linear(WIDTH,hidden)
        self.down=linear(hidden,WIDTH)
    def forward(self,x):
        return self.down(F.gelu(self.up(x),approximate="tanh"))


class LocalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1,self.n2=RMS(),RMS()
        self.qkv=linear(WIDTH,3*WIDTH)
        self.o=linear(WIDTH,WIDTH)
        self.mlp=MLP(1024)
    def forward(self,x,rope,pos):
        q,k,v=map(heads,self.qkv(self.n1(x)).chunk(3,dim=-1))
        q,k=rope(q,pos),rope(k,pos)
        h=x+self.o(merge(sdpa(q,k,v,causal=True)))
        return h+self.mlp(self.n2(h)),k,v
    def last_read(self,stage_input,lengths,k,rope):
        rows=torch.arange(len(stage_input),device=stage_input.device)
        pos=lengths-1
        q=F.linear(self.n1(stage_input[rows,pos]),self.qkv.weight[:WIDTH])
        q=rope(heads(q[:,None]),pos[:,None])
        logits=(q.float()@k.float().transpose(-1,-2))/math.sqrt(HEAD_DIM)
        prior=torch.arange(k.size(2),device=k.device)[None,:]<lengths[:,None]
        return logits.masked_fill(~prior[:,None,None],-torch.inf).softmax(-1)[:,:,0].mean(1)
    def operators(self):
        q,k,v=self.qkv.weight.chunk(3,0)
        return q,self.o.weight,k,v


class RankWeight(nn.Module):
    """One low-rank tensor for each leaf. Advanced indexing selects a single leaf per row."""
    def __init__(self):
        super().__init__()
        self.down=nn.Parameter(torch.empty(4,RANK,WIDTH))
        self.up=nn.Parameter(torch.empty(4,WIDTH,RANK))
    def forward(self,x,route):
        h=torch.bmm(self.down[route],x.unsqueeze(-1))
        return torch.bmm(self.up[route],h).squeeze(-1)


class Consumer(nn.Module):
    def __init__(self,expert,ffn):
        super().__init__()
        self.n1,self.n2=RMS(),RMS()
        self.q,self.o=linear(WIDTH,WIDTH),linear(WIDTH,WIDTH)
        self.mlp=MLP(ffn)
        if expert:
            self.leaf_q,self.leaf_o=RankWeight(),RankWeight()
    def forward(self,x,k,v,mask,rope,pos,route,strength,want_mass=None):
        h=self.n1(x)
        qr=rope(heads(self.q(h[:,None])),pos[:,None])
        root=merge(sdpa(qr,k,v,mask))[:,0]
        write=self.o(root)
        qs=None
        if hasattr(self,"leaf_q"):
            qs=rope(heads(self.leaf_q(h,route)[:,None]),pos[:,None])
            extracted=merge(sdpa(qs,k,v,mask))[:,0]
            write=write+strength[:,None].to(write.dtype)*self.leaf_o(extracted,route)
        if want_mass is not None:
            for tag,q in (("common",qr),("leaf",qs)):
                if q is None:continue
                dots=(q.float()@k.float().transpose(-1,-2))/math.sqrt(HEAD_DIM)
                attn=dots.masked_fill(~mask,-torch.inf).softmax(-1)[:,:,0].mean(1)
                want_mass[tag]=attn
        h=x+write
        return h+self.mlp(self.n2(h))
    def operators(self):
        return self.q.weight,self.o.weight,None,None


class EndBank(nn.Module):
    """Four readout experts with 65,536 active task-specific weights per example."""
    def __init__(self):
        super().__init__()
        self.down=nn.Parameter(torch.empty(4,128,WIDTH))
        self.up=nn.Parameter(torch.empty(4,WIDTH,128))
    def forward(self,x,route):
        u=torch.bmm(self.down[route],x.unsqueeze(-1))
        return torch.bmm(self.up[route],F.gelu(u,approximate="tanh")).squeeze(-1)


class MicroDecoder(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        self.embed=nn.Embedding(VOCAB,EMB)
        self.in_proj=linear(EMB,WIDTH)
        self.out_proj=linear(WIDTH,EMB)
        self.route_in=linear(WIDTH,8)
        self.route_out=linear(8,4)
        self.final_norm=RMS()
        self.rope=Rope()
        self.layers=nn.ModuleList([LocalBlock() for _ in range(10 if arm=='G1' else 6)])
        if arm!='G1':
            ffn=1248 if arm=='G3' or arm in QO_ARMS else 1280
            self.layers.extend([Consumer(arm in QO_ARMS,ffn) for _ in range(4)])
        if arm=='G3':self.end_bank=EndBank()
        self.register_buffer("cluster_mean",torch.zeros(WIDTH))
        self.register_buffer("centers",torch.zeros(4,WIDTH))
        self.register_buffer("centers_ready",torch.tensor(False))
        self.initialize(seed)
    def initialize(self,seed):
        # Equal common tensors for paired seeds even when module banks differ.
        with torch.no_grad():
            for name,p in self.named_parameters():
                if p.ndim==1:p.fill_(1);continue
                key=int.from_bytes(hashlib.sha256(f'{seed}/{name}'.encode()).digest()[:8],'little')%(2**63)
                gen=torch.Generator(device=p.device).manual_seed(key)
                if name=='embed.weight':std=.10
                elif name=='out_proj.weight':std=.08
                elif 'leaf_' in name or 'end_bank' in name:std=(p.shape[-1]**-.5)*(.4 if '.up' in name else 1.)
                else:std=p.shape[-1]**-.5*(.35 if name.endswith(('.o.weight','.mlp.down.weight')) else 1.)
                p.normal_(0,std,generator=gen)
    def capacity(self):
        total=sum(p.numel() for p in self.parameters())
        leaf=sum(p.numel() for n,p in self.named_parameters() if 'leaf_' in n or 'end_bank' in n)
        return dict(total=total,active=total-3*leaf//4,all_leaf_weights=leaf,
                    selected_leaf=leaf//4,router_calibration=sum(p.numel() for n,p in self.named_parameters() if n.startswith('route_')))
    def prefix(self,ids,lengths,retain=False,reads=None):
        x=self.in_proj(self.embed(ids))
        pos=torch.arange(ids.shape[1],device=ids.device)
        records={}
        for i,layer in enumerate(self.layers[:6]):
            before=x
            x,k,v=layer(x,self.rope,pos)
            if retain:records[i]=(k,v)
            if reads is not None:reads[i]={"common":layer.last_read(before,lengths,k,self.rope)}
        query=x[torch.arange(len(ids),device=ids.device),lengths-1]
        return x,query,k,v,records
    def classify_route(self,feat,family,override,step,steps,generator):
        logits=self.route_out(self.route_in(feat).tanh()).float()
        a=min(1.,max(0.,(step-1)/max(1,.8*steps)))
        tau=2.0*(.15/2.)**a
        prob=(logits/tau).softmax(-1)
        amp=feat.new_ones(len(feat)).float()
        if self.arm in ('G3','G4','G4free'):idx=family
        elif self.arm=='G5cluster':
            if override is not None:
                idx=override
            elif bool(self.centers_ready):
                idx=(F.normalize(feat.float()-self.cluster_mean,dim=-1)@self.centers.T).argmax(-1)
            else:idx=torch.zeros_like(family)
        elif self.arm=='G5gate':
            if self.training and a<1:
                u=torch.rand(prob.shape,device=prob.device,generator=generator).clamp_(1e-7,1-1e-7)
                idx=((logits/tau)-( -u.log()).log()).argmax(-1)
            else:idx=prob.argmax(-1)
            chosen=prob.gather(1,idx[:,None])[:,0]
            # One active expert throughout. Continuous selected weight -> hard unit weight.
            amp=(1-a)*chosen+a*(1+chosen-chosen.detach())
        elif self.arm in CONTROL_SOURCE:
            if override is None:raise ValueError('Load-matched control needs replayed assignments')
            idx=override
        else:idx=torch.zeros_like(family)
        if idx is None:raise ValueError('Oracle family required')
        return idx,amp,prob,logits
    def forward(self,ids,lengths,family,step,steps,override=None,generator=None,inspect=False):
        reads={}
        x,feat,k,v,caches=self.prefix(ids,lengths,inspect,reads if inspect else None)
        route,amp,probs,logits=self.classify_route(feat,family,override,step,steps,generator)
        mask=(torch.arange(ids.shape[1],device=ids.device)[None,:]<lengths[:,None])[:,None,None]
        if self.arm=='G1':
            pos=torch.arange(ids.shape[1],device=ids.device)
            for i,layer in enumerate(self.layers[6:],6):
                before=x
                x,kk,vv=layer(x,self.rope,pos)
                if inspect:
                    caches[i]=(kk,vv)
                    reads[i]={"common":layer.last_read(before,lengths,kk,self.rope)}
            dec=x[torch.arange(len(ids),device=ids.device),lengths-1]
        else:
            dec=feat
            for i,layer in enumerate(self.layers[6:],6):
                view={} if inspect else None
                dec=layer(dec,k,v,mask,self.rope,lengths-1,route,amp,view)
                if inspect:reads[i]=view
        if self.arm=='G3':dec=dec+self.end_bank(self.final_norm(dec),route)
        # This head-group gain is present and receives answer gradients in all models.
        gain=(1.+.2*logits.tanh()).to(dec.dtype)
        dec=(self.final_norm(dec).reshape(len(dec),4,-1)*gain[:,:,None]).flatten(1)
        out=self.out_proj(dec)
        return out,route,probs,feat,caches,reads
    def project(self,feat):
        # Full vocabulary projection in FP32, followed by candidate gathering for evaluation.
        with torch.autocast(feat.device.type,enabled=False):
            return F.linear(feat.float(),self.embed.weight.float())
    def overlap_loss(self,routes):
        if self.arm not in QO_ARMS:return self.embed.weight.new_zeros(())
        with torch.autocast(routes.device.type,enabled=False):
            matrices=torch.stack([w for block in self.layers[6:] for w in (block.leaf_q.down.transpose(1,2),block.leaf_o.up)])
            basis=torch.linalg.qr(matrices.float(),mode='reduced').Q
            overlap=(basis[:,:,None].transpose(-1,-2)@basis.detach()[:,None]).square().sum((-1,-2))/RANK
            mask=(1-torch.eye(4,device=routes.device))
            # Only selected leaves receive per-example orthogonality gradients.
            per_leaf=(overlap*mask).sum(-1).mean(0)/3
            return per_leaf[routes].mean()
