"""A public prediction and its optional conditional correction, with disjoint gradients."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from expert import Predictor

class Separate(Predictor):
    def __init__(self,arm,**kw):
        super().__init__('dense',**kw)
        self.arm=arm
        opts=arm.split('_')
        self.parts=E=int(opts[1]);self.kind=opts[2]
        self.use_short='full' not in opts
        self.auxiliary=True
        if self.use_short:
            for block in self.blocks:block.attn.lookback=4
        self.selector=nn.Embedding(self.vocab,E+1)
        nn.init.normal_(self.selector.weight,std=.025)
        self.scale=16.
        self.lag=next((int(x[3:]) for x in opts if x.startswith('lag')),0)
        self.fixed=next((int(x[4:]) for x in opts if x.startswith('null')),None)
        if 'learn' in opts:self.distance=nn.Parameter(torch.zeros(self.span))
        self.avoid=next((float(x[5:]) for x in opts if x.startswith('avoid')),0.)
        self.geometry='geo' in opts
        self.salience=next((float(x[4:]) for x in opts if x.startswith('info')),0.)
        self.stable=2 if 'twice' in opts else int('stable' in opts)
        self.positive='slope' in opts
        if self.positive or 'free' in opts:self.trend=nn.Parameter(torch.zeros(()))
        self.early='early' in opts
        self.hard='hard' in opts
        self.linear='linear' in opts
        if self.linear:self.selector=nn.Linear(self.dim,E+1)
        K=next((int(x[1:]) for x in opts if x.startswith('k') and x[1:].isdigit()),32)
        if self.kind=='map':
            assert self.vocab<=1024
            self.table=nn.Parameter(torch.randn(self.vocab,E,self.vocab)*.01)
        elif self.kind=='fact':
            self.left=nn.Parameter(torch.randn(self.vocab,K)*.08)
            self.right=nn.Parameter(torch.randn(E,K,self.vocab)*.08)
        elif self.kind=='shared':
            self.left=nn.Parameter(torch.randn(self.vocab,K)*.08)
            self.interaction=nn.Parameter(torch.randn(E,K)*.5)
            self.right=nn.Parameter(torch.randn(K,self.vocab)*.08)
        elif self.kind=='vec':
            self.proj=nn.Linear(self.dim,K,bias=False)
            self.changes=nn.Parameter(torch.randn(E,K,self.dim)*.03)
        else:raise ValueError(arm)

    def encode_flow(self,x):
        if not self.avoid:return self.encode(x),None
        from model import _apply_rope
        trace=[]
        def record(_,args,z):trace.append(z.detach())
        hooks=[b.attn.qkv.register_forward_hook(record) for b in self.blocks] if not self.geometry else []
        try:h=self.encode(x)
        finally:
            for hook in hooks:hook.remove()
        B,T=x.shape
        with torch.no_grad(),torch.autocast(device_type=x.device.type,enabled=False):
            ident=torch.eye(T,device=x.device)
            flow=ident[None]
            dist=torch.arange(T,device=x.device)
            lag=dist[:,None]-dist[None,:]
            for idx,layer in enumerate(self.blocks):
                a=layer.attn
                if self.geometry:
                    score=flow.new_zeros(1,1,T,T)
                else:
                    q,k,_=trace[idx].reshape(B,T,3,a.heads,a.head_dim).transpose(1,3).unbind(2)
                    co=self.rope_cos[:,:,:T].to(q.dtype)
                    si=self.rope_sin[:,:,:T].to(q.dtype)
                    q,k=[_apply_rope(z,co,si).float() for z in (q,k)]
                    score=q@k.transpose(-1,-2)/math.sqrt(a.head_dim)
                valid=(lag>=0)&(lag<=getattr(a,'lookback',T))
                prob=score.masked_fill(~valid,-torch.inf).softmax(-1).mean(1)
                flow=((ident[None]+prob)*.5)@flow
        return h,flow

    def route(self,x,h,disable=(),raw=None,flow=None):
        evidence=(self.selector(F.layer_norm(self.tok_emb(x).detach(),(self.dim,))).float()
                  if self.linear else self.scale*self.selector(x))
        if self.early:evidence=evidence-.5*torch.arange(x.shape[1],device=x.device)[None,:,None]
        if hasattr(self,'trend') and 'trend' not in disable:
            a=F.softplus(self.trend) if self.positive else self.trend
            evidence=evidence-a*torch.arange(x.shape[1],device=x.device)[None,:,None]
        if self.salience and 'surprise' not in disable:
            with torch.no_grad():
                if raw is None:raw=self.lm_head(h).float()
                nll=-raw.detach()[:,:-1].log_softmax(-1).gather(-1,x[:,1:,None]).squeeze(-1)
                info=F.pad(nll.clamp(0.,12.),(1,0))
                if 'reverse' in disable:info=-info
            evidence=evidence+self.salience*info[...,None]
        if self.avoid and 'coverage' not in disable:
            if flow is None:flow=self.encode_flow(x)[1]
            n=torch.arange(1,1+x.shape[1],device=x.device)[None,:,None]
            score=-self.avoid*torch.log1p(flow*n)
            time=score.masked_fill(torch.ones_like(score,dtype=torch.bool).triu(1),-torch.inf)
            agg=torch.logsumexp(evidence[:,None]+time[:,:,:,None],dim=2)
            norm=time.logsumexp(2,keepdim=True)
        elif hasattr(self,'distance'):
            # Learned log-space weighting of all relative distances. No known boundary.
            step=torch.arange(x.shape[1],device=x.device)
            lag=step[:,None]-step[None,:]
            time=(self.scale*self.distance[lag.clamp_min(0)]).masked_fill(lag<0,-torch.inf)
            agg=torch.logsumexp(evidence[:,None]+time[None,:,:,None],dim=2)
            norm=time.logsumexp(1)[None,:,None].expand(len(x),-1,-1)
        else:
            agg=torch.logcumsumexp(evidence,1)
            norm=torch.arange(1,1+x.shape[1],device=x.device).float().log()[None,:,None].expand(len(x),-1,-1)
        if self.fixed is not None:
            agg=torch.cat((norm+math.log(self.fixed*self.parts),agg[...,1:]),-1)
        for _ in range(self.stable):
            agg=agg.cumsum(1)/torch.arange(1,1+x.shape[1],device=x.device)[None,:,None]
        g=agg.softmax(-1)
        if self.lag:
            lead=torch.zeros_like(g[:,:self.lag])
            lead[...,0]=1
            g=torch.cat((lead,g[:,:-self.lag]),dim=1)
        if 'uniform' in disable:g=torch.cat((g[...,:1],g[...,1:].mean(-1,keepdim=True).expand_as(g[...,1:])),dim=-1)
        if 'rotate' in disable:g=torch.cat((g[...,:1],g[...,1:].roll(1,-1)),dim=-1)
        if 'hard_top' in disable:g=F.one_hot(g.argmax(-1),g.shape[-1]).float()
        return g

    def coefficients(self,gate):
        return gate[...,1:]

    def correct(self,raw,h,weights):
        with torch.autocast(device_type=h.device.type,enabled=False):
            if self.kind=='vec':
                delta=torch.einsum('...r,erd->...ed',self.proj(h.detach().float()),self.changes)
                z=(weights.unsqueeze(-1)*delta).sum(-2)
                return raw.detach()+F.linear(z,self.lm_head.weight.detach())
            if self.kind=='map':
                if self.hard:
                    mapped=self.table[raw.detach().argmax(-1)]
                else:
                    mapped=(raw.detach().softmax(-1) @ self.table.flatten(1)).unflatten(-1,(self.parts,self.vocab))
                return raw.detach()+self.scale*(mapped*weights[...,None]).sum(-2)
            if self.hard:
                u=self.left[raw.detach().argmax(-1)]
            else:u=raw.detach().softmax(-1)@self.left
            if self.kind=='shared':
                corr=(u*torch.tanh(weights@self.interaction))@self.right
            else:
                corr=(weights[...,None]*u[...,None,:]).flatten(-2)@self.right.flatten(0,1)
            return raw.detach()+self.scale*corr

    def outputs(self,x,disable=()):
        h,flow=self.encode_flow(x)
        raw=self.lm_head(h).float()
        if 'memory' in disable:return raw,raw
        g=self.route(x,h,disable,raw,flow)
        return raw,self.correct(raw,h,g[...,1:])

    def predict(self,x,disable=()):
        return self.outputs(x,disable)[1].log_softmax(-1),None,None

    def components(self,x,y):
        raw,corrected=self.outputs(x)
        def nll(z):
            return -z.log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
        return nll(corrected),nll(raw)
