"""Factor long-range changes to the parametric prediction and causal position reuse."""
import torch
from torch import nn
from torch.nn import functional as F
from expert import Predictor

class Joint(Predictor):
    def __init__(self,arm,**kwargs):
        # join_4_pool_full_past1, etc.
        _,n,mode,context,position=arm.split('_')
        super().__init__(position,**kwargs)
        self.kind='vector'
        self.arm=arm
        self.mode=mode
        self.n=int(n)
        self.short=context=='short'
        if self.short:
            for block in self.blocks:block.attn.lookback=4
        assert mode in ('token','pool','mix','lag','flat','pastflat')
        r={1:160,4:64,8:36}[self.n]
        if mode!='token':self.context_gate=nn.Linear(self.dim,self.n+1,bias=False)
        if mode in ('token','mix'):self.token_gate=nn.Linear(self.dim,self.n+1,bias=False)
        self.down=nn.Linear(self.dim,r,bias=False)
        self.changes=nn.Parameter(torch.randn(self.n,r,self.dim)*.03)

    def route(self,x,h,disable=()):
        logits=h.new_zeros(*h.shape[:2],self.n+1).float()
        if self.mode!='token' and 'context' not in disable:
            k=self.context_gate(F.layer_norm(self.tok_emb(x),(self.dim,))).float()
            lengths=torch.arange(1,x.shape[1]+1,device=x.device).float()
            logits=logits+torch.logcumsumexp(k,1)-lengths.log()[None,:,None]
        if self.mode in ('lag','pastflat'):
            logits=torch.cat((torch.zeros_like(logits[:,:9]),logits[:,:-9]),dim=1)
        if self.mode in ('token','mix') and 'token' not in disable:
            logits=logits+self.token_gate(h).float()
        g=logits.softmax(-1)
        if 'rotate' in disable:g=torch.cat([g[...,:1],g[...,1:].roll(1,-1)],-1)
        if 'uniform' in disable:g=torch.cat([g[...,:1],g[...,1:].mean(-1,keepdim=True).expand_as(g[...,1:])],-1)
        return g

    def predict(self,x,disable=()):
        h=self.encode(x)
        out=h
        if 'vector' not in disable:
            g=self.route(x,h,disable)
            changes=torch.einsum('btr,erd->bted',self.down(h),self.changes)
            w=g[...,1:,None]
            if self.mode in ('flat','pastflat'):w=w-1./(self.n+1)
            out=h+(changes*w).sum(-2)
        base=self.lm_head(out).float().log_softmax(-1)
        if 'memory' in disable:return base,None,None
        return (base,*self.address(h,x,base,disable))
