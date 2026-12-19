"""Can the same language model learn a reusable edit and address prior occurrences?
The language path and conditional editor have separate gradients and separate clipping.
There is one hidden-to-vocabulary projection, plus two lower rank products in the editor.
"""
import torch
from torch import nn
from expert import Predictor

class Edit(nn.Module):
    def __init__(self,dim,vocab,n,k,gate,cap):
        super().__init__()
        self.n=n;self.k=k;self.mode=gate;self.cap=cap
        self.selector=nn.Embedding(vocab,n+1)
        nn.init.normal_(self.selector.weight,std=.025)
        self.left=nn.Parameter(torch.randn(vocab,k)*.08)
        self.right=nn.Parameter(torch.randn(n,k,vocab)*.08)
        if gate=='learn':
            self.fraction=nn.Linear(dim,1)
            nn.init.zeros_(self.fraction.weight)
            nn.init.constant_(self.fraction.bias,-1.)
        assert gate in ('learn','always','prob')
    def route(self,x,trace,h,lp,disable=()):
        s=16.*self.selector(x)
        t=x.shape[1]
        weight=trace[:t,:t]
        if 'coverage' in disable:weight=torch.zeros_like(weight).masked_fill(torch.ones_like(weight,dtype=torch.bool).triu(1),-torch.inf)
        odds=torch.logsumexp(s[:,None]+weight[None,:,:,None],dim=2)
        gate=odds.softmax(-1)
        if 'uniform' in disable:
            gate=torch.cat((gate[...,:1],gate[...,1:].mean(-1,keepdim=True).expand_as(gate[...,1:])),-1)
        if 'rotate' in disable:gate=torch.cat((gate[...,:1],gate[...,1:].roll(1,-1)),-1)
        if 'hard_top' in disable:gate=torch.nn.functional.one_hot(gate.argmax(-1),gate.shape[-1]).float()
        if self.mode=='learn':amount=self.fraction(h.detach()).float().sigmoid()
        elif self.mode=='prob':amount=lp.detach().amax(-1,keepdim=True).exp()
        else:amount=torch.ones_like(gate[...,:1])
        return gate,amount
    def revise(self,logits,lp,g,amount):
        with torch.autocast(device_type=logits.device.type,enabled=False):
            q=lp.detach().exp()@self.left
            w=(q[...,None,:]*g[...,1:,None]).flatten(-2)
            delta=16.*(w@self.right.flatten(0,1))
            return logits.detach()+amount*(delta+self.cap*g[...,:1]*logits.detach())

class Hybrid(Predictor):
    """hybrid_E_K_p60_learn_gridpast1. E=0 is an exactly matched no-editor control."""
    def __init__(self,arm,**kw):
        _,n,k,space,mask,sub=arm.split('_')
        super().__init__(sub,**kw)
        self.arm=arm
        assert sub in ('gridpast1','dense','one')
        n=int(n);k=int(k)
        self.editors=n
        self.space=space
        self.limited=space!='p0'
        t=self.span
        idx=torch.arange(t)
        if space.startswith('p'):
            frac=int(space[1:])
            assert 0<=frac<100
            first=(idx*frac)//100
        else:
            assert space=='w4'
            first=(idx-4).clamp_min(0)
        self.register_buffer('span_at',idx-first,persistent=False)
        if n:
            self.editor=Edit(self.dim,self.vocab,n,k,mask,.5)
            ok=(idx[None,:]<=idx[:,None])&(idx[None,:]>=first[:,None])
            a=ok.float()/ok.sum(-1,keepdim=True)
            residual=.5*(torch.eye(t)+a)
            # Matrix powers are data-independent. All positions can still supply gate evidence.
            flow=torch.linalg.matrix_power(residual,self.layers)
            w=-16.*torch.log1p(flow*(idx+1)[:,None])
            w=w.masked_fill(idx[None,:]>idx[:,None],-torch.inf)
            self.register_buffer('coverage',w,persistent=False)
    def encode(self,x):
        if self.limited:
            width=self.span_at[:x.shape[1],None]
            for b in self.blocks:b.attn.lookback=width
        return super().encode(x)
    def paths(self,x,disable=()):
        h=self.encode(x)
        raw=self.lm_head(h).float()
        lp=raw.log_softmax(-1)
        common=(lp,None,None)
        if self.parts and 'memory' not in disable:
            common=(lp,*self.address(h,x,lp,disable))
        if not self.editors or 'edit' in disable:return common,common,None
        g,r=self.editor.route(x,self.coverage,h,lp,disable)
        adjusted=self.editor.revise(raw,lp,g,r)
        result=(adjusted.log_softmax(-1), *(a.detach() if a is not None else None for a in common[1:]))
        return common,result,(g,r)
    def predict(self,x,disable=()):return self.paths(x,disable)[1]
    def components(self,x,y):
        assert self.editors
        common,result,_=self.paths(x)
        return -self.target(result,x,y),-self.target(common,x,y)

