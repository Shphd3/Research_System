"""Conventional final-layer FFN baselines. Top-2 is simulated with dense training compute."""
import torch
from torch import nn
import torch.nn.functional as F
from expert import Predictor

class Standard(Predictor):
    def __init__(self,arm,**kw):
        super().__init__('dense',**kw)
        self.arm=arm
        s=arm.split('_')
        E=int(s[1]);self.n=E
        self.k=2 if 'top2' in s else E
        assert self.k<=E
        self.r=int(s[2]) if len(s)>2 and s[2].isdigit() else (172//E if self.dim==128 else 160//E)
        if E>1:self.selector=nn.Linear(self.dim,E)
        self.up=nn.Linear(self.dim,E*self.r,bias=False)
        self.down=nn.Parameter(torch.randn(E,self.r,self.dim)*.03)
    def route(self,h,disable=()):
        if self.n==1:return h.new_ones((*h.shape[:2],1))
        l=self.selector(h).float()
        if self.k<self.n:
            idx=torch.topk(l,self.k,-1).indices
            l=torch.full_like(l,-torch.inf).scatter(-1,idx,l.gather(-1,idx))
        gate=l.softmax(-1)
        if 'uniform' in disable:gate=torch.full_like(gate,1./self.n)
        if 'rotate' in disable:gate=gate.roll(1,-1)
        return gate
    def predict(self,x,disable=()):
        h=self.encode(x)
        if 'memory' not in disable:
            g=self.route(h,disable)
            z=F.silu(self.up(h)).unflatten(-1,(self.n,self.r))
            h=h+torch.einsum('bter,erd->btd',g[...,None]*z,self.down)
        return self.lm_head(h).float().log_softmax(-1),None,None
