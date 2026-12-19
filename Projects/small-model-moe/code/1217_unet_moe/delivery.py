"""Two possible causal uses of one joint input. Neither pair IDs nor
prefix labels are accessible. The terminal objective can move either arm.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Delivery(nn.Module):
    def __init__(self, dim, *, feature, rank, route='both', gain=1., bridge=0., gate=True,
                 nonlinear='linear', loss_only=None):
        super().__init__()
        from pair_residual import PairResidual
        self.feature=PairResidual(dim,**feature)
        width=feature['width']
        self.route=route
        self.gain=float(gain)
        self.bridge=float(bridge)
        self.gate=gate
        self.nonlinear=nonlinear
        assert loss_only is None and route in ('both','current','previous','tie','select','choose')
        assert nonlinear in ('linear','gelu','relu','top')
        assert width%dim==0 and rank>=4 and self.gain>0
        self.down=nn.Linear(width,rank,bias=False)
        self.scale=math.sqrt(width/rank)
        self.up=nn.Linear(rank,dim if route=='choose' else 2*dim,bias=False)
        nn.init.zeros_(self.up.weight)
        if self.route in ('select','choose'):
            self.choose=nn.Linear(rank,2,bias=False)
            nn.init.zeros_(self.choose.weight)
        self.mask=None

    def edits(self,token):
        # No downweight by age, no privileged coordinate of the sequence.
        if self.feature.power==1.0:
            # P is fixed. Fold into the small trainable down projection. The
            # result also supports inference without keeping a W x W projector.
            phi=self.feature.features(token.detach())
            with torch.autocast(device_type=token.device.type,enabled=False):
                down=self.down.weight@self.feature.P.to(self.down.weight).T
            z=F.linear(phi.to(token.dtype),down)*self.scale
        else:
            feature=self.feature(token.detach())
            z=self.down(feature)*self.scale
        if self.nonlinear=='gelu':z=F.gelu(z)*2.
        if self.nonlinear=='relu':z=F.relu(z)*math.sqrt(2.)
        if self.nonlinear=='top':
            v,ix=z.abs().topk(z.size(-1)//4,dim=-1,sorted=False)
            z=z*torch.zeros_like(z).scatter(-1,ix,1.)*2.
        update=self.up(z).to(token.dtype)*self.gain
        if self.route=='choose':
            a=b=update
        else:a,b=update.chunk(2,dim=-1)
        if self.route in ('select','choose'):
            g=self.choose(z).float().softmax(-1).to(token.dtype)
            a,b=2*a*g[...,:1],2*b*g[...,1:]
        elif self.route!='both':
            # Fixed-location controls retain the whole matrix and all gradients.
            same=(a+b)*(2**-.5)
            if self.route=='current':a,b=same,torch.zeros_like(same)
            if self.route=='previous':a,b=torch.zeros_like(same),same
            if self.route=='tie':a,b=same, same
        if self.mask=='current':a=a*0
        if self.mask=='previous':b=b*0
        if self.mask=='both':a,b=a*0,b*0
        return a,b

    def forward(self,token):
        a,b=self.edits(token)
        # Both are produced at t. a may be read immediately at t, b revises
        # t-1 for queries at t and later. Only delayed SDPA receives 'older'.
        now=token+a
        older=now+F.pad(b[:,1:],(0,0,0,1))
        return now,older,a+b

