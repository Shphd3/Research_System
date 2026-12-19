"""Factor the selected experts into content and condition inside the U-Net.

All baseline parameters, including the router and shared stack, are drawn
before resizing the expert channels. Each of three matrices gets about 2/3
of the width of an ordinary two-matrix expert. The same gate operation and
initial point are used when changing where the conditioning comes from.
"""
import math
import torch
from torch import nn
from cross import Cross
from pyramid import _rms_norm_no_param as rms
from channel import transform

class Conditional(Cross):
    def __init__(self,*args,channels,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.site=='after' and self.cue is None and self.use=='read'
        h=round(self.hidden*2/3)
        self.channel_width=h
        self.hidden_before=self.hidden
        self.hidden=h
        self.channels=channels.copy()
        self.from_channel=self.channels.pop("from")
        assert len(self.from_channel)==2 and all(r in 'rxcmlf' for r in self.from_channel)
        assert not (self.channels.keys()-{'mode','k','gain'})
        assert h>1 and self.channels.get('k',0)<=h
        a=self.expert_w1.detach()[:,:,:h].clone(memory_format=torch.contiguous_format)
        w=self.expert_w2.detach()[:,:h].clone(memory_format=torch.contiguous_format)
        self.expert_w1=nn.Parameter(a)
        self.expert_w2=nn.Parameter(w*math.sqrt(self.hidden_before/h))
        self.expert_wg=nn.Parameter(torch.empty_like(a).uniform_(-1/math.sqrt(self.dim),1/math.sqrt(self.dim)))

    def groups(self):
        g=super().groups()
        g['experts'].append(self.expert_wg)
        return g

    def channel_moe(self,X,C,R,F,M,L,override):
        def select(letter):
            if letter=='r':return R
            if letter=='x':return X
            if letter=='c':return self.dec_moe_norm(C)
            if letter=='m':return self.dec_moe_norm(M)
            if letter=='l':return self.dec_moe_norm(L)
            return self.dec_moe_norm(F)
        prior=self._compute_inside_router(X,C)
        g=prior[0] if override is None else override.to(dtype=prior[0].dtype)
        a,b=map(select,self.from_channel)
        y=transform(a,b,self.expert_w1,self.expert_wg,self.expert_w2,g,**self.channels)
        return (y,g,*prior[1:])

