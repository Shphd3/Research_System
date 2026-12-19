"""Trainable routing controls. Keys, equality, causal feedback and position distribution are unchanged."""
import torch
from torch import nn
from expert import Predictor

class Restricted(Predictor):
    def __init__(self,arm,**kw):
        mode,base=arm.split('_',1)
        super().__init__(base,**kw)
        assert mode in ('const','length') and base=='gridpast1'
        self.arm=arm
        self.static_mode=mode
        # Keep the original initial value of the prior log-odds and suppress all context terms.
        self.prior=nn.Parameter(torch.full((1 if mode=='const' else self.span,),-2.))
        self.route_head.requires_grad_(False)
        self.trust.requires_grad_(False)
        self.reliability.requires_grad_(False)
    def address(self,h,x,base,disable=()):
        _,a=super().address(h,x,base,disable)
        b,t=x.shape
        pri=self.prior[:t].view(1,-1,1).expand(b,t,1)
        return torch.cat((torch.zeros_like(pri),pri),-1).softmax(-1),a
