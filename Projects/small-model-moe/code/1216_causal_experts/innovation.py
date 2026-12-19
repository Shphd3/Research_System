"""A causal scalar reliability ratio for writing matched predictive residuals.

Only the amount of positive information (observed surprisal minus entropy)
and the value to write change. The four readers, addresses and objective are untouched.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from operator_memory import OperatorMemory

def parse_innovation(arm):
    prefix,gate,content,init,e,k,sub=arm.split('_')
    if prefix!='innov' or gate not in ('sig','exp','positive','quadratic','lift','rare','inverse'):
        raise ValueError(arm)
    if content not in ('err','event','adaptive','free') or init not in ('0','10','20','40','80'):
        raise ValueError(arm)
    return gate,content,int(init)/100,e,k,sub

class Innovation(OperatorMemory):
    def __init__(self,arm,**kw):
        gate,content,initial,e,k,sub=parse_innovation(arm)
        super().__init__(f'operator_gated_both_unit_{e}_{k}_{sub}',**kw)
        self.arm=arm
        self.innovation_gate=gate
        self.innovation_content=content
        with torch.no_grad(): self.query_write_a.fill_(initial)
        if content=='free': self.expect=nn.Parameter(torch.ones(()))

    def innovation(self,weight,vec,obs,gamma,excess,disable):
        if 'plainwrite' in disable or vec.shape[1]<=1:return weight,vec
        # Keep the first token's exact historical convention. gamma and excess are detached.
        e=excess[:,1:].float()
        if self.innovation_gate!='sig' and 'nosig' not in disable:
            a=self.query_write_a.float()
            b=self.query_write_b.float()
            if self.innovation_gate=='exp': # log-linear, cap influence of one word
                scalar=(2*(a*e+b)).clamp(-5,5).exp()
            elif self.innovation_gate=='positive':
                scalar=(2*(a*e.relu()+b)).clamp(-5,5).exp()
            elif self.innovation_gate=='quadratic':
                scalar=F.relu(1+a*e+b).square().clamp_max(80.)
            elif self.innovation_gate=='lift':
                scalar=2.*(4.*(a*e+b)).sigmoid()*(1+e.relu())
            elif self.innovation_gate=='rare':
                scalar=2.*(4.*(a*e+b)).sigmoid()*(1+e.relu().square()).clamp_max(80.)
            elif self.innovation_gate=='inverse':
                scalar=2.*(4.*(a*e+b)).sigmoid()*(1+(-e).relu())
            else:raise AssertionError
            weight=torch.cat([gamma[:,:1],gamma[:,1:]*scalar],1)
        if self.innovation_content!='err' and 'noerror' not in disable and 'residual' not in disable:
            if self.innovation_content=='event':
                vec=obs
            elif self.innovation_content=='adaptive':
                # Shrink the predicted part of implausible observations.
                blend=-torch.expm1(-e.relu())
                vec=torch.cat([vec[:,:1],vec[:,1:]+blend[...,None]*(obs[:,1:]-vec[:,1:])],1)
            else:
                vec=obs-self.expect.float()*(obs-vec)
        return weight,vec

