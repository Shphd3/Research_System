"""Predict when an existing public prediction needs a change.
The optional skip-training signal comes solely from a current model and next token.
"""
import torch
from torch import nn
from separate import Separate


def settings(arm):
    parts=arm.split('_')
    return (next((int(k[4:])/100 for k in parts if k.startswith('keep')),0.),
            next((int(k[4:])/100 for k in parts if k.startswith('temp')),0.),
            'soft' in parts,'hint' in parts)


class Switch(Separate):
    def __init__(self,arm,**kw):
        super().__init__(arm,**kw)
        self.keep,self.temperature,self.soft,self.hint=settings(arm)
        # A zero added logit preserves the selector initialization.
        if self.hint:
            self.skip_head=nn.Linear(self.dim,1)
            nn.init.zeros_(self.skip_head.weight)
            nn.init.zeros_(self.skip_head.bias)

    def route(self,x,h,disable=(),raw=None,flow=None):
        g=super().route(x,h,disable,raw,flow)
        if self.hint and 'hint' not in disable:
            bias=self.skip_head(h.detach()).float()
            s=torch.cat((g[...,:1]*bias.clamp(-16,16).exp(),g[...,1:]),-1)
            g=s/s.sum(-1,keepdim=True)
        return g

    def correct(self,raw,h,weights):
        y=super().correct(raw,h,weights)
        if self.temperature:
            # A pure no-change path can sharpen, never change the argmax.
            skip=(1.-weights.sum(-1,keepdim=True)).clamp(0.,1.)
            y=y+self.temperature*skip*raw.detach()
        return y

    def components(self,x,y):
        h,trace=self.encode_flow(x)
        initial=self.lm_head(h).float()
        g=self.route(x,h,(),initial,trace)
        revised=self.correct(initial,h,g[...,1:])
        def nll(z):return -z.log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
        final,public=nll(revised),nll(initial)
        if not self.keep:return final,public
        good=public.detach().neg().exp() if self.soft else (initial.detach().argmax(-1)==y).float()
        yes=g[...,0].clamp_min(1.e-35)
        no=g[...,1:].sum(-1).clamp_min(1.e-35)
        loss=-good*yes.log()-(1.-good)*no.log()
        return final,public,loss

