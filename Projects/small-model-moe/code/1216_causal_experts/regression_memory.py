"""Context-dependent prediction corrections from centered prefix statistics.

Unlike an exact ridge predictor, each coordinate has a distinct learned
transformation and we preserve the original norm of the relative read weights.
We precondition the query, without optimizing the model at inference time.
"""
import torch
from associative import Associative
from online_regression import prefix_fit


def spec(name):
    prefix, mode, act, lift, reg, write, key, e, k, base=name.split('_')
    if prefix!='fitmem' or mode not in ('joint','diag','reverse','plain','misaligned'):
        raise ValueError(name)
    if act not in ('soft','tanh','rms','sparse') or lift not in ('delta','keep','direct','fixed'):
        raise ValueError(name)
    if reg not in ('10','100','1000'):raise ValueError(name)
    return mode,act,lift,int(reg)/100,f'assoc_{write}_{key}_center_{e}_{k}_{base}'


def contrast(x):
    return x-x.mean(-1,keepdim=True)


def norm(x):
    return x.float().square().sum(-1,keepdim=True).clamp_min(1.e-10).sqrt()


class RegressionMemory(Associative):
    def __init__(self,arm,**kw):
        mode,act,lift,reg,parent=spec(arm)
        super().__init__(parent,**kw)
        self.arm=arm
        self.fit_kind=mode
        self.fit_activation=act
        self.fit_base=lift
        self.fit_penalty=reg

    def context_features(self,k,q):
        e=self.assoc_experts
        if self.fit_activation=='soft':
            return e*k.softmax(-1), q.softmax(-1)
        def encode(x):
            if self.fit_activation=='tanh':
                return contrast(torch.tanh(x))
            if self.fit_activation=='rms':
                z=contrast(x)
                return z*torch.rsqrt(.25+z.square().mean(-1,keepdim=True))
            # Top half by value in each row, with a background component.
            vals,ix=x.topk(e//2,dim=-1)
            return e*torch.zeros_like(x).scatter(-1,ix,vals.softmax(-1))-1.
        return 1.+encode(k),(1.+encode(q))/e

    def context_fit(self,k,q,D,disable):
        ke=contrast(k)
        qe=contrast(q)
        mode='plain' if 'nofit' in disable else self.fit_kind
        C,r=prefix_fit(ke,qe,D,mode=mode,ridge=self.fit_penalty,steps=5)
        # If every query coefficient is equal, a pure contrast must read
        # nothing. Do not amplify its roundoff or the arbitrary joint scale.
        x=contrast(r)
        if self.fit_base=='fixed':
            x=x/norm(x)
        else:
            x=x*(norm(qe)/norm(x))
        if self.fit_base=='keep':
            x=x+1./self.assoc_experts
        elif self.fit_base=='direct':
            x=qe
        return C,x

