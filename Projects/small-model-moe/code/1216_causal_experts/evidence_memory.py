"""Update a distribution over functions using the newly observed prediction error.

Only the prefix and the vocabulary model already used for the write are
needed. The previous read scores form a prior over slot indices. Evidence
is computed in the same learned basis as the stored innovations. There is
no evaluation label or per-example state carried from another document.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from associative import Associative
from evidence_router import feature_residual, evidence_keys


class EvidenceMemory(Associative):
    def __init__(self,arm,**kwargs):
        # evidence_{assignment}_{features}_{source}_{width}_{k}_{gain}_{blend}_assoc_...
        tag,rule,mode,source,width,active,gain,blend,base=arm.split('_',8)
        if tag!='evidence' or not base.startswith('assoc_select_both_'):
            raise ValueError(arm)
        if rule not in ('posterior','residual','stop','prior','only','parent'):
            raise ValueError(arm)
        if mode not in ('signed','dense','positive','fixed','direct'):
            raise ValueError(arm)
        if source not in ('err','obs','pred','weighted'):
            raise ValueError(arm)
        if width not in ('128','256','512','1024') or active not in ('8','16','32','64','128'):
            raise ValueError(arm)
        if gain not in ('25','50','100','200') or blend not in ('25','50','75','100'):
            raise ValueError(arm)
        super().__init__(base,**kwargs)
        self.arm,self.base_arm=arm,base
        self.evidence_rule,self.feature_mode,self.evidence_source=rule,mode,source
        H,self.active=int(width),int(active)
        self.evidence_gain=int(gain)/100.
        self.blend=int(blend)/100.
        if mode=='direct':
            if H!=self.assoc_dim:raise ValueError(arm)
        else:
            self.evidence_basis=nn.Parameter(torch.randn(H,self.assoc_dim)/math.sqrt(self.assoc_dim),
                                             requires_grad=mode!='fixed')
        self.evidence_proj=nn.Parameter(torch.randn(self.assoc_experts,H)/math.sqrt(H))

    def evidence_writes(self,obs,err,D,original,query_scores,disable):
        # Unweighted prediction error. err0 is the first observation by convention.
        src=self.evidence_source
        if 'observed' in disable:src='obs'
        vals=dict(err=err,obs=obs,pred=obs-err,weighted=D)[src]
        x=vals.float()*25.  # U is initialized at standard deviation .04
        mode=self.feature_mode
        if mode=='direct':
            f=x
        else:
            f=feature_residual(x,self.evidence_basis,self.active,mode)
            # Match the per-token L2 scale of a dense code for the same error.
            # The linear/dense controls start at the same RMS in expectation.
            if mode!='dense':
                f=f*((x.square().mean(-1,True)+1.e-8)/(f.square().mean(-1,True)+1.e-8)).sqrt()
        e=F.linear(f.to(self.evidence_proj.dtype),self.evidence_proj).float()
        kind=self.evidence_rule
        rule='posterior' if kind=='parent' else kind
        if 'noevidence' in disable:
            e=e*0.
        if 'rollevidence' in disable:
            e=e.roll(1,-1)
        if 'oppose' in disable:
            e=-e
        if 'swapprior' in disable:
            query_scores=query_scores.roll(1,0)
        if 'uniformprior' in disable:
            query_scores=query_scores*0.
        k,prior,post=evidence_keys(query_scores,e,rule,self.evidence_gain)
        alpha=0. if (kind=='parent' or 'evidence' in disable) else self.blend
        key=(1.-alpha)*original+alpha*k
        return key,dict(prior=prior,post=post,features=f,logits=e,raw_keys=original)

