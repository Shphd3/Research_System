"""Condition the expert scores on compressed candidate corrections from the observed prefix.

All updates use a one-token shift at training time. No posterior for the next token
is read here. Batched training computes all candidate outputs with an explicit mask.
"""
import math
import torch
from torch.nn import functional as F
from innovation import Innovation
from associative import Associative
from preview_route import OutputPreview
from queries import _LAG_WINDOW

def parse(arm):
    # preview_{op|doc}_{rule}_{mode}_{d}_{keep}_{scale*100}_{event|err|center|raw}_{E}_{K}_{sub}
    label,kind,rule,mode,d,k,s,content,e,r,sub=arm.split('_')
    if label!='preview' or kind not in ('op','doc'):raise ValueError(arm)
    for n in [d,k,s,e,r]:
        if not n.isdecimal() or str(int(n))!=n:raise ValueError(arm)
    if kind=='op':
        if content not in ('event','err'):raise ValueError(arm)
        base=f'innov_exp_{content}_0_{e}_{r}_{sub}'
    else:
        if content not in ('raw','center','tied') or rule!='soft':raise ValueError(arm)
        base=f'assoc_select_both_{content}_{e}_{r}_{sub}'
    kw=dict(width=int(r),experts=int(e),sample=int(d),keep=int(k),mode=mode,rule=rule,scale=int(s)/100.)
    return kind,base,kw


def cls_for(arm):
    return {'op':PreviewOperator,'doc':PreviewDocument}[parse(arm)[0]]


def install(m,arm,kw):
    m.arm=arm
    m.inspect=OutputPreview(hidden=m.dim,**kw)
    m.inspection=dict(kw)


def flags(disable):
    return set(disable)&{'preview','misroute','all'}


class PreviewOperator(Innovation):
    def __init__(self,arm,**kw):
        kind,base,cfg=parse(arm)
        if kind!='op':raise ValueError(arm)
        super().__init__(base,**kw)
        install(self,arm,cfg)

    def inspected_read(self,h,x,common,u,disable):
        c=torch.sigmoid(-self.salient_w(h)[...,:1].float()+math.log(self.salient_experts))
        residual=F.embedding(x,self.query_q).float()
        if x.size(1)>1:
            expected=(common[0][:,:-1].detach().exp().to(self.query_q.dtype)@self.query_q).float()
            residual=torch.cat([residual[:,:1],residual[:,1:]-expected],dim=1)
        buf=F.pad(residual,(0,0,_LAG_WINDOW-1,0))
        lag=(buf.unfold(1,_LAG_WINDOW,1)*self.query_k.float().flip(0)).sum(-1)
        raw=8.*lag+self.operator_both(h).float()
        q,_,_=self.inspect(h,u.unsqueeze(-2),self.operator_a,raw,disable=flags(disable))
        return torch.cat((1.-c,c*q),dim=-1)


class PreviewDocument(Associative):
    def __init__(self,arm,**kw):
        kind,base,cfg=parse(arm)
        if kind!='doc':raise ValueError(arm)
        super().__init__(base,**kw)
        install(self,arm,cfg)

    def inspected_query(self,h,t_norm,raw,disable):
        # 'assoc_b' maps column vectors, OutputPreview accepts row vectors.
        q,_,_=self.inspect(h,t_norm,self.assoc_b.transpose(-2,-1),raw,disable=flags(disable))
        if 'equalread' in disable:q=torch.full_like(q,1./self.assoc_experts)
        if 'rollread' in disable:q=q.roll(1,-1)
        return q

