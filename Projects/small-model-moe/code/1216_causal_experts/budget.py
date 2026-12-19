"""Factor the decision to reuse a type and the distribution over previously seen types."""
import torch
from torch import nn
from torch.nn import functional as F
from expert import Predictor

def visible(x,vocab):
    # First occurrence per type; future only contributes positions > current time.
    steps=torch.arange(x.shape[1],device=x.device,dtype=torch.long)
    first=x.new_full((len(x),vocab),x.shape[1])
    first.scatter_reduce_(1,x,steps[None,:].expand_as(x),reduce='amin',include_self=True)
    return first[:,None,:]<=steps[None,:,None]

class Budget(Predictor):
    def __init__(self,arm,**kwargs):
        self.mode,sub=arm.split('+')
        super().__init__(sub,**kwargs)
        self.arm=arm
        assert self.mode in ('exclusive','reassign','adapt')
        if self.mode=='adapt':
            self.increment=nn.Linear(self.dim,1)
            nn.init.zeros_(self.increment.weight);nn.init.zeros_(self.increment.bias)
    def predict(self,x,disable=()):
        h=self.encode(x)
        logits=self.lm_head(h).float()
        base=logits.log_softmax(-1)
        if 'memory' in disable:return base,None,None
        gate,attn=self.address(h,x,base,disable)
        mask=visible(x,self.vocab)
        if self.mode=='exclusive':
            # When all types have been seen there is only one remaining route.
            exhausted=mask.all(-1,keepdim=True)
            mask=mask&(~exhausted)
            restricted=logits.masked_fill(mask,-torch.inf).log_softmax(-1)
            forced=gate[...,1:]/gate[...,1:].sum(-1,keepdim=True).clamp_min(1e-30)
            g=torch.where(exhausted,torch.cat((torch.zeros_like(gate[...,:1]),forced),-1),gate)
            return restricted,g,attn
        # At fixed parameters reassign changes only the allocation WITHIN
        # visible types. adapt can additionally lift total seen odds.
        beta=gate[...,1:].sum(-1,keepdim=True)
        c=base.exp().masked_fill(~mask,0.).sum(-1,keepdim=True).clamp(0.,1.)
        if self.mode=='adapt':
            odds=beta.clamp_min(1e-20).log()-gate[...,:1].clamp_min(1e-20).log()
            delta=F.softplus(odds+self.increment(h).float()).clamp_max(20.)
        else:delta=torch.zeros_like(beta)
        # Raw masses: unseen=1-c, kept seen=c*exp(delta)*(1-beta),
        # routed seen=c*exp(delta)*beta. Normalise jointly.
        keep=gate[...,:1].clamp_min(1e-30)
        residual=base+torch.where(mask,delta+keep.log(),0.)
        remaining=(1.-c)+c*delta.exp()*keep
        posweight=c*delta.exp()*gate[...,1:]
        newgate=torch.cat((remaining,posweight),-1)
        newgate=newgate/newgate.sum(-1,keepdim=True)
        return residual-residual.logsumexp(-1,keepdim=True),newgate,attn
