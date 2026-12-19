"""Compare public and positional forecasts *before* observing a new target."""
import torch
import torch.nn as nn

class Compatibility(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
        # Preserve the exact prior at initialization.
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    @staticmethod
    @torch.no_grad()
    def features(x,base,gate,a):
        # Seen candidates only. 'a' is already strictly zero at j>t.
        attn=a[:,0].float()
        bank=base.float().gather(-1,x[:,None,:].expand_as(attn))
        prob=bank.exp()
        overlap=(prob*attn).sum(-1).clamp_min(1e-30)
        elog=(bank*attn).sum(-1)
        peak,idx=attn.max(-1)
        best=bank.gather(-1,idx[:,:,None]).squeeze(-1)
        entropy=-(attn*attn.clamp_min(1e-30).log()).sum(-1)
        odds=gate.float().clamp_min(1e-30).log()
        concentration=attn.square().sum(-1).clamp_min(1e-30).log()
        # Restrict the maximum to candidates with nonzero support to avoid lookahead.
        maxvisible=bank.masked_fill(attn<=0,-torch.inf).amax(-1)
        features=torch.stack([overlap.log()/6,elog/6,peak,best/6,entropy/4,
                              (odds[...,1]-odds[...,0])/3,concentration/4,maxvisible/6],-1)
        return features.clamp(-8.,8.)

    def forward(self,x,base,gate,a):
        value=self.model(self.features(x,base,gate,a)).float()
        return (gate.clamp_min(1e-30).log()+torch.cat([torch.zeros_like(value),value],-1)).softmax(-1)

