"""Deployable Qwen3 O correction. One route decided before reading, one gain per channel at this position.
Call reset() at the start of every new batch. Each parallel sequence owns its prefix state.
"""
import torch
from torch import nn
from torch.nn import functional as F

class PrefixWrite(nn.Module):
    def __init__(self,shared,state,mode='word'):
        super().__init__()
        self.register_buffer('base',(shared.detach()+state['W'].detach()).contiguous())
        for name in ('gate','A','B','M'):
            if name in state:self.register_buffer(name,state[name].detach().contiguous())
        self.mode=mode
        self.reset()
    def reset(self):
        self.prev=None
        self.n=0
        self.record=None
        self.current=None
    def capture(self,module,args,h):
        self.current=h
    def forward(self,c):
        h=self.current
        if h is None:raise RuntimeError('register capture on the same block input_layernorm')
        self.current=None
        out=F.linear(c,self.base)
        if self.mode=='skip':return out
        # M and B are learned with the NTP objective. The current hidden state
        # already contains the causal context from preceding layers.
        z=c@self.A if hasattr(self,'A')else c
        if hasattr(self,'M') and self.mode!='no_mod':
            mod=F.linear(h,self.M).tanh()
            if self.mode=='roll_mod':mod=mod.roll(1,0)
            if self.mode=='mean_mod':mod=mod.mean(0,keepdim=True)
            z=z*(1+mod)
        if self.mode=='uniform':
            return out+F.linear(z,self.B.mean(0))
        s=F.linear(h,self.gate)
        if s.size(1)==1:
            u=s if self.prev is None else self.prev+s
            value=u/float(self.n+1)**.5
        else:
            u=s.cumsum(dim=1)
            if self.prev is not None:u=u+self.prev
            value=u/torch.arange(self.n+1,self.n+c.size(1)+1,device=c.device,dtype=c.dtype).sqrt()[None,:,None]
        self.n+=c.size(1)
        self.prev=u[:,-1:].clone()
        if self.mode=='roll_gate':value=value.roll(1,0)
        vals,idx=value.topk(2,-1)
        self.record=idx
        weights=vals.softmax(-1)
        z=z.reshape(-1,z.size(-1))
        if z.size(0)<=8:
            # Decode. Fetch exactly two of the four output matrices per token.
            mats=self.B.index_select(0,idx.reshape(-1))
            inp=z[:,None,:].expand(-1,2,-1).reshape(-1,z.size(-1),1)
            y=torch.bmm(mats,inp).reshape(-1,2,mats.size(1))
            y=(y*weights.reshape(-1,2,1)).sum(1)
        else:
            # Prefill. Group positions per expert to avoid a copy for every token.
            y=z.new_zeros((len(z),self.B.size(1)))
            pos=idx.view(-1,2)
            for j,B in enumerate(self.B.unbind()):
                rows,which=torch.nonzero(pos==j,as_tuple=True)
                delta=F.linear(z.index_select(0,rows),B)
                y.index_add_(0,rows,delta*weights.reshape(-1,2)[rows,which,None])
        return out+y.reshape_as(out)
