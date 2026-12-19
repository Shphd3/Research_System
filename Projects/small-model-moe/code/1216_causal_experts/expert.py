"""Mixture of a tied vocabulary model and learned functions on the visible prefix.
No teacher, externally computed clusters, answer masks, token frequencies or extra CE terms.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import LM

# number of position experts, local interaction, prequential feedback, reliability gate
ARMS = {
    'grid1': (1,False,False,False),
    'grid': (4,False,False,False),
    'gridgate1': (1,False,False,True),
    'gridgate': (4,False,False,True),
    'gridpast': (4,False,True,True),
    'gridpast1': (1,False,True,True),
    'dense': (0,False,False,False),
    'one': (1,False,False,False),
    'four': (4,False,False,False),
    'local': (4,True,False,False),
    'local1': (1,True,False,False),
    'past1': (1,False,True,True),
    'past': (4,False,True,True),
    'both1': (1,True,True,True),
    'both': (4,True,True,True),
    'sharp': (4,True,False,True),
    'sharp1': (1,True,False,True),
}
class Predictor(LM):
    def __init__(self, arm, **kwargs):
        self.arm=arm
        parts,self.local,self.feedback,self.sharp=ARMS[arm]
        super().__init__(parts=parts,**kwargs)
        self.grid=arm.startswith("grid")
        if self.grid:
            self.offsets=nn.Parameter(torch.zeros(parts,1,9,9))
        self.trusted_inputs=False  # set only after validating the fixed data on host
        if parts:
            # Equal initial total pointer odds regardless of the number of experts.
            with torch.no_grad():self.route_head.bias[1:].fill_(-math.log(parts))
            if self.local:
                # Learn all nine coefficients, including the central coefficient.
                # No offset is designated as the site of the answer.
                w=torch.randn(parts,1,1,9)*0.11
                w[...,4]=1.
                self.kernel=nn.Parameter(w)
            if self.feedback:
                self.gain=nn.Parameter(torch.linspace(0.5,1.5,parts) if parts>1 else torch.ones(1))
                self.trust=nn.Parameter(torch.full((parts,),.5))
            if self.sharp:self.reliability=nn.Parameter(torch.full((parts,),.25))

    def _validate_tokens(self,tokens,name):
        if not self.trusted_inputs:super()._validate_tokens(tokens,name)

    def address(self,h,x,base,disable=()):
        """Returns causal gate weights B,T,E+1 and address probabilities B,E,T,T."""
        B,T=x.shape
        score,router=self.memory(h)
        router=router.float()
        mask=torch.ones((T,T),device=x.device,dtype=torch.bool).triu(1)
        if self.local and 'local' not in disable:
            # Both sides of the convolution are masked. A right neighbour may
            # qualify an earlier candidate ONLY if it is already visible at t.
            with torch.autocast(device_type=x.device.type,enabled=False):
                score=F.conv2d(score.masked_fill(mask,0.),self.kernel,padding=(0,4),groups=self.parts)
                score=score.masked_fill(mask,-torch.inf)
        if self.grid and 'grid' not in disable:
            # Learned 2D filter on exact repeat events. Both axes are
            # causal: event (i,k) requires k<i<=t, and candidate j<=t.
            # Row 8-a, column 4+b predicts j from x_(t-a) == x_(j+b).
            same=x[:,:,None].eq(x[:,None,:]).tril(-1)
            with torch.autocast(device_type=x.device.type,enabled=False):
                response=F.conv2d(same[:,None].float(),16.*self.offsets,padding=(8,4))
            score=score+response[:,:,:T]
        a=score.softmax(-1)
        add=0.
        if self.feedback and 'feedback' not in disable:
            # Last step's evidence at each source. Both x_t and x_(j-1)
            # come from inputs, never y. The previous distribution is a
            # single parallel teacher-free pass, not a sequential rollout.
            with torch.no_grad():
                revealed=base[:,:-1].gather(-1,x[:,1:,None]).squeeze(-1)
                prior=a[:,:,:-1,:-1].detach().clamp_min(1e-30).log()
                hit=x[:,None,1:,None].eq(x[:,None,None,:-1])
                evidence=F.pad(F.softplus(prior-revealed[:,None,:,None]).masked_fill(~hit,0.),(1,0,1,0))
            raw=a*(self.gain[None,:,None,None]*evidence).clamp(-20,20).exp()
            z=raw.sum(-1,keepdim=True)
            a=raw/z.clamp_min(1e-20)
            add=self.trust*z.squeeze(-1).transpose(1,2).clamp_min(1e-20).log()
        if self.sharp and 'sharp' not in disable:
            # Effective concentration relative to a uniform prefix. Gate can
            # learn to ignore it. Detach prevents gaming this diagnostic.
            length=torch.arange(1,T+1,device=x.device)
            peak=(a.detach().square().sum(-1)*length).clamp_min(1).log().transpose(1,2)
            add=add+self.reliability*peak
        gate=torch.cat((router[:,:,:1],router[:,:,1:]+add),-1).softmax(-1)
        if hasattr(self,'compatibility') and 'agreement' not in disable:
            gate=self.compatibility(x,base,gate,a)
        if self.parts>1 and 'rotate' in disable:
            gate=torch.cat((gate[:,:,:1],gate[:,:,1:].roll(1,-1)),-1)
        if self.parts>1 and 'uniform' in disable:
            gate=torch.cat((gate[:,:,:1],gate[:,:,1:].mean(-1,keepdim=True).expand_as(gate[:,:,1:])),-1)
        return gate,a

    def predict(self,x,disable=()):
        h=self.encode(x)
        base=self.lm_head(h).float().log_softmax(-1)
        if not self.parts or 'memory' in disable:
            parts=(base,None,None)
        else:
            parts=(base,*self.address(h,x,base,disable))
        if hasattr(self,'allocation'):
            return self.allocation(x,h,parts,parts,disable)[0]
        return parts

    @staticmethod
    def target(parts,x,y,details=False):
        base,gate,a=parts
        b=base.gather(-1,y[...,None]).squeeze(-1)
        if gate is None:
            if details:return b,torch.ones_like(b[...,None]),b[...,None]
            return b
        match=x[:,None,None,:].eq(y[:,None,:,None])
        prob=(a*match).sum(-1).transpose(1,2)
        mem=prob.clamp_min(1e-35).log().masked_fill(prob<=0,-torch.inf)
        indiv=torch.cat((b[...,None],mem),-1)
        weighted=gate.clamp_min(1e-35).log()+indiv
        lp=torch.logsumexp(weighted,-1)
        if details:return lp,weighted.softmax(-1),indiv
        return lp

    @staticmethod
    def distribution(parts,x,pos=None):
        """Materialize p(v) for generation or audit, optionally only one query per row."""
        base,gate,a=parts
        if pos is not None:
            idx=torch.arange(len(x),device=x.device)
            base=base[idx,pos][:,None]
            if gate is not None:
                gate=gate[idx,pos][:,None]
                a=a.transpose(1,2)[idx,pos][:,:,None]
        if gate is None:return base.exp()
        weight=(a*gate[:,:,1:].transpose(1,2).unsqueeze(-1)).sum(1)
        return (gate[:,:,:1]*base.exp()).scatter_add(-1,x[:,None].expand_as(weight),weight)

    def forward(self,x,y):
        return -self.target(self.predict(x),x,y)
