"""Separate the prediction of a salient event from its contextual correction.

There is one residual vocabulary map and one final softmax. A single context
choice is cached per position in the state, so replacing the event router
does not inadvertently also replace the context router or scalar gates.
"""
import torch
from torch import nn
from contrast_route import ContrastRoute
from combined_state import SharedAndGrouped
from separate_read import separate_latent


class ContextResidual(SharedAndGrouped):
    def __init__(self, hidden, experts, width, style, gate, initial, kind):
        super().__init__(hidden, experts, width, 'center', gate, 1-initial)
        self.style, self.kind = style, kind
        self.qnet = nn.Linear(hidden, experts)
        nn.init.normal_(self.qnet.weight, std=.02)
        nn.init.zeros_(self.qnet.bias)
        eye = torch.eye(width).expand(experts, -1, -1)
        self.B = nn.Parameter(.25*eye + .02*torch.randn_like(eye))

    def forward(self, h, tok, err, gamma, excess, event, disable=()):
        # Carry identical writes to the aligned early-fusion model.
        _, info = super().forward(h, tok, err, gamma, excess, event, disable)
        values = info['grouped']
        q = self.qnet(h).float().softmax(-1)
        if 'ctxuniform' in disable or self.style == 'uniform':
            q = q.mean(-1,keepdim=True).expand_as(q)
        if 'ctxroll' in disable:
            q = q.roll(1,-1)
        if 'ctxswap' in disable:
            q = q.roll(1,0)
        C,K = self.experts,self.width
        mat = values.reshape(-1,C,K).transpose(0,1)
        read = torch.bmm(mat.to(self.B.dtype),self.B).float().transpose(0,1).reshape_as(values)
        residual = (q.unsqueeze(-1)*read).sum(-2)*self.beta.float()
        direct = info['u']
        if self.style == 'slots' or 'nodirect' in disable:
            direct = 0.*direct
        if self.style == 'direct' or 'noslots' in disable:
            residual = 0.*residual
        context = residual + direct
        b = 1-info['a']
        a = (1-b) if self.style == 'compete' else torch.ones_like(b)
        if self.style == 'anchored':
            # Keep each context write learnable, but limit direct access to
            # the global mean and let the slot-specific effect grow freely.
            context = .1*direct + residual
        if self.style == 'weak':
            a = self.initial*torch.ones_like(b)
        if 'eventonly' in disable:
            a = torch.ones_like(a)
        if 'contextonly' in disable:
            a = torch.zeros_like(a)
        if 'removeevent' in disable:
            a = 0.*a
        if 'removectx' in disable:
            b = 0.*b
        info.update(event=event, ctx=context, ctxq=q, ae=a, bc=b)
        return torch.cat([event,context,a,b],-1),info


class ParallelMemory(ContrastRoute):
    def __init__(self, arm, **kw):
        name,kind,style,gate,start,slots,base = arm.split('_',6)
        if name!='parallelmem' or kind not in ('add','protect','prev','joint','split','event','context','separate'):
            raise ValueError(arm)
        if style not in ('full','uniform','slots','direct','anchored','compete','weak'):
            raise ValueError(arm)
        if start not in ('1','3','5','10','25','50','75','90','97','99') or slots not in ('2','4','8','16'):
            raise ValueError(arm)
        super().__init__(base,**kw)
        if kind=='split' and self.salient_dim%2:
            raise ValueError(arm)
        self.arm,self.base_arm,self.fusion=arm,base,kind
        self.shared_grouped=ContextResidual(self.dim,int(slots),self.salient_dim,style,gate,int(start)/100.,kind)

    def revise(self,z,state,r):
        K,E=self.salient_dim,self.salient_experts
        if state.shape!=(*z.shape[:-1],2*K+2) or r.shape!=(*z.shape[:-1],E+1):
            raise ValueError((z.shape,state.shape,r.shape))
        L,ctx,a,b=state.split((K,K,1,1),dim=-1)
        A=self.operator_a.permute(1,0,2).reshape(K,E*K)
        transformed=(L.to(A.dtype)@A).float().reshape(*L.shape[:-1],E,K)
        event=(r[...,1:,None].float()*transformed).sum(-2)
        latent=separate_latent(event,ctx,a,b,self.fusion)
        return z.float()+2.*(latent.to(self.salient_u.dtype)@self.salient_u.T).float()

