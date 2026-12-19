"""Counterfactuals with the same bank, parameter count and read/write costs."""
import torch
from torch.nn import functional as F
from operator_memory import OperatorMemory

class SharedOperator(OperatorMemory):
    """Remove input-specific transform choice, retaining the learned scalar read strength.

    The linear control retains the initialized bank exactly. The nonlinear
    control spends the same four K x K matrices on a single residual MLP.
    """
    def __init__(self,arm,**kw):
        kind,body=arm.split('_',1)
        if kind not in ('average','nonlinear'):raise ValueError('unknown capacity control')
        super().__init__('operator_'+body,**kw)
        self.arm=arm
        self.control_kind=kind
        if self.salient_experts!=4 or self.operator_init!='unit':raise ValueError('control requires 4 trainable transforms')
        if kind=='nonlinear':
            with torch.no_grad():
                self.operator_a.normal_(0.,.02)

    def revise(self,z,u,r):
        mass=r[...,1:].float().sum(-1,keepdim=True)
        if self.control_kind=='average':
            shared=torch.cat([r[...,:1],(mass*.25).expand_as(r[...,1:])],-1)
            return super().revise(z,u,shared)
        # Compute 4 K^2 multiply-adds just as in the linear conditional bank.
        K=self.salient_dim
        W=self.operator_a
        a=W[:2].transpose(0,1).reshape(K,2*K)
        b=W[2:].reshape(2*K,K)
        v=u.float()+(F.silu(u.to(a.dtype)@a)@b).float()
        return z.float()+2.*((mass*v).to(self.salient_u.dtype)@self.salient_u.T).float()

