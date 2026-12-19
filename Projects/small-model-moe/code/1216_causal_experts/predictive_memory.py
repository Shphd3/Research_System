"""One learned sparse encoder on both sides of a within-prefix update."""
from __future__ import annotations

import torch

from study import Study


class PredictiveMemory(Study):
    """The parent remains a single K-dim memory. Experts hold one scalar per feature."""

    def __init__(self,arm,**kw):
        from predictive_features import PredictiveFeatures
        tag,mode,norm,width,keep,write,rank,sub = arm.split('_')
        if tag != 'predictive' or write not in ('select','post') or not all(
                str(int(k)) == k for k in (rank,width,keep)):
            raise ValueError(arm)
        super().__init__(f'study_{write}_1_{rank}_{sub}',**kw)
        self.arm = arm
        self.predictive = PredictiveFeatures(self.dim,int(rank),int(width),int(keep),mode,norm)

    def revise(self,u,r,queries,values):
        """Read recipient feature coefficients with a replaceable sparse key, preserving the gain."""
        b=self.predictive.basis.float()
        b=b*torch.rsqrt(b.square().sum(-1,keepdim=True)+1.e-8)
        v=((queries*values) @ b).float()
        z=self.predictive.beta.float()*v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1.e-5)
        return r.float()*(u.float()+z)

