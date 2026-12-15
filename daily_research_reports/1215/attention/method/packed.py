"""Single-expert attention projection with weights folded offline. No private imports."""
import torch
from torch import nn
from torch.nn import functional as F

class PackedTop1(nn.Module):
    """For a pre-LN gate, each position evaluates exactly one selected projection.
    Keep in eval mode. Rebuild whenever either the shared or expert weights change.
    """
    def __init__(self,shared,experts,router,scale=1.):
        super().__init__()
        assert experts.shape[1:]==shared.shape and router.shape==(len(experts),shared.size(1))
        self.register_buffer('weights',(shared.detach()[None]+float(scale)*experts.detach()).contiguous())
        self.register_buffer('router',router.detach().contiguous())
        self.record=None
    def forward(self,x):
        rows=x.reshape(-1,x.shape[-1])
        choice=F.linear(F.layer_norm(rows,(rows.shape[-1],)),self.router).argmax(-1)
        self.record=choice.reshape(*x.shape[:-1])
        if rows.shape[0]<=8:
            # For one-token decoding avoid a host readback of the selected indices.
            selected=torch.index_select(self.weights,0,choice)
            y=torch.bmm(selected,rows.unsqueeze(-1)).squeeze(-1)
        else:
            # Group longer prefills, with no (length, hidden, hidden) allocation.
            y=rows.new_empty(len(rows),self.weights.size(1))
            for i,W in enumerate(self.weights.unbind()):
                p=torch.nonzero(choice==i,as_tuple=True)[0]
                y.index_copy_(0,p,F.linear(rows.index_select(0,p),W))
        return y.view(*x.shape[:-1],-1)
