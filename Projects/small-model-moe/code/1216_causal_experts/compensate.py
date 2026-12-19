"""Capacity controls: add genuine trained hidden units to the non-MoE layers only."""
import torch
from torch import nn

@torch.no_grad()
def widen_shared(m,n):
    if not isinstance(n,int) or n<=0 or n%8:
        raise ValueError("capacity control must add a multiple of eight hidden units")
    updated={}
    for j,block in enumerate(m.blocks):
        if j in m.intra_layers:continue
        f=block.ffn
        old=f.hidden_dim
        for key in ['w_gate','w_up','w_down']:
            p=getattr(f,key)
            axis=int(key=='w_down')
            shape=list(p.weight.shape)
            assert shape[axis]==old
            shape[axis]=n
            add=p.weight.new_empty(shape).normal_(0,.02)
            p.weight=nn.Parameter(torch.cat((p.weight,add),axis))
            p.out_features,p.in_features=p.weight.shape
            updated[f'blocks.{j}.ffn.{key}.weight']=(axis,old)
        f.hidden_dim+=n
    assert updated
    m.common_axes=updated

def backbone(m):
    slices=getattr(m,'common_axes',{})
    for k,v in m.state_dict().items():
        if k.startswith(('blocks.','norm.','tok_emb.','lm_head.')):
            if k in slices:
                axis,width=slices[k]
                v=v.narrow(axis,0,width)
            yield k,v.detach().cpu().numpy()

