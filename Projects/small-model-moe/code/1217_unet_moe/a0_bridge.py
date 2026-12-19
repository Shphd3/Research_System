"""Full-resolution local/global queries on the unmodified A0 parameter tree."""
from contextlib import nullcontext
import torch
from torch.utils.checkpoint import checkpoint
from moe_baseline.model import DenseAlignedMoE,rotary
from ph_gqa import last_read

class LayerRead(DenseAlignedMoE):
    """A0 control and two intervened variants share every named parameter."""
    def __init__(self,config,variant='paired',window=16):
        super().__init__(config)
        if variant not in ('standard','paired','deep','global','shallow_v','local','all_rotary'):
            raise ValueError(variant)
        self.variant=variant
        self.window=window
        if self.config.num_hidden_layers<3 or not 0<window<=self.config.max_position_embeddings:
            raise ValueError((self.config.num_hidden_layers,window))

    def forward_features(self,input_ids,attention_mask=None,segment_ids=None,load_mask=None):
        if self.variant=='standard':
            return super().forward_features(input_ids,attention_mask,segment_ids,load_mask)
        if attention_mask is not None or segment_ids is not None:
            raise ValueError('A0 experiment uses unsegmented full input blocks, supervision mask only')
        b,n=input_ids.shape
        assert input_ids.dtype==torch.long and n<=self.config.max_position_embeddings
        valid=torch.ones_like(input_ids,dtype=torch.bool) if load_mask is None else load_mask
        assert valid.shape==input_ids.shape and valid.dtype==torch.bool
        i=torch.arange(n,device=input_ids.device)
        positions=i[None].expand(b,n)
        x=initial=self.embed(input_ids)
        for j,block in enumerate(self.blocks):
            if j==len(self.blocks)-1 and self.variant!='local':
                deep=block.norm1(x)
                shallow=block.norm1(initial)
                query=block.norm1(fine) if self.variant in ('paired','all_rotary') else deep
                attention=last_read(block.attn,query,deep,shallow,positions,None,rotary,
                    split=self.variant in ('paired','all_rotary'),
                    half=self.variant not in ('shallow_v','all_rotary'))
                h=x+attention
                x=h+block.moe(block.norm2(h),valid)
            else:
                allowed=None
                if j==0 and self.variant not in ('global','shallow_v'):
                    gap=i[:,None]-i[None,:]
                    allowed=(gap>=0)&(gap<self.window)
                if self.config.gradient_checkpointing and self.training and j<len(self.blocks)-1:
                    x=checkpoint(block,x,positions,allowed,valid,use_reentrant=False,
                               context_fn=lambda m=block:(nullcontext(),m.moe.recompute_context()))
                else:x=block(x,positions,allowed,valid)
            if j==0:fine=x
        return x,self.norm(x)

def budget(c,variant,window=16):
    """Forward matrix MAC per supervised position in a full, unmasked block."""
    d=c.hidden_size;qh=c.num_attention_heads*c.head_dim;kv=c.num_key_value_heads*c.head_dim
    L=c.num_hidden_layers;t=c.max_position_embeddings
    linear=L*(2*qh*d+2*kv*d+c.num_experts*d+3*c.num_experts_per_tok*c.intermediate_size*d)+c.vocab_size*d
    local=variant in ('local','deep','paired','all_rotary')
    pairs_all=t*(t+1)//2
    pairs_local=window*t-window*(window-1)//2
    pairs=(L-int(local))*pairs_all+int(local)*pairs_local
    return dict(linear=linear,attention=2*qh*pairs/t,selected=linear+2*qh*pairs/t,
                full_causal=linear+2*qh*L*pairs_all/t,square=linear+2*qh*L*t,
                training_tokens=1000000000,layers=L,heads=c.num_attention_heads,kv=c.num_key_value_heads,
                active_parameters=linear+(2*L+1)*d+2*L*c.head_dim,window=window if local else None)

