"""Keep native SDPA outputs. Independently read the last query's actual post-RoPE scores."""
from contextlib import contextmanager
from replay import torch,F
import math

@contextmanager
def track(pos,steps=24):
    native=F.scaled_dot_product_attention
    grabbed=[]
    def read(query,key,value,*args,**kw):
        if len(grabbed)<steps:
            mask=kw.get('attn_mask')
            scores=query[:,:,-1:,:].float()@key.float().transpose(-1,-2)
            scores*=kw.get('scale') or 1/math.sqrt(query.shape[-1])
            if mask is not None:
                row=mask[:,:,-1:,:]
                if row.dtype==torch.bool:scores.masked_fill_(~row,float('-inf'))
                else:scores+=row.float()
            att=scores.softmax(-1).squeeze(2)
            grabbed.append(att.gather(-1,pos[:,None].expand(-1,att.shape[1],-1)))
        return native(query,key,value,*args,**kw)
    F.scaled_dot_product_attention=read
    try:yield grabbed
    finally:F.scaled_dot_product_attention=native
    assert len(grabbed)==steps

def baseline(net,x,taps,keep=True):
    anchors={}
    def capture(j):
        def before(module,args,kwargs):
            step=kwargs['current_ut']*24+j
            if step in taps:
                v=args[0]
                anchors[step]=v if keep else v[:,-1].clone()
            if step==0:
                anchors['common']={k:kwargs[k] for k in ('attention_mask','position_embeddings','position_ids','cache_position','use_cache')}
        return before
    handles=[layer.register_forward_pre_hook(capture(j),with_kwargs=True) for j,layer in enumerate(net.model.layers)]
    try:
        logits=net(input_ids=x,exit_at_step=3,logits_to_keep=1,use_cache=False).logits[:,0]
    finally:
        for h in handles:h.remove()
    assert set(anchors)==set(taps)|{'common'}
    return logits,anchors

def replay(net,start,state,kwargs,pos):
    h=state
    with track(pos) as rows:
        for step in range(start,96):
            h=net.model.layers[step%24](h,**kwargs,current_ut=step//24)
            if (step+1)%24==0:h=net.model.norm(h)
    return net.lm_head(h[:,-1:].contiguous())[:,0],torch.stack(rows,1)

def direct_check(net,x,start,state):
    def replace(module,args,kwargs):
        if kwargs['current_ut']==start//24:
            return (state,)+args[1:],kwargs
    handle=net.model.layers[start%24].register_forward_pre_hook(replace,with_kwargs=True)
    try:
        return net(input_ids=x,exit_at_step=3,logits_to_keep=1,use_cache=False).logits[:,0]
    finally:handle.remove()
