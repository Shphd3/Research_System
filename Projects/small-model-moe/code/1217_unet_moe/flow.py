"""Separate the three uses of the decoder correction without extra memory.
The base prediction is always trained by the original (uncorrected) path.
"""
def split_update(m,initial,read,change):
    attn=initial.detach()
    value=read.detach()
    f=m.flow
    if f=='replay':
        # Exactly U30's shared node, used only to audit accumulated rounding.
        joint=attn+change
        return joint,value+change,m.dec_moe_norm(joint)
    change_value=f in ('all','value','value_gate','value_write')
    change_router=f in ('all','gate','value_gate')
    change_write=f in ('all','write','value_write')
    return (attn+change if change_write else attn,
            value+change if change_value else value,
            m.dec_moe_norm(attn+change if change_router else attn))

def merge_update(m,h,change):
    if m.flow=='parallel':
        return h.detach()+change
    if m.flow=='relative':
        scale=h.detach().float().square().mean(-1,keepdim=True).sqrt()
        return h.detach()+change*scale
    return h

