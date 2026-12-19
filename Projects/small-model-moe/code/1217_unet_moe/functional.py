"""Training-only evidence for latent choices in a frozen decoder.

The dictionary operates on M (before adding the input-dependent value read).
Under "choice" we supervise the scores using the likelihood of *the same
retrieved value* under each candidate context, never a label for the context.
"""
import math
import torch
from torch.nn import functional as F

def conditional_logits(m,merge,read,coarse):
    # [batch, alternatives, dim] and [batch, 1, dim]
    assert m.site=='after' and (m.use in ('read','state') or getattr(m,'esrc',None)=='rr') and m.cue is None and m.route in ('flat','coarse','nested','product')
    x=merge+read
    if m.use=='state' and not hasattr(m,'esrc'):
        assert merge.size(1)==1
        v=m.dec_moe_norm(x)
        delta=m._run_cross_moe(v,coarse,v,None)[0]
        return m.lm_head(m.final_norm(x+delta))
    r=m.dec_moe_norm(read)
    e=r.reshape(1,-1,m.dim).expand(m.experts,-1,-1)
    values=torch.bmm(F.gelu(torch.bmm(e,m.expert_w1)),m.expert_w2).transpose(0,1)
    g=m._compute_inside_router(m.dec_moe_norm(x),coarse.expand_as(x))[0]
    # Exactly one batched bank of transformations per retrieved content.
    h=x+(g.to(values.dtype).unsqueeze(-1)*values[:,None,:,:]).sum(-2)
    return m.lm_head(m.final_norm(h))

def support_loss(m,out,y,mode,noise=0.01,temperature=1.0,period=1):
    assert y.ndim==1 and period==1 and temperature>0 and 0<=noise<=1.
    a=out['original_read'][:,-1:]
    c=out['coarse'][:,-1:]
    if mode in ('clean','broken'):
        logits=conditional_logits(m,out['merged'][:,-1:],a,c)[:,0].float()
        if mode=='broken':y=y.roll(1)
        evidence=F.log_softmax(logits,-1).gather(-1,y[:,None]).squeeze(-1)
    else:
        assert mode in ('choice','scramble','remap','prior_only')
        with torch.no_grad():
            logits=conditional_logits(m,m.choice.states[None,:,:],a,c).float()
            labels=y[:,None,None].expand(-1,logits.shape[1],1)
            scores=F.log_softmax(logits/temperature,-1).gather(-1,labels).squeeze(-1)
            if mode=='scramble':scores=scores.roll(1,0)
            if mode=='remap':scores=scores.roll(1,1)
            if mode=='prior_only':scores=scores*0
        q=F.log_softmax(out['selector'][:,-1].float(),-1)
        evidence=torch.logsumexp(q+scores,-1)
    if noise==0:return -evidence.mean()
    return math.log1p(noise)-torch.logaddexp(evidence,evidence.new_full((), math.log(noise))).mean()

