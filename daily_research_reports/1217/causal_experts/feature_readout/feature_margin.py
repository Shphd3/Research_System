"""Exact next-token log-odds accounting for the two context-dependent readouts."""
import math
import torch

def readout(m,u,r,gain):
    v,a,_=m.correction(u,r,gain)
    return v,a

def payload(m,u,r,g1,r2,g2):
    if m.feature_mode not in ('top32','top16','relu'):
        raise ValueError('Only a fixed active set chosen before the gain is supported.')
    v0,z0=readout(m,u,r,g1)
    v1,z1=readout(m,u,r2,g2)
    k=min(m.feature_width,int(m.feature_mode[3:])) if m.feature_mode.startswith('top') else m.feature_width
    scale=math.sqrt(m.feature_width/k)
    base=u*(r2-r).repeat_interleave(m.study_group_dim,-1)
    dz=(z1-z0)*scale
    feat=dz@m.feature_out.weight.T
    torch.testing.assert_close(base+feat,v1-v0,atol=8.e-5,rtol=3.e-5)
    return v0,v1,base,feat,z0,z1,dz

def margin(m,base,dz,current,alternate):
    """The ratio of two not-yet-seen tokens within the vocabulary term.
    A caller combining it with the address distribution must exclude copied targets.
    """
    dual=m.study_u[alternate]-m.study_u[current]
    small=dual@m.feature_out.weight
    return (base*dual).unflatten(-1,(m.study_experts,m.study_group_dim)).sum(-1),small*dz

def strength(m,dz):
    """Does not inspect the alternate target, token labels, or vocabulary projection."""
    return dz.abs()*m.feature_out.weight.norm(dim=0)

