"""A single joint latent expert assignment across repeated visible names in the same batch."""
import torch
import torch.nn.functional as F

ARMS=('serial_group','serial_shuffle','pause_group','pause_shuffle','pause_partial','pause_joint',
      'serial_cap_joint','serial_cap_stop_joint','serial_t4_joint','serial_t4_stop_joint')


def weight(mode):
    return .5 if mode in ARMS and mode!='pause_group' and not mode.endswith('_joint') else float(mode in ARMS)


def raw_loss(mode,out,name,y):
    # No learned mapping or label enters forward. The target is read only here,
    # where an ordinary training criterion would consume it.
    soft,par,R,direct = out['signals']
    parent = par.transpose(0,1)
    pt = parent.gather(2,y[:,None,None].expand(-1,4,1)).squeeze(2)
    changed = R.transpose(0,2)[y]
    if mode.startswith('pause'):
        cp = torch.bmm(parent,changed.detach())
        ct = torch.bmm(parent.detach(),changed)
        cp = cp + (direct[:,None]<.5).to(cp.dtype)*(ct-ct.detach())
    else:
        cp = torch.bmm(parent,changed)
    # q[t,p,g] = probability of the observed answer by that function pair.
    q = direct[:,None]*pt[:,:,None] + (1-direct[:,None])*cp
    loglike = q.clamp_min(1.e-10).log().flatten(1)
    gate = (soft[:,0,:,None]*soft[:,1,None]).clamp_min(1.e-20).log().flatten(1)
    if mode in ('serial_shuffle','pause_shuffle'):
        # Fixed cyclic re-assignment after independent batch randomisation.
        # Every group size is unchanged, and each item uses its own gate.
        key = name.roll(1)
    else:
        key = name
    design = F.one_hot(key,20).float()
    counts = design.sum(0).clamp_min(1)
    combined = design.T @ loglike
    # A geometric mean gives each name evidence on the scale of one example.
    # The product version is the literal grouped marginal.
    if not mode.endswith('_joint'): combined = combined/counts[:,None]
    loss = -torch.logsumexp(gate + design@combined,1)
    if mode.endswith('_joint'): loss = loss/counts[key]
    return loss.mean()

