"""One coarse routing decision and two optional, conditional refinements.

The input features, memory, operator order, output projection and initialization are
identical to a four-reader Innovation. The hierarchy is over reader indices. It
does not identify any training documents, tokens, times or data-generating groups.
"""
import math

import torch
import torch.nn.functional as F

from innovation import Innovation
from queries import _LAG_WINDOW
from local_tree import tree_weights


def parameters(arm):
    prefix, mode, policy, feed, gain, scale, gate, content, k, sub = arm.split('_')
    if (prefix != 'refiner' or mode not in ('tree', 'flat', 'product', 'coupled', 'linear')
            or feed not in ('both', 'local', 'low', 'state')
            or policy not in ('open', 'coarse', 'sure', 'learn', 'uncertain', 'half')
            or gain not in ('50', '100', '200', '400')
            or scale not in ('50', '100', '150', '200', '300')):
        raise ValueError(arm)
    return mode, policy, feed, int(gain)/100, int(scale)/100, f'innov_{gate}_{content}_0_4_{k}_{sub}'


class TreeReadout(Innovation):
    def __init__(self, arm, **kw):
        mode, policy, feed, gain, scale, base = parameters(arm)
        super().__init__(base, **kw)
        self.arm = arm
        self.tree_mode = mode
        self.tree_policy = policy
        self.tree_feed = feed
        self.tree_gain = gain
        self.tree_scale = scale

    def decisions(self, h, x, lp):
        # Same differentiable 9-tap query as in OperatorMemory. At time t,
        # project the observed token minus its distribution at t-1. Only the
        # probability, never the query table, is detached.
        observed = F.embedding(x, self.query_q).float()
        if x.shape[1] > 1:
            expected = lp[:, :-1, :].detach().exp().to(self.query_q.dtype) @ self.query_q
            observed = torch.cat([observed[:, :1], observed[:, 1:] - expected.float()], 1)
        padded = F.pad(observed, (0, 0, _LAG_WINDOW-1, 0))
        taps = padded.unfold(1, _LAG_WINDOW, 1)
        local = 8. * (taps*self.query_k.float().flip(0)).sum(-1)
        state = self.operator_both(h).float()
        # Retain the same executed graph and optimizer layout in source ablations.
        return (0. if self.tree_feed == 'state' else 1.) * local + {
            'both': 1., 'local': 0., 'low': .125, 'state': 1.
        }[self.tree_feed] * state

    def refine_factor(self, logits):
        policy = self.tree_policy
        if policy == 'open':
            return None
        if policy in ('coarse', 'half'):
            return logits.new_tensor(.5 if policy == 'half' else 0.)
        if policy == 'learn':
            # A direction orthogonal to the three decision contrasts. It
            # is ignored by the unconditional and fixed-policy controls.
            return torch.sigmoid(.5*logits.sum(-1))
        a,b,c,d = logits.unbind(-1)
        confidence = torch.tanh((.5*self.tree_gain)*(a+b-c-d)).square().detach()
        return 1.-confidence if policy == 'uncertain' else confidence

    def _read_route(self, h, x, common, disable_set):
        strength = torch.sigmoid(-self.salient_w(h).float()[..., :1]+math.log(4))
        logits = self.decisions(h, x, common[0])
        live = self.refine_factor(logits)
        if 'nochild' in disable_set:
            live = logits.new_tensor(0.)
        coeff = tree_weights(logits, self.tree_mode, self.tree_gain, self.tree_scale, live)
        return torch.cat([1.-strength, strength*coeff], -1)

