"""Split the projected Q/K gain controller by role, head, or both."""
import math

import torch

from v06 import ROUTES, _zero_linear
from v07 import V07


def controller_partition(heads, tying):
    """Return the controller count and one controller index per Q/K head."""
    head = torch.arange(heads, device='cpu')
    parity = head % 2
    partitions = {
        'role': (2, torch.stack((torch.zeros_like(head), torch.ones_like(head)))),
        'parity': (2, torch.stack((parity, parity))),
        'cross': (2, torch.stack((parity, parity ^ 1))),
        'head': (heads, torch.stack((head, head))),
        'full': (2 * heads, torch.stack((head, head + heads))),
    }
    return partitions[tying]


class V09(V07):
    """Use one controller mixture per assigned Q/K head and one causal read."""

    def __init__(self, base, feature_dim, *, seed=1, p0=.55, gate_std=.6, tying='role'):
        super().__init__(base, 'fused', feature_dim=feature_dim, seed=seed, p0=p0,
                         center=1., jitter=0., site='projected', credit='native')
        self.tying = tying
        self.controllers, partition = controller_partition(base.heads, tying)
        self.register_buffer('controller_index', partition.to(self.delta.device), persistent=False)
        bias = self.gate.bias.detach().repeat(self.controllers)
        self.gate = _zero_linear(feature_dim, ROUTES * self.controllers, self.delta, seed)
        rng = torch.Generator(device='cpu').manual_seed(seed)
        weight = torch.randn((ROUTES, feature_dim), generator=rng, device='cpu', dtype=torch.float32)
        with torch.no_grad():
            self.gate.weight.copy_((weight * (gate_std / math.sqrt(feature_dim))).repeat(self.controllers, 1))
            self.gate.bias.copy_(bias)

    def controller_gains(self, probabilities, *, permutation=None):
        """Return Q and K gains [B,T,D] from probabilities [B,T,C,4].

        A counterfactual permutation maps each receiving controller to its
        source controller at the same token. Deployment uses the native order.
        """
        if permutation is not None:
            probabilities = probabilities.index_select(-2, permutation)
        weights = probabilities.index_select(-2, self.controller_index.flatten())
        deviations = (self._gains() - 1).reshape(ROUTES, 2 * self.model.heads, self.model.head_dim)
        gains = 1 + torch.einsum('btsr,rsd->btsd', weights, deviations)
        return gains.flatten(-2).chunk(2, dim=-1)

    def _predict(self, ctx, features):
        scores = self.gate(features).unflatten(-1, (self.controllers, ROUTES))
        probabilities = scores.log_softmax(-1).exp()
        q_gain, k_gain = self.controller_gains(probabilities)
        logits = self._read(ctx.F, ctx.G, ctx.skip, self._value(ctx), q_gain, k_gain)
        return dict(logits=logits.unsqueeze(-2), log_gate=None, controller_probs=probabilities)
