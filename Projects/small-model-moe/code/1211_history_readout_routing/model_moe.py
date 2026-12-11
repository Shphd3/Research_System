"""SwiGLU grouped execution using the checked-in H-round routing semantics."""
import torch
from torch import nn
from torch.nn import functional as F


class FastGroupedSwiGLUMoE(nn.Module):
    """Reimplementation of the missing K1 dependency using H's public MoE."""

    def __init__(self, d, n_routed=32, d_expert=352, top_k=4, aux_coef=.01, max_loops=16):
        super().__init__()
        self.d, self.E, self.de = d, n_routed, d_expert
        self.k, self.aux_coef = top_k, aux_coef
        self.w1 = nn.Parameter(torch.empty(n_routed, d, d_expert))
        self.w3 = nn.Parameter(torch.empty(n_routed, d, d_expert))
        self.w2 = nn.Parameter(torch.empty(n_routed, d_expert, d))
        nn.init.normal_(self.w1, std=d ** -.5)
        nn.init.normal_(self.w3, std=d ** -.5)
        nn.init.normal_(self.w2, std=d_expert ** -.5)
        self.gates = nn.ModuleList([nn.Linear(d, n_routed, bias=False) for _ in range(max_loops)])
        for gate in self.gates:
            nn.init.normal_(gate.weight, std=.02)
        self.register_buffer("usage_ema", torch.zeros(n_routed))
        self.backend = "auto"

    def _expert_calls(self, xf, sorted_tokens, counts):
        x = xf.index_select(0, sorted_tokens)
        use_grouped = self.backend == "grouped" or (self.backend == "auto" and x.is_cuda)
        if use_grouped:
            # Torch 2.8 grouped GEMM can stall when a routed expert receives
            # zero rows. Remove those groups without padding or changing the
            # order of the dispatched rows.
            active = counts.nonzero(as_tuple=True)[0]
            weights = (self.w1, self.w3, self.w2)
            if len(active) != self.E:
                counts = counts.index_select(0, active)
                weights = tuple(weight.index_select(0, active) for weight in weights)
            end_offsets = counts.cumsum(0, dtype=torch.int32)
            x = x.to(torch.bfloat16)
            w1, w3, w2 = (weight.to(torch.bfloat16) for weight in weights)
            up = torch._grouped_mm(x, w1, offs=end_offsets)
            gate = torch._grouped_mm(x, w3, offs=end_offsets)
            return torch._grouped_mm(F.silu(up) * gate, w2, offs=end_offsets)
        pieces = []
        start = 0
        for expert, size in enumerate(counts.tolist()):
            if size:
                inputs = x[start:start + size]
                middle = F.silu(inputs @ self.w1[expert]) * (inputs @ self.w3[expert])
                pieces.append(middle @ self.w2[expert])
                start += size
        return torch.cat(pieces)

    def forward(self, x, step_idx=0, context_logits=None, route_transform=None, observe=None):
        xf = x.reshape(-1, self.d)
        logits = self.gates[min(step_idx, len(self.gates) - 1)](xf)
        if context_logits is not None:
            logits = logits + context_logits.reshape_as(logits)
        probs = logits.softmax(-1)
        weights, idx = probs.topk(self.k, dim=-1)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-9)
        if route_transform is not None:
            idx, weights = route_transform(step_idx, x, probs, idx, weights)

        expert_ids = idx.reshape(-1)
        tokens = torch.arange(len(xf), device=x.device).repeat_interleave(self.k)
        order = expert_ids.argsort()
        sorted_tokens = tokens[order]
        counts = torch.zeros(self.E, dtype=torch.int32, device=x.device).scatter_add_(
            0, expert_ids, torch.ones_like(expert_ids, dtype=torch.int32))
        expert_out = self._expert_calls(xf, sorted_tokens, counts)
        row_weights = weights.reshape(-1)[order].to(xf.dtype).unsqueeze(-1)
        weighted = (expert_out * row_weights).to(xf.dtype)
        output = torch.zeros_like(xf).index_add_(0, sorted_tokens, weighted).view_as(x)

        fraction = counts.float() / max(len(expert_ids), 1)
        if self.training:
            with torch.no_grad():
                self.usage_ema.mul_(.98).add_(fraction, alpha=.02)
        aux = self.aux_coef * self.E * (probs.mean(0) * fraction).sum()
        if observe is not None:
            observe(probs=probs, idx=idx, weights=weights, output=output)
        return output, aux
