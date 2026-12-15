"""Native eight-expert A0 FFN, reconstructed from the 2026-11-11 A0 protocol."""

import torch
from torch import distributed as dist, nn


class A0MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from model import SwiGLU  # Same per-expert block as the PPU backbone.

        options = cfg.a0_moe
        n = int(options.get("num_experts", 8))
        self.top_k = int(options.get("top_k", 2))
        self.bias_update_rate = float(options.get("bias_update_rate", 0.001))
        if not 1 <= self.top_k <= n or self.bias_update_rate < 0:
            raise ValueError("Invalid A0 top_k, num_experts or bias_update_rate")
        self.experts = nn.ModuleList(SwiGLU(cfg) for _ in range(n))
        self.router = nn.Linear(cfg.hidden_size, n, bias=False)
        self.register_buffer("load_bias", torch.zeros(n, dtype=torch.float32))
        # Local accumulation must survive DDP buffer broadcasts across microbatches.
        # Production checkpoints are written only at completed update boundaries.
        self._local_hits = None

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        probs = self.router(flat).float().softmax(dim=-1)
        chosen = (probs + self.load_bias).topk(self.top_k, dim=-1).indices
        weights = probs.gather(1, chosen)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                if self._local_hits is None:
                    self._local_hits = torch.zeros_like(self.load_bias, dtype=torch.long)
                ids = chosen.reshape(-1)
                self._local_hits.scatter_add_(0, ids, torch.ones_like(ids))
        output = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            tokens, slots = torch.where(chosen == index)
            if tokens.numel():
                y = expert(flat.index_select(0, tokens))
                y = y * weights[tokens, slots, None].to(y.dtype)
                output.index_add_(0, tokens, y.to(output.dtype))
        return output.view_as(x)


@torch.no_grad()
def update_load_bias(model):
    """Update once per completed optimizer step; counts cover all DP ranks and microbatches."""
    modules = [m for m in model.modules() if isinstance(m, A0MoE)]
    if not modules:
        return
    counts = torch.stack([m._local_hits if m._local_hits is not None
                          else torch.zeros_like(m.load_bias, dtype=torch.long) for m in modules])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    for m, hits in zip(modules, counts.float()):
        m.load_bias.add_((hits.mean() - hits).sign(), alpha=m.bias_update_rate)
        m._local_hits = None
