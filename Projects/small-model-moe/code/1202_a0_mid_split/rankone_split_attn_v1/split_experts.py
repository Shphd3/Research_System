"""Token-local Q/O adapters, routing and sampled attention diagnostics."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class LeafDelta(nn.Module):
    """A zero-initialized full matrix, or a zero-initialized BA update."""

    def __init__(self, n_in: int, n_out: int, rank):
        super().__init__()
        if rank == "full":
            self.weight = nn.Parameter(torch.zeros(n_out, n_in))
        else:
            if not isinstance(rank, int) or not 1 <= rank <= min(n_in, n_out):
                raise ValueError("leaf rank must be 'full' or a valid positive dimension")
            self.a = nn.Parameter(torch.empty(rank, n_in))
            self.b = nn.Parameter(torch.zeros(n_out, rank))
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        if hasattr(self, "weight"):
            return F.linear(x, self.weight)
        return F.linear(F.linear(x, self.a), self.b)

    def selected_rows(self, x):
        """Keep the GEMM shape independent of how many later tokens take this leaf."""
        if not x.shape[0]:
            return self(x)
        tile = 256 if x.is_cuda else 32
        outputs = []
        for part in x.split(tile):
            padded = F.pad(part, (0, 0, 0, tile - len(part)))
            outputs.append(self(padded)[:len(part)])
        return torch.cat(outputs)

    def left_basis(self, full_probe_rank: int):
        """Active left space of BA. A bounded power sketch is used for full matrices."""
        with torch.autocast(device_type=next(self.parameters()).device.type, enabled=False):
            if hasattr(self, "weight"):
                w = self.weight.float()
                # Deterministic cosine probes; keep full-rank controls inexpensive.
                k = min(full_probe_rank, *w.shape)
                rows = torch.arange(w.shape[1], device=w.device, dtype=w.dtype) + 0.5
                cols = torch.arange(k, device=w.device, dtype=w.dtype)
                probe = (math.pi * rows[:, None] * cols / w.shape[1]).cos()
                with torch.no_grad():
                    y = w @ probe
                    probe = w.T @ F.normalize(y, dim=0)
                compact = w @ F.normalize(probe, dim=0)
            else:
                a, b = self.a.float(), self.b.float()
                # range(B A A^T) = range(B A), with no [d_out,d_in] materialization.
                compact = b @ (a @ a.T)
            # Select independent columns in a detached SVD coordinate system.
            # Differentiating QR on those columns avoids undefined SVD gradients
            # at repeated or initially zero singular values.
            with torch.no_grad():
                _, s, vt = torch.linalg.svd(compact.detach(), full_matrices=False)
                keep = s > (s[0] * (max(compact.shape) * torch.finfo(s.dtype).eps))
                vectors = vt[keep].T
            if not vectors.shape[1]:
                return compact[:, :0]
            return torch.linalg.qr(compact @ vectors, mode="reduced").Q


class TokenRouter(nn.Module):
    def __init__(self, d_model: int, cfg: dict):
        super().__init__()
        self.count = int(cfg.get("num_experts", 4))
        self.mode = cfg.get("router_mode", "annealed_gate")
        self.top_k = int(cfg.get("top_k", 1))
        self.hard_after = int(cfg.get("hard_after_steps", 1000))
        self.anneal_steps = int(cfg.get("anneal_steps", self.hard_after))
        self.t_start = float(cfg.get("temperature_start", 2.0))
        self.t_end = float(cfg.get("temperature_end", 0.5))
        self.seed = int(cfg.get("random_seed", 1729))
        if not 1 <= self.top_k <= self.count or self.hard_after < 0 or self.anneal_steps < 0:
            raise ValueError("invalid expert count, top_k or annealing schedule")
        if min(self.t_start, self.t_end) <= 0:
            raise ValueError("router temperatures must be positive")
        if self.mode not in {"annealed_gate", "readout_only", "oracle", "random_fixed"}:
            raise ValueError(f"unsupported router_mode {self.mode!r}")
        if self.mode in {"annealed_gate", "readout_only"}:
            self.down = nn.Linear(d_model, 8, bias=False)
            self.up = nn.Linear(8, self.count, bias=True)
            nn.init.zeros_(self.up.bias)

    def forward(self, x, input_ids, family_id, step):
        b, s, _ = x.shape
        if self.mode in {"oracle", "random_fixed"}:
            if self.mode == "oracle":
                if family_id is None:
                    raise ValueError("oracle routing requires a causal external family_id [B] or [B,S]")
                ids = torch.as_tensor(family_id, device=x.device)
                if ids.shape == (b,):
                    ids = ids[:, None].expand(b, s)
                if ids.shape != (b, s) or ids.is_floating_point():
                    raise ValueError("family_id must contain integer labels of shape [B] or [B,S]")
            else:
                # A deterministic token-to-expert map, shared by all workers.
                # Hashing works for B=1 and never looks at the suffix.
                ids = (input_ids.long() ^ self.seed) % 2147483647
                ids = ((ids ^ (ids >> 16)) * 73244475) % 2147483647
                ids = ((ids ^ (ids >> 16)) * 73244475) % 2147483647 % self.count
            weights = F.one_hot(ids.long(), self.count).float()
            return weights, weights.bool(), weights.new_zeros(())

        # Ignore BOS content explicitly. Each remaining row sees its own causal state.
        features = torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:]), dim=1)
        frac = min(max(float(step) / max(1, self.anneal_steps), 0.0), 1.0)
        temperature = self.t_start * (self.t_end / self.t_start) ** frac
        logits = self.up(torch.tanh(self.down(features))).float()
        probabilities = (logits / temperature).softmax(-1)
        top = probabilities.topk(self.top_k, dim=-1).indices
        selected = torch.zeros_like(probabilities, dtype=torch.bool).scatter_(-1, top, True)
        p = probabilities[:, 1:]
        if p.numel():
            load = selected[:, 1:].float().mean((0, 1)) / self.top_k
            balance = self.count * (load.detach() * p.mean((0, 1))).sum()
        else:
            balance = probabilities.sum() * 0.0
        if step < self.hard_after:
            return probabilities, None, balance
        selected_prob = probabilities * selected
        hard = selected_prob / selected_prob.sum(-1, keepdim=True)
        # Forward: only top-k weights. Backward: selected paths have router
        # gradients even when k=1 (a normalized singleton is otherwise constant).
        weights = hard.detach() + (probabilities - probabilities.detach()) * selected
        return weights, selected, balance


class HierQOExperts(nn.Module):
    def __init__(self, hidden: int, q_width: int, cfg: dict):
        super().__init__()
        self.router = TokenRouter(hidden, cfg)
        rank = cfg.get("rank", 8)
        self.q_leaves = nn.ModuleList(LeafDelta(hidden, q_width, rank) for _ in range(self.router.count))
        self.o_leaves = nn.ModuleList(LeafDelta(q_width, hidden, rank) for _ in range(self.router.count))
        self.full_probe_rank = int(cfg.get("full_probe_rank", 4))
        if self.full_probe_rank < 1:
            raise ValueError("full_probe_rank must be positive")
        self.ortho_weight = float(cfg.get("ortho_loss_weight", 0.0))

    @staticmethod
    def mix(x, leaves, weights, selected):
        """Execute each hard expert on its selected token rows, including empty slices."""
        flat = x.reshape(-1, x.shape[-1])
        weights = weights.flatten(0, 1)
        if selected is None:
            result = None
            for i, leaf in enumerate(leaves):
                delta = leaf(flat)
                term = delta * weights[:, i:i+1].to(delta.dtype)
                result = term if result is None else result + term
        else:
            chosen = selected.flatten(0, 1)
            result = None
            for i, leaf in enumerate(leaves):
                rows = chosen[:, i].nonzero(as_tuple=True)[0]
                delta = leaf.selected_rows(flat.index_select(0, rows))
                delta = delta * weights[rows, i:i+1].to(delta.dtype)
                if result is None:
                    result = delta.new_zeros((flat.shape[0], delta.shape[1]))
                # Empty matmuls stay in autograd with exactly zero gradients.
                result = result.index_add(0, rows, delta)
        return result.view(*x.shape[:2], -1)

    def geometry(self):
        """Ordered-pair overlap sum for Q and O, plus rank-normalized monitor."""
        penalty = next(self.q_leaves[0].parameters()).reshape(-1)[:0].sum().float()
        normalized = []
        with torch.autocast(device_type=penalty.device.type, enabled=False):
            for leaves in (self.q_leaves, self.o_leaves):
                bases = [leaf.left_basis(self.full_probe_rank) for leaf in leaves]
                for i, u in enumerate(bases):
                    for v in bases[i + 1:]:
                        dim = min(u.size(1), v.size(1))
                        if dim:
                            cross = ((u.T @ v) ** 2).sum()
                            penalty = penalty + 2 * cross
                            normalized.append(cross.detach() / dim)
        return penalty, torch.stack(normalized).mean() if normalized else None


@torch.no_grad()
def cache_metrics(key):
    """On the first sequence, sample up to 32 positions; keep every KV channel."""
    with torch.autocast(device_type=key.device.type, enabled=False):
        sampled = torch.linspace(0, key.shape[2]-1, min(32, key.shape[2]), device=key.device).long()
        x = key[0].index_select(1, sampled).transpose(0, 1).flatten(1).float()
        singular = torch.linalg.svdvals(x)
        energy = singular.square()
        if not bool(energy.sum() > 0):
            return {"k_top1_energy": 0., "k_erank": 0.}
        p = singular / singular.sum()
        return {"k_top1_energy": float(energy[0] / energy.sum()),
                "k_erank": float(torch.exp(-torch.special.xlogy(p, p).sum()))}


@torch.no_grad()
def position_metrics(q, k):
    """BOS/non-BOS key mass for the same non-BOS queries; never allocate S by S."""
    s = q.size(2)
    if s < 2:
        return {}
    with torch.autocast(device_type=q.device.type, enabled=False):
        positions = torch.linspace(1, s - 1, min(16, s - 1), device=q.device).long()
        heads = torch.linspace(0, q.size(1)-1, min(4, q.size(1)), device=q.device).long()
        queries = q[0].index_select(0, heads).index_select(1, positions).float()
        keys = k[0].index_select(0, heads // (q.size(1) // k.size(1))).float()
        scores = (queries @ keys.transpose(1, 2)) / math.sqrt(q.size(-1))
        future = torch.arange(s, device=q.device) > positions[:, None]
        probs = scores.masked_fill(future, -torch.inf).softmax(-1)
        return {"attention_bos_mass": float(probs[:, :, 0].mean()),
                "attention_nonbos_mass": float(probs[:, :, 1:].sum(-1).mean())}


@torch.no_grad()
def router_metrics(weights):
    if weights.shape[1] < 2:
        return {}
    p = weights[:, 1:].detach().float().mean((0, 1))
    return {"router_entropy": float(-torch.special.xlogy(p, p).sum()),
            "router_load": p.tolist()}
