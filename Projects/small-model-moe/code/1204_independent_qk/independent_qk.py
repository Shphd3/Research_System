"""Two causal attention maps with independent hard Q/K feature-group routing."""
import torch
from torch import nn
from torch.nn import functional as F


class RoutedProjection(nn.Module):
    def __init__(self, hidden, width, scale, cfg):
        super().__init__()
        groups = cfg["groups"]
        self.encoder = nn.Linear(width, cfg["expansion"] * width, bias=False)
        self.experts = nn.ModuleList(nn.Linear(hidden, width, bias=False) for _ in range(groups))
        self.top = cfg["top_features"]
        for expert in self.experts:
            nn.init.normal_(expert.weight, std=scale)

    def route(self, projected):
        values, indices = F.relu(self.encoder(projected)).topk(self.top, dim=-1)
        size = self.encoder.out_features // len(self.experts)
        scores = values.float().new_zeros((*values.shape[:-1], len(self.experts)))
        scores.scatter_add_(-1, indices // size, values.float().square())
        probs = scores.softmax(dim=-1)
        return probs.max(dim=-1)

    def forward(self, x, signal):
        gate, ids = self.route(signal)
        flat = x.flatten(0, 1)
        selected = ids.flatten()
        out = x.new_zeros((flat.size(0), self.experts[0].out_features), dtype=signal.dtype)
        for i, expert in enumerate(self.experts):
            rows = (selected == i).nonzero().flatten()
            # Empty slices preserve zero derivatives and the same DDP hooks.
            delta = expert(flat.index_select(0, rows))
            out = out.index_add(0, rows, delta.to(out.dtype))
        return out.view(*x.shape[:2], -1), gate, ids


class IndependentAttention(nn.Module):
    def __init__(self, native, c, cfg):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = native.q, native.k, native.v, native.o
        self.q_norm, self.k_norm = native.qnorm, native.knorm
        self.nq, self.nk, self.d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.q_side = RoutedProjection(c.hidden_size, self.nq*self.d, c.initializer_range, cfg)
        self.k_side = RoutedProjection(c.hidden_size, self.nk*self.d, c.initializer_range, cfg)
        with torch.no_grad():
            self.o_proj.weight.mul_(0.5)

    def heads(self, tensor, n):
        return tensor.unflatten(-1, (n, self.d)).transpose(1, 2)

    def position(self, tensor, norm, n, cos, sin):
        x = norm(tensor.unflatten(-1, (n, self.d))).transpose(1, 2)
        a,b = x.chunk(2,dim=-1)
        return x*cos + torch.cat((-b,a),dim=-1)*sin

    @staticmethod
    def residual(full, projection):
        if projection.rank == 0:
            return full
        basis = projection.u.to(full.dtype)
        return full - (full @ basis) @ basis.T

    def attention(self,q,k,v):
        repeats = self.nq//self.nk
        return F.scaled_dot_product_attention(q,k.repeat_interleave(repeats,1),
            v.repeat_interleave(repeats,1),is_causal=True,dropout_p=0.)

    def forward(self,x,cos,sin, *, collect=False, duplicate_shared=False):
        q,k,v = self.q_proj(x), self.k_proj(x), self.heads(self.v_proj(x),self.nk)
        qs = self.position(q,self.q_norm,self.nq,cos,sin)
        ks = self.position(k,self.k_norm,self.nk,cos,sin)
        shared = self.attention(qs,ks,v)
        if duplicate_shared:
            specialized=shared
            routes=None
        else:
            qx,qg,qi=self.q_side(x,self.residual(q,self.q_proj))
            kx,kg,ki=self.k_side(x,self.residual(k,self.k_proj))
            qu=self.position(qx,self.q_norm,self.nq,cos,sin)*qg[:,None,:,None].to(qx.dtype)
            ku=self.position(kx,self.k_norm,self.nk,cos,sin)*kg[:,None,:,None].to(kx.dtype)
            specialized=self.attention(qu,ku,v)
            routes=(qi,ki) if collect else None
        return self.o_proj((shared+specialized).transpose(1,2).flatten(2)),routes
