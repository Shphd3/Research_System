"""Fine-grained conditional residual correction after decoder attention read."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["FineRead"]

_SOURCES = frozenset({"fine", "coarse", "state", "read", "local"})
_STYLES = frozenset({"cross", "same", "add"})


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    xf = x.to(dtype=work_dtype)
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(
        dtype=orig_dtype
    )


class FineRead(nn.Module):
    """Zero-initialized conditional gated residual module attached after decoder attention O projection."""

    def __init__(
        self,
        dim: int,
        width: int,
        source: str = "fine",
        style: str = "cross",
        gain: float = 1.0,
        window: int = 8,
        stop: bool = False,
        coding: dict | None = None,
        combination: dict | None = None,
    ):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(f"width must be a positive int, got {width!r}")
        if source not in _SOURCES:
            raise ValueError(f"source must be one of {sorted(_SOURCES)}, got {source!r}")
        if style not in _STYLES:
            raise ValueError(f"style must be one of {sorted(_STYLES)}, got {style!r}")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(float(gain)):
            raise ValueError(f"gain must be a finite real number, got {gain!r}")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be a positive int, got {window!r}")
        if not isinstance(stop, bool):
            raise TypeError(f"stop must be a bool, got {type(stop).__name__}")

        self.dim = dim
        self.width = width
        self.source = source
        self.style = style
        self.gain = float(gain)
        self.window = window
        self.stop = stop

        self.value = nn.Linear(dim, width, bias=False)
        self.gate = nn.Linear(dim, width, bias=False)
        self.back = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.back.weight)
        self.combination=combination
        if combination:
            from local_basis import LocalBasis
            self.basis=LocalBasis(dim,**combination['basis'])
            self.shift=nn.Linear(dim,dim,bias=False)
            nn.init.zeros_(self.shift.weight)
            self.register_buffer('retained',torch.eye(dim))
            assert combination['site'] in ('context','query','both')
        self.coding = coding
        if coding is not None:
            assert style=="cross"
            assert coding["kind"] in ("frozen","learn","sae","pca","sample","orthogonal")
            assert 1<=coding["k"]<=width
            self.register_buffer("center",torch.zeros(dim))
            if coding["kind"]!="learn":self.value.requires_grad_(False)

    def add_phrase(self,vocab,cfg):
        from phrase import Phrase
        assert self.combination is None
        self.phrase=Phrase(self.dim,vocab,**cfg["features"])
        self.remap=nn.Linear(self.dim,self.dim,bias=False)
        nn.init.zeros_(self.remap.weight)
        self.remap_strength=cfg.get('strength',1.)
        self.remap_mix=cfg.get('mix',1.)
        self.lag=cfg.get("lag","current")
        assert self.lag in {"current","previous","both","earlier","decouple"}
        self.delivery=cfg.get("delivery","input")
        self.bridge=float(cfg.get("bridge",0.))
        assert self.delivery in {"input","value","value_gate"}
        if self.delivery!="input":assert self.lag in {"current","previous","earlier"}
        if self.lag=="decouple":
            self.remap_late=nn.Linear(self.dim,self.dim,bias=False)
            nn.init.zeros_(self.remap_late.weight)

    def adapt(self,tok,ids):
        u=self.phrase(tok.detach(),ids)
        def apply_change(z,linear):
            delta=linear(z)
            return tok*((self.remap_mix-1.)*(z.square().sum(-1,keepdim=True)>0))+self.remap_strength*delta.to(tok.dtype)
        if self.lag=="current":
            change=self.remap(u)
            return tok*(1.+(self.remap_mix-1.)*(u.square().sum(-1,keepdim=True)>0))+self.remap_strength*change.to(tok.dtype)
        # Diagnostic for a single prediction from a complete prefix. Re-encode
        # the prefix with corrections to the preceding member of a pair.
        shift=2 if self.lag=="earlier" else 1
        delayed=F.pad(u[:,shift:],(0,0,0,shift))[:,:u.shape[1]]
        out=tok+apply_change(delayed,self.remap)
        if self.lag in ("both","decouple"):
            out=out+apply_change(u,getattr(self,"remap_late",self.remap))
        return out

    def context_basis(self,tok):
        with torch.autocast(device_type=tok.device.type,enabled=False):
            key=self.basis(tok.detach())
            if self.combination['filter']:
                key=key@self.retained
                if self.combination.get('normalize',False):
                    sq=key.square().mean(-1,keepdim=True)
                    key=key*torch.rsqrt(sq+0.01)
        return key

    def shifted(self,merged,query,tok):
        spec=self.combination
        residual=self.shift(self.context_basis(tok)).float()
        def alter(x):
            return x+spec['strength']*x.detach().float().square().mean(-1,keepdim=True).sqrt()*residual
        a=alter(merged) if spec['site']!='query' else merged
        b=alter(query) if spec['site']!='context' else query
        return a,b

    def gate_input(
        self,
        f: torch.Tensor,
        c: torch.Tensor,
        x: torch.Tensor,
        r: torch.Tensor,
        tok: torch.Tensor,
    ) -> torch.Tensor:
        if self.combination is not None:
            return self.context_basis(tok)
        if self.source == "fine":
            return _rms_norm(f)
        if self.source == "coarse":
            return _rms_norm(c)
        if self.source == "state":
            return _rms_norm(x)
        if self.source == "read":
            return _rms_norm(r)

        # source == "local": causal sliding average over last `window` tokens (prefix-averaged at start)
        B, T, D = tok.shape
        orig_dtype = tok.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        t_f = tok.to(dtype=work_dtype)
        pos = torch.arange(1, T + 1, device=tok.device)
        start_idx = (pos - self.window).clamp(min=0)
        denom = (pos - start_idx).to(dtype=work_dtype).view(1, T, 1)
        cs = torch.cat((t_f.new_zeros((B, 1, D)), t_f.cumsum(dim=1)), dim=1)
        avg = (cs[:, 1:] - cs[:, start_idx]) / denom
        return _rms_norm(avg).to(dtype=orig_dtype)

    def forward(
        self,
        r: torch.Tensor,
        f: torch.Tensor,
        c: torch.Tensor,
        x: torch.Tensor,
        tok: torch.Tensor,
    ) -> torch.Tensor:
        u = self.gate_input(f, c, x, r, tok)
        v = u if self.style == "same" else _rms_norm(r)
        if self.stop:
            u = u.detach()
            v = v.detach()

        if self.coding is None:
            v_h = F.gelu(self.value(v))
        else:
            vals=self.value(v-self.center)
            z=vals.float().relu()
            k=self.coding["k"]
            if k<z.size(-1):
                entries,index=torch.topk(z,k,-1,sorted=False)
                z=torch.zeros_like(z).scatter(-1,index,entries)
            v_h=(F.normalize(z,dim=-1,eps=1e-6)*self.coding.get("norm",4.)).to(vals.dtype)
        g_h = self.gate(u)
        h = (v_h + g_h) if self.style == "add" else (v_h * g_h)
        delta = self.back(h) * self.gain
        return delta.to(dtype=r.dtype)

    @torch.no_grad()
    def project_gate_(self, basis: torch.Tensor) -> None:
        W = self.gate.weight
        if basis.ndim != 2 or basis.shape[0] != self.dim:
            raise ValueError(
                f"basis must have shape ({self.dim}, k), got {tuple(basis.shape)}"
            )
        if basis.device != W.device or basis.dtype != W.dtype:
            raise ValueError(
                f"basis ({basis.device}, {basis.dtype}) must match gate.weight ({W.device}, {W.dtype})"
            )
        if basis.shape[1] == 0:
            return
        with torch.autocast(device_type=W.device.type, enabled=False):
            W.sub_((W @ basis) @ basis.T)
            if self.combination:
                w=self.shift.weight
                w.sub_((w @ basis) @ basis.T)
