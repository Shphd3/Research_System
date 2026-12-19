import math
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("support", "global", "fine", "dot")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class SplitProjection(nn.Module):
    """Split a bias-free multi-head linear projection into independent coarse and fine parameters."""

    def __init__(self, proj: nn.Linear, heads: int, cut: int) -> None:
        super().__init__()
        if not isinstance(proj, nn.Linear):
            raise ValueError(f"proj must be nn.Linear, got {type(proj).__name__}")
        if proj.bias is not None:
            raise ValueError("proj must have bias=None")
        if not _is_int(heads) or heads < 1:
            raise ValueError(f"heads must be a positive int, got {heads!r}")
        if proj.out_features % heads != 0:
            raise ValueError(f"out_features={proj.out_features} must be divisible by heads={heads}")
        head_dim = proj.out_features // heads
        if not _is_int(cut) or not (0 < cut < head_dim):
            raise ValueError(f"cut must satisfy 0 < cut < {head_dim}, got {cut!r}")

        self.heads = heads
        self.cut = cut
        self._head_dim = head_dim

        w = proj.weight.detach().reshape(heads, head_dim, proj.in_features)
        coarse_w = w[:, :cut, :].reshape(heads * cut, proj.in_features).clone()
        fine_w = w[:, cut:, :].reshape(heads * (head_dim - cut), proj.in_features).clone()

        self.coarse = nn.Parameter(coarse_w)
        self.fine = nn.Parameter(fine_w)

    def forward(self, xc: torch.Tensor, xf: torch.Tensor) -> torch.Tensor:
        if xc.shape != xf.shape:
            raise ValueError(f"xc and xf shapes must match, got {tuple(xc.shape)} and {tuple(xf.shape)}")
        B, T, _ = xc.shape
        yc = F.linear(xc, self.coarse).reshape(B, T, self.heads, self.cut)
        yf = F.linear(xf, self.fine).reshape(B, T, self.heads, self._head_dim - self.cut)
        return torch.cat((yc, yf), dim=-1).reshape(B, T, self.heads * self._head_dim)


def attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cut: int,
    mode: str,
    floor: float = 0.125,
    trace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal attention combining coarse and fine QK scores under a single global softmax."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4D tensors, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if q.shape != k.shape:
        raise ValueError(f"q and k shapes must match, got {tuple(q.shape)} and {tuple(k.shape)}")
    B, H, T, d = q.shape
    if v.shape[:3] != (B, H, T):
        raise ValueError(f"v leading shape must match {(B, H, T)}, got {tuple(v.shape[:3])}")
    if T < 1:
        raise ValueError(f"sequence length T must be >= 1, got {T}")
    if not _is_int(cut) or not (0 < cut < d):
        raise ValueError(f"cut must satisfy 0 < cut < {d}, got {cut!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if isinstance(floor, bool) or not isinstance(floor, (int, float)):
        raise ValueError(f"floor must be a real number in (0, 1], got {floor!r}")
    floor_f = float(floor)
    if not math.isfinite(floor_f) or not (0.0 < floor_f <= 1.0):
        raise ValueError(f"floor must be finite in (0, 1], got {floor!r}")

    work_dtype = (
        torch.float64
        if (q.dtype == torch.float64 or k.dtype == torch.float64 or v.dtype == torch.float64)
        else torch.float32
    )

    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        qf = q[..., cut:]
        kf = k[..., cut:]
        f = torch.matmul(qf, kf.transpose(-2, -1)).to(dtype=work_dtype) / math.sqrt(d - cut)

        if mode == "fine":
            logits = f
        else:
            qc = q[..., :cut]
            kc = k[..., :cut]
            c = torch.matmul(qc, kc.transpose(-2, -1)).to(dtype=work_dtype) / math.sqrt(cut)
            if mode == "support":
                log_floor = c.new_full((), math.log(floor_f))
                zero = c.new_zeros(())
                logits = f + (torch.logaddexp(c, log_floor) - torch.logaddexp(c, zero))
            elif mode == "global":
                logits = torch.logaddexp(c, f)
            else:  # mode == "dot"
                logits = c * math.sqrt(cut / d) + f * math.sqrt((d - cut) / d)

        mask = torch.ones((T, T), dtype=torch.bool, device=logits.device).triu(diagonal=1)
        logits = logits.masked_fill(mask, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        read = torch.matmul(probs.to(dtype=v.dtype), v)

    return read, (probs if trace else None)
