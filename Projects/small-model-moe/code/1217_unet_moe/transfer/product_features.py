import math

import torch
import torch.nn.functional as F

_FLOAT_DTYPES = (torch.float32, torch.float64)
_MODES = ("product", "sum", "content")
_CONTENT_DIM = 32
_CONTEXT_DIM = 16
_KEY_DIM = _CONTEXT_DIM * _CONTENT_DIM


def _check_tensor(x: torch.Tensor, name: str) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name} must have dtype float32 or float64, got {x.dtype}")


def _check_keep(keep: int) -> None:
    if isinstance(keep, bool) or not isinstance(keep, int):
        raise TypeError(f"keep must be an int, got {type(keep).__name__}")
    if keep < 1 or keep > _KEY_DIM:
        raise ValueError(f"keep must be in [1, {_KEY_DIM}], got {keep}")


def make_key(
    content: torch.Tensor,
    context: torch.Tensor,
    mode: str = "product",
    keep: int = 192,
) -> torch.Tensor:
    _check_tensor(content, "content")
    _check_tensor(context, "context")
    if content.ndim != 2 or content.shape[1] != _CONTENT_DIM:
        raise ValueError(
            f"content must have shape [B, {_CONTENT_DIM}], got {tuple(content.shape)}"
        )
    if context.ndim != 2 or context.shape[1] != _CONTEXT_DIM:
        raise ValueError(
            f"context must have shape [B, {_CONTEXT_DIM}], got {tuple(context.shape)}"
        )
    if content.shape[0] != context.shape[0]:
        raise ValueError(
            f"content and context batch sizes must match, got {content.shape[0]} and {context.shape[0]}"
        )
    if content.dtype != context.dtype:
        raise ValueError(
            f"content and context dtypes must match, got {content.dtype} and {context.dtype}"
        )
    if content.device != context.device:
        raise ValueError(
            f"content and context devices must match, got {content.device} and {context.device}"
        )
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    _check_keep(keep)

    batch = content.shape[0]
    v = F.layer_norm(content, (content.shape[-1],))
    if mode == "content":
        raw = v.repeat(1, _CONTEXT_DIM)
    else:
        u = F.layer_norm(context, (context.shape[-1],))
        if mode == "product":
            raw = (u[:, :, None] * v[:, None, :]).reshape(batch, _KEY_DIM)
        else:
            raw = F.gelu((u[:, :, None] + v[:, None, :]) / math.sqrt(2.0)).reshape(
                batch, _KEY_DIM
            )

    if keep < _KEY_DIM:
        _, idx = torch.topk(raw.abs(), k=keep, dim=-1)
        kept = torch.zeros_like(raw).scatter(-1, idx, raw.gather(-1, idx))
    else:
        kept = raw

    norm_sq = (kept * kept).sum(dim=-1, keepdim=True)
    nonzero = norm_sq > 0
    safe_norm = torch.where(nonzero, norm_sq, kept.new_ones(())).sqrt()
    return torch.where(nonzero, kept / safe_norm, kept.new_zeros(()))


def read_delta(
    key: torch.Tensor,
    bank: torch.Tensor,
    decoder: torch.Tensor,
    sparse: bool = False,
    keep: int = 192,
) -> torch.Tensor:
    _check_tensor(key, "key")
    _check_tensor(bank, "bank")
    _check_tensor(decoder, "decoder")
    if key.ndim != 2 or key.shape[1] != _KEY_DIM:
        raise ValueError(
            f"key must have shape [B, {_KEY_DIM}], got {tuple(key.shape)}"
        )
    if bank.ndim != 2 or bank.shape != (_KEY_DIM, _CONTENT_DIM):
        raise ValueError(
            f"bank must have shape ({_KEY_DIM}, {_CONTENT_DIM}), got {tuple(bank.shape)}"
        )
    if decoder.ndim != 2 or decoder.shape[1] != _CONTENT_DIM:
        raise ValueError(
            f"decoder must have shape [C, {_CONTENT_DIM}], got {tuple(decoder.shape)}"
        )
    if bank.dtype != key.dtype or decoder.dtype != key.dtype:
        raise ValueError(
            f"key, bank, and decoder dtypes must match, got {key.dtype}, {bank.dtype}, {decoder.dtype}"
        )
    if bank.device != key.device or decoder.device != key.device:
        raise ValueError(
            f"key, bank, and decoder devices must match, got {key.device}, {bank.device}, {decoder.device}"
        )
    if not isinstance(sparse, bool):
        raise TypeError(f"sparse must be a bool, got {type(sparse).__name__}")
    _check_keep(keep)

    norm_decoder = F.normalize(decoder, p=2.0, dim=-1)
    if sparse:
        _, idx = torch.topk(key.abs(), k=keep, dim=-1)
        vals = key.gather(-1, idx)
        selected = bank[idx]
        hidden = torch.bmm(vals.unsqueeze(1), selected).squeeze(1)
    else:
        hidden = key @ bank
    return hidden @ norm_decoder.T


@torch.no_grad()
def normalized_step_(
    bank: torch.Tensor,
    lr_scale: torch.Tensor,
    gain: float,
    batch: int,
    shrink: float = 0.0,
) -> torch.Tensor:
    _check_tensor(bank, "bank")
    if bank.ndim != 2 or bank.shape != (_KEY_DIM, _CONTENT_DIM):
        raise ValueError(
            f"bank must have shape ({_KEY_DIM}, {_CONTENT_DIM}), got {tuple(bank.shape)}"
        )
    if not bank.requires_grad or not bank.is_leaf:
        raise ValueError("bank must be a leaf tensor with requires_grad=True")
    if bank.grad is None:
        raise ValueError("bank.grad must not be None")
    if (
        bank.grad.shape != bank.shape
        or bank.grad.dtype != bank.dtype
        or bank.grad.device != bank.device
    ):
        raise ValueError("bank.grad must match bank shape, dtype, and device")

    _check_tensor(lr_scale, "lr_scale")
    if lr_scale.numel() != 1:
        raise ValueError(f"lr_scale must have exactly 1 element, got {lr_scale.numel()}")
    if lr_scale.device != bank.device:
        raise ValueError(
            f"lr_scale and bank devices must match, got {lr_scale.device} and {bank.device}"
        )

    if isinstance(gain, bool) or not isinstance(gain, (int, float)):
        raise TypeError(f"gain must be a real number, got {type(gain).__name__}")
    if not math.isfinite(gain) or gain < 0.0:
        raise ValueError(f"gain must be finite and >= 0, got {gain}")

    if isinstance(batch, bool) or not isinstance(batch, int):
        raise TypeError(f"batch must be an int, got {type(batch).__name__}")
    if batch <= 0:
        raise ValueError(f"batch must be > 0, got {batch}")

    if isinstance(shrink, bool) or not isinstance(shrink, (int, float)):
        raise TypeError(f"shrink must be a real number, got {type(shrink).__name__}")
    if not math.isfinite(shrink) or shrink < 0.0:
        raise ValueError(f"shrink must be finite and >= 0, got {shrink}")

    scale = lr_scale.reshape(()).to(dtype=bank.dtype)
    bank.mul_(1.0 - float(shrink) * scale)
    bank.addcmul_(bank.grad, float(gain * batch) * scale, value=-1.0)
    return bank
