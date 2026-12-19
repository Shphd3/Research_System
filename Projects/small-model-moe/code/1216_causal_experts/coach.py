"""Training-only counterfactual router and operator-expert coaching objective."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .operator_memory import OperatorMemory
except ImportError:
    try:
        from operator_memory import OperatorMemory
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from operator_memory import OperatorMemory

_VALID_SCHEMES = ("posterior", "soft", "hard", "reward", "shuffle")
_OPERATOR_SCALE = 2.0
_PROB_EPS = 1e-35
_Q_MIN_TOTAL = 1e-30
_KL_Q_EPS = 1e-30


def _parse_pos_int(token: str, field: str) -> int:
    if not token or not token.isascii() or not token.isdigit() or token.startswith("0"):
        raise ValueError(f"{field} must be a positive integer without leading zeros, got {token!r}")
    return int(token)


def _parse_nonneg_int(token: str, field: str) -> int:
    if not token or not token.isascii() or not token.isdigit():
        raise ValueError(f"{field} must be a nonnegative integer, got {token!r}")
    if len(token) > 1 and token.startswith("0"):
        raise ValueError(f"{field} must not have leading zeros, got {token!r}")
    return int(token)


def parse(name: str) -> dict[str, Any]:
    """Strictly parse ``coach_{scheme}_{temp}_{router}_{expert}_{stride}_{rest}``."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    parts = name.split("_", 6)
    if len(parts) != 7 or parts[0] != "coach":
        raise ValueError(
            "name must match 'coach_{scheme}_{temp}_{router}_{expert}_{stride}_{rest}', "
            f"got {name!r}"
        )
    _, scheme, temp_s, router_s, expert_s, stride_s, rest = parts
    if scheme not in _VALID_SCHEMES:
        raise ValueError(f"scheme must be one of {_VALID_SCHEMES}, got {scheme!r}")
    temp_i = _parse_pos_int(temp_s, "temp")
    router_i = _parse_nonneg_int(router_s, "router")
    expert_i = _parse_nonneg_int(expert_s, "expert")
    if router_i == 0 and expert_i == 0:
        raise ValueError("at least one of router and expert coefficients must be positive")
    stride_i = _parse_pos_int(stride_s, "stride")
    if not rest or not rest.strip():
        raise ValueError("rest arm string must be nonempty")
    return {
        "scheme": scheme,
        "temperature": temp_i / 100.0,
        "router": router_i / 100.0,
        "expert": expert_i / 100.0,
        "stride": stride_i,
        "arm": rest,
    }


def _validate_operator_model(m: OperatorMemory) -> tuple[int, int, int]:
    if not isinstance(m, OperatorMemory):
        raise TypeError(f"m must be an OperatorMemory, got {type(m).__name__}")
    if getattr(m, "operator_init", None) not in ("unit", "free"):
        raise ValueError(
            f"force_scores requires learned unit/free OperatorMemory, got operator_init={getattr(m, 'operator_init', None)!r}"
        )
    op_a = getattr(m, "operator_a", None)
    if not isinstance(op_a, nn.Parameter):
        raise ValueError("m.operator_a must be a learned nn.Parameter")
    experts = int(m.salient_experts)
    dim_k = int(m.salient_dim)
    vocab = int(m.vocab)
    if op_a.ndim != 3 or tuple(op_a.shape) != (experts, dim_k, dim_k):
        raise ValueError(
            f"m.operator_a must have shape {(experts, dim_k, dim_k)}, got {tuple(op_a.shape)}"
        )
    if hasattr(m, "register_bank") or hasattr(m, "control_kind") or hasattr(m, "register_write"):
        raise TypeError("shared or register-bank OperatorMemory controls are not supported")
    return experts, dim_k, vocab


def force_scores(
    m: OperatorMemory,
    x: torch.Tensor,
    y: torch.Tensor,
    common: Sequence[torch.Tensor | None],
    info: Mapping[str, Any],
    indices: torch.Tensor,
    train_bank: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute counterfactual per-expert next-token log-probs ``scores [S, E]`` and prefix ``q [S, E]``.

    Gradients through ``scores`` flow solely into ``m.operator_a`` when ``train_bank=True``,
    and nowhere when ``train_bank=False``. ``q`` remains differentiable with respect to
    ``info['r'][..., 1:]``.
    """
    experts, dim_k, vocab = _validate_operator_model(m)
    if not isinstance(train_bank, bool):
        raise TypeError(f"train_bank must be a bool, got {type(train_bank).__name__}")

    if not isinstance(x, torch.Tensor) or x.dtype != torch.long or x.ndim != 2:
        raise ValueError("x must be a 2D torch.long tensor")
    if not isinstance(y, torch.Tensor) or y.dtype != torch.long or y.ndim != 2:
        raise ValueError("y must be a 2D torch.long tensor")
    if x.shape != y.shape:
        raise ValueError(f"x and y must have identical shapes, got {tuple(x.shape)} vs {tuple(y.shape)}")
    if x.device != y.device:
        raise ValueError(f"x device {x.device} does not match y device {y.device}")

    if not isinstance(indices, torch.Tensor) or indices.dtype != torch.long or indices.ndim != 1:
        raise ValueError("indices must be a 1D torch.long tensor")
    if indices.device != x.device:
        raise ValueError(f"indices device {indices.device} does not match x device {x.device}")

    bsz, seq_len = x.shape
    total = bsz * seq_len
    if total == 0:
        raise ValueError("x and y must be nonempty")
    if indices.device.type == "cpu" and indices.numel() > 0:
        min_idx = int(indices.min().item())
        max_idx = int(indices.max().item())
        if min_idx < 0 or max_idx >= total:
            raise IndexError(f"indices out of bounds [0, {total - 1}], got [{min_idx}, {max_idx}]")

    if len(common) != 3:
        raise ValueError(f"common must be a 3-tuple (base, gate, addr), got len={len(common)}")
    base_lp, gate, addr = common
    if not isinstance(base_lp, torch.Tensor) or tuple(base_lp.shape) != (bsz, seq_len, vocab):
        raise ValueError(f"common[0] must have shape {(bsz, seq_len, vocab)}")
    if (gate is None) != (addr is None):
        raise ValueError("common[1] (gate) and common[2] (addr) must either both be None or both Tensors")
    if gate is not None:
        assert addr is not None
        if gate.ndim != 3 or tuple(gate.shape[:2]) != (bsz, seq_len):
            raise ValueError(f"common[1] gate has unexpected shape {tuple(gate.shape)}")
        parts = gate.shape[-1] - 1
        if addr.ndim != 4 or tuple(addr.shape) != (bsz, parts, seq_len, seq_len):
            raise ValueError(
                f"common[2] addr must have shape {(bsz, parts, seq_len, seq_len)}, got {tuple(addr.shape)}"
            )

    u_full = info.get("u")
    r_full = info.get("r")
    if not isinstance(u_full, torch.Tensor) or tuple(u_full.shape) != (bsz, seq_len, dim_k):
        raise ValueError(f"info['u'] must have shape {(bsz, seq_len, dim_k)}")
    if not isinstance(r_full, torch.Tensor) or tuple(r_full.shape) != (bsz, seq_len, experts + 1):
        raise ValueError(f"info['r'] must have shape {(bsz, seq_len, experts + 1)}")

    num_sel = indices.shape[0]
    device = x.device
    b_idx = torch.div(indices, seq_len, rounding_mode="floor")
    t_idx = indices - b_idx * seq_len

    # Differentiable prefix conditional expert distribution q [S, E] in FP32.
    with torch.autocast(device_type=device.type, enabled=False):
        r_sel = r_full[b_idx, t_idx].float()  # [S, E + 1]
        r_exp = r_sel[:, 1:]  # [S, E]
        c_raw = r_exp.sum(dim=-1, keepdim=True)  # [S, 1]
        positive = c_raw > _Q_MIN_TOTAL
        safe_denom = torch.where(positive, c_raw, torch.ones_like(c_raw))
        uniform = torch.full_like(r_exp, 1.0 / float(experts))
        q = torch.where(positive, r_exp / safe_denom, uniform)

    # Counterfactual scores [S, E]: detach everything except m.operator_a (when train_bank=True).
    c_sel = c_raw.detach()  # [S, 1] FP32
    u_sel = u_full.detach()[b_idx, t_idx].float()  # [S, K] FP32
    base_sel = base_lp.detach()[b_idx, t_idx].float()  # [S, V] FP32
    y_sel = y[b_idx, t_idx]  # [S] long
    u_table = m.salient_u.detach()  # [V, K]

    grad_scores = train_bank and torch.is_grad_enabled()
    with torch.set_grad_enabled(grad_scores):
        op_a = m.operator_a if train_bank else m.operator_a.detach()
        a_mat = op_a.permute(1, 0, 2).reshape(dim_k, experts * dim_k)  # [K, E*K]
        latent = (
            torch.matmul(u_sel.to(dtype=a_mat.dtype), a_mat)
            .float()
            .reshape(num_sel, experts, dim_k)
        )  # [S, E, K] FP32
        scaled = c_sel.unsqueeze(1) * latent  # [S, E, K] FP32
        delta = (
            _OPERATOR_SCALE
            * torch.matmul(
                scaled.reshape(num_sel * experts, dim_k).to(dtype=u_table.dtype),
                u_table.T,
            )
            .float()
            .reshape(num_sel, experts, vocab)
        )  # [S, E, V] FP32

        with torch.autocast(device_type=device.type, enabled=False):
            edited_lp = (base_sel.unsqueeze(1) + delta).log_softmax(dim=-1)  # [S, E, V] FP32
            y_gather = y_sel[:, None, None].expand(num_sel, experts, 1)
            b_target = edited_lp.gather(-1, y_gather).squeeze(-1)  # [S, E] FP32

            if gate is None or gate.shape[-1] <= 1:
                scores = b_target
            else:
                assert addr is not None
                with torch.no_grad():
                    gate_sel = gate.detach()[b_idx, t_idx].float()  # [S, 1 + M]
                    log_g0 = gate_sel[:, 0].clamp_min(_PROB_EPS).log()  # [S]
                    log_gm = gate_sel[:, 1:].clamp_min(_PROB_EPS).log()  # [S, M]

                    # Zero-copy permute view [B, T, M, T] -> materialize only [S, M, T].
                    addr_sel = addr.detach().permute(0, 2, 1, 3)[b_idx, t_idx].float()
                    match = x[b_idx].eq(y_sel.unsqueeze(-1))  # [S, T]
                    prob = (addr_sel * match.unsqueeze(1)).sum(dim=-1)  # [S, M]
                    mem_lp = prob.clamp_min(_PROB_EPS).log().masked_fill(
                        prob <= 0.0, float("-inf")
                    )
                    copy_logprob = torch.logsumexp(log_gm + mem_lp, dim=-1)  # [S]

                pub_weighted = log_g0.unsqueeze(-1) + b_target  # [S, E]
                scores = torch.logaddexp(pub_weighted, copy_logprob.unsqueeze(-1))  # [S, E]

    return scores, q


def terms(
    scores: torch.Tensor,
    q: torch.Tensor,
    scheme: str,
    temperature: float,
) -> dict[str, torch.Tensor]:
    """Compute unreduced ``router [S]``, ``expert [S]``, and detached ``teacher [S, E]``."""
    if scheme not in _VALID_SCHEMES:
        raise ValueError(f"scheme must be one of {_VALID_SCHEMES}, got {scheme!r}")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ValueError(f"temperature must be a positive finite float, got {temperature!r}")
    if not isinstance(scores, torch.Tensor) or scores.ndim != 2 or scores.shape[1] < 1:
        raise ValueError("scores must be a 2D tensor with E >= 1")
    if not isinstance(q, torch.Tensor) or q.shape != scores.shape:
        raise ValueError(f"q must match scores shape {tuple(scores.shape)}")
    if q.device != scores.device:
        raise ValueError(f"q device {q.device} does not match scores device {scores.device}")

    temp = float(temperature)
    num_sel, experts = scores.shape
    with torch.autocast(device_type=scores.device.type, enabled=False):
        scores_f = scores.float()
        q_f = q.float()
        scores_det = scores_f.detach()
        q_det = q_f.detach()

        if scheme in ("soft", "reward"):
            teacher = torch.softmax(scores_det / temp, dim=-1)
        elif scheme == "shuffle":
            teacher = torch.softmax(scores_det / temp, dim=-1)
            if num_sel > 1:
                teacher = torch.roll(teacher, shifts=1, dims=0)
        elif scheme == "posterior":
            has_pos = (q_det > 0.0).any(dim=-1, keepdim=True)
            log_q = q_det.clamp_min(_PROB_EPS).log().masked_fill(q_det <= 0.0, float("-inf"))
            post_logits = torch.where(has_pos, scores_det / temp + log_q, scores_det / temp)
            teacher = torch.softmax(post_logits, dim=-1)
        else:  # "hard"
            if num_sel == 0:
                teacher = torch.empty((0, experts), dtype=torch.float32, device=scores.device)
            else:
                best = scores_det.argmax(dim=-1)
                teacher = F.one_hot(best, num_classes=experts).to(dtype=torch.float32)

        teacher = teacher.detach()

        if scheme == "reward":
            router = -(q_f * scores_det).sum(dim=-1)
        else:
            p_pos = teacher > 0.0
            p_safe = torch.where(p_pos, teacher, torch.ones_like(teacher))
            p_log_p = torch.where(p_pos, teacher * p_safe.log(), torch.zeros_like(teacher))
            q_safe = q_f.clamp_min(_KL_Q_EPS)
            router = (p_log_p - teacher * q_safe.log()).sum(dim=-1)

        expert = -(teacher * scores_f).sum(dim=-1)

    return {
        "router": router,
        "expert": expert,
        "teacher": teacher,
    }


def components(
    m: OperatorMemory,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: Mapping[str, Any],
    ignore_zero: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run ``m.traces(x)`` once and return untouched per-token ``losses`` plus raw scalar aux means."""
    _validate_operator_model(m)
    if not isinstance(ignore_zero, bool):
        raise TypeError(f"ignore_zero must be a bool, got {type(ignore_zero).__name__}")
    if not isinstance(x, torch.Tensor) or x.dtype != torch.long or x.ndim != 2:
        raise ValueError("x must be a 2D torch.long tensor")
    if not isinstance(y, torch.Tensor) or y.dtype != torch.long or y.ndim != 2:
        raise ValueError("y must be a 2D torch.long tensor")
    if x.shape != y.shape or x.device != y.device:
        raise ValueError("x and y must have identical shape and device")

    scheme = cfg["scheme"]
    if scheme not in _VALID_SCHEMES:
        raise ValueError(f"cfg['scheme'] must be one of {_VALID_SCHEMES}, got {scheme!r}")
    temperature = cfg["temperature"]
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ValueError(f"cfg['temperature'] must be a positive finite float, got {temperature!r}")

    stride = cfg["stride"]
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"cfg['stride'] must be a positive int, got {stride!r}")
    router_w = cfg["router"]
    expert_w = cfg["expert"]
    if (
        isinstance(router_w, bool)
        or not isinstance(router_w, (int, float))
        or not math.isfinite(float(router_w))
        or float(router_w) < 0.0
    ):
        raise ValueError(f"cfg['router'] must be a nonnegative finite float, got {router_w!r}")
    if (
        isinstance(expert_w, bool)
        or not isinstance(expert_w, (int, float))
        or not math.isfinite(float(expert_w))
        or float(expert_w) < 0.0
    ):
        raise ValueError(f"cfg['expert'] must be a nonnegative finite float, got {expert_w!r}")

    total = x.numel()
    if total == 0:
        raise ValueError("x and y must be nonempty")
    if total % stride != 0:
        raise ValueError(f"x.numel() ({total}) must be divisible by stride ({stride})")

    common, pred, info = m.traces(x)
    losses = -m.target(pred, x, y)

    num_sel = total // stride
    if stride == 1:
        indices = torch.arange(total, device=x.device, dtype=torch.long)
    else:
        offsets = torch.randint(0, stride, (num_sel,), device=x.device, dtype=torch.long)
        bases = torch.arange(0, total, stride, device=x.device, dtype=torch.long)
        indices = bases + offsets

    train_bank = bool(float(expert_w) > 0.0)
    scores, q = force_scores(m, x, y, common, info, indices, train_bank=train_bank)
    term_out = terms(scores, q, cfg["scheme"], cfg["temperature"])

    with torch.autocast(device_type=x.device.type, enabled=False):
        if ignore_zero:
            y_sel = y.reshape(total).index_select(0, indices)
            valid = (y_sel != 0).to(dtype=torch.float32)
            denom = valid.sum().clamp_min(1.0)
            router_loss = (term_out["router"] * valid).sum() / denom
            expert_loss = (term_out["expert"] * valid).sum() / denom
        else:
            router_loss = term_out["router"].mean()
            expert_loss = term_out["expert"].mean()

    return losses, {"router": router_loss, "expert": expert_loss}
