"""Causal intervention suite separating question write, read choice, strength, and carrier."""
from __future__ import annotations

import torch

try:
    from .operator_controls import SharedOperator
    from .operator_memory import OperatorMemory
except ImportError:
    try:
        from operator_controls import SharedOperator
        from operator_memory import OperatorMemory
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from operator_controls import SharedOperator
        from operator_memory import OperatorMemory

_MASS_EPS = 1e-30


def _is_autocast_active(device_type: str) -> bool:
    if device_type == "cpu":
        return torch.is_autocast_cpu_enabled()
    try:
        return torch.is_autocast_enabled(device_type)
    except TypeError:
        return torch.is_autocast_enabled()


def _split_route(r_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``r_t [B, E+1]`` into ``(skip [B, 1], mass [B, 1], rel [B, E])`` in FP32."""
    r_f = r_t.float()
    skip = r_f[:, :1]
    exp = r_f[:, 1:]
    mass = exp.sum(dim=-1, keepdim=True)
    positive = mass > _MASS_EPS
    safe_mass = torch.where(positive, mass, torch.ones_like(mass))
    uniform = torch.full_like(exp, 1.0 / float(exp.shape[-1]))
    rel = torch.where(positive, exp / safe_mass, uniform)
    return skip, mass, rel


def _capture_traces(
    model: OperatorMemory,
    tokens: torch.Tensor,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    dict[str, torch.Tensor | None],
]:
    captures: list[torch.Tensor] = []
    hook = model.lm_head.register_forward_hook(
        lambda _mod, _inp, out: captures.append(out.float())
    )
    try:
        public, revised, diag = model.traces(tokens)
    finally:
        hook.remove()
    if len(captures) != 1:
        raise RuntimeError(f"expected lm_head to run once during traces(), got {len(captures)}")
    return captures[0], public, revised, diag


@torch.no_grad()
def paired(
    model: OperatorMemory,
    x: torch.Tensor,
    alt: torch.Tensor,
    t: int = 33,
    first: int = 31,
) -> dict[str, torch.Tensor]:
    """Run paired question-swap causal interventions at position ``t`` on ``OperatorMemory`` or ``SharedOperator``.

    ``x`` and ``alt`` are ``[B, T]`` ``int64`` full sequences that match everywhere on ``[0, t]``
    except at position ``first`` (where every row differs), and may differ from ``t + 1`` onward.
    Preserves any active outer autocast context and returns ``dict[str, Tensor[B]]`` of ``int64``
    argmax token predictions at position ``t``.
    """
    if not isinstance(model, (OperatorMemory, SharedOperator)) or hasattr(model, "register_bank"):
        raise TypeError(
            f"model must be OperatorMemory or SharedOperator, got {type(model).__name__}"
        )
    if model.training:
        raise RuntimeError("paired() requires model in eval mode")

    if isinstance(t, bool) or not isinstance(t, int):
        raise ValueError(f"t must be an int, got {t!r}")
    if isinstance(first, bool) or not isinstance(first, int):
        raise ValueError(f"first must be an int, got {first!r}")

    if not isinstance(x, torch.Tensor) or x.dtype != torch.long or x.ndim != 2:
        raise ValueError("x must be a 2D int64 tensor")
    if not isinstance(alt, torch.Tensor) or alt.dtype != torch.long or alt.ndim != 2:
        raise ValueError("alt must be a 2D int64 tensor")
    if x.shape != alt.shape:
        raise ValueError(f"x and alt must have identical shapes, got {tuple(x.shape)} vs {tuple(alt.shape)}")
    if x.device != alt.device:
        raise ValueError(f"x device {x.device} does not match alt device {alt.device}")

    bsz, seq_len = x.shape
    if bsz < 1:
        raise ValueError("batch size must be >= 1")
    if first < 1 or first > t or t >= seq_len:
        raise ValueError(
            f"require 1 <= first <= t < T, got first={first}, t={t}, T={seq_len}"
        )

    if not torch.equal(x[:, :first], alt[:, :first]):
        raise ValueError("x and alt must be identical before position first")
    if not bool(torch.all(x[:, first] != alt[:, first]).item()):
        raise ValueError("x and alt must differ at position first for every row")
    if first + 1 <= t and not torch.equal(x[:, first + 1 : t + 1], alt[:, first + 1 : t + 1]):
        raise ValueError("x and alt must be identical on positions (first, t]")

    z_x, pub_x, rev_x, diag_x = _capture_traces(model, x)
    z_alt, pub_alt, rev_alt, diag_alt = _capture_traces(model, alt)

    u_x = diag_x.get("u")
    r_x = diag_x.get("r")
    u_alt = diag_alt.get("u")
    r_alt = diag_alt.get("r")
    if u_x is None or r_x is None or u_alt is None or r_alt is None:
        raise RuntimeError("traces() must return non-None 'u' and 'r' tensors")
    if u_x.ndim != 3 or tuple(u_x.shape[:2]) != (bsz, seq_len):
        raise ValueError(f"unexpected u shape {tuple(u_x.shape)}")
    if r_x.ndim != 3 or tuple(r_x.shape[:2]) != (bsz, seq_len) or r_x.shape[-1] < 2:
        raise ValueError(f"unexpected r shape {tuple(r_x.shape)}")

    u_tol = 1e-3 if _is_autocast_active(x.device.type) else 1e-5
    if not torch.allclose(u_x[:, :first], u_alt[:, :first], atol=u_tol, rtol=u_tol):
        raise ValueError("memory state u diverged between x and alt before position first")

    pos = torch.full((bsz,), t, device=x.device, dtype=torch.long)

    def _argmax_at_t(
        parts: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        seq: torch.Tensor,
    ) -> torch.Tensor:
        return model.distribution(parts, seq, pos=pos)[:, 0].argmax(dim=-1)

    def _replay(
        use_alt_carrier: bool,
        u_t: torch.Tensor,
        r_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if use_alt_carrier:
            seq, z_src, pub, u_base, r_base = alt, z_alt, pub_alt, u_alt, r_alt
        else:
            seq, z_src, pub, u_base, r_base = x, z_x, pub_x, u_x, r_x
        u_in = u_base.clone()
        u_in[:, t] = u_t
        r_in = r_base.clone()
        r_in[:, t] = r_t
        scores = model.revise(z_src, u_in, r_in)
        lp = scores.log_softmax(dim=-1)
        tok = _argmax_at_t((lp, pub[1], pub[2]), seq)
        return lp, tok

    u1 = u_x[:, t]
    u2 = u_alt[:, t]
    u_early = u_x[:, first - 1]

    r1 = r_x[:, t]
    r2 = r_alt[:, t]

    skip1, mass1, rel1 = _split_route(r1)
    skip2, mass2, rel2 = _split_route(r2)
    r_only_ratio = torch.cat([skip1, mass1 * rel2], dim=-1).to(dtype=r1.dtype)
    r_only_strength = torch.cat([skip2, mass2 * rel1], dim=-1).to(dtype=r1.dtype)

    orig_tok = _argmax_at_t(rev_x, x)
    alt_tok = _argmax_at_t(rev_alt, alt)

    # Verify exact replay consistency on both original and alternative branches.
    lp_orig_chk, orig_chk = _replay(False, u1, r1)
    if not torch.equal(lp_orig_chk[:, t], rev_x[0][:, t]) or not torch.equal(orig_chk, orig_tok):
        raise RuntimeError("replay mismatch on original branch")
    lp_alt_chk, alt_chk = _replay(True, u2, r2)
    if not torch.equal(lp_alt_chk[:, t], rev_alt[0][:, t]) or not torch.equal(alt_chk, alt_tok):
        raise RuntimeError("replay mismatch on alternative branch")

    return {
        "original": orig_tok,
        "alternative": alt_tok,
        "keep_memory": _replay(True, u1, r2)[1],
        "only_memory": _replay(False, u2, r1)[1],
        "early": _replay(False, u_early, r1)[1],
        "early_alt": _replay(True, u_early, r2)[1],
        "only_ratio": _replay(False, u1, r_only_ratio)[1],
        "only_carrier": _replay(True, u1, r1)[1],
        "only_strength": _replay(False, u1, r_only_strength)[1],
        "fixed_only": _replay(False, u2, r2)[1],
    }
