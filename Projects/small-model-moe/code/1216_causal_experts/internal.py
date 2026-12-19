from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .expert import ARMS, Predictor
    from .model import SwiGLU
except ImportError:
    try:
        from expert import ARMS, Predictor
        from model import SwiGLU
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from expert import ARMS, Predictor
        from model import SwiGLU

_NUM_EXPERTS = 4
_TOP_K = 2
_BAL_STEP = 0.001


def _parse_intra_arm(arm: str) -> tuple[str, str, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 4 or parts[0] != "intra":
        raise ValueError(
            f"arm must match 'intra_{{total|active}}_{{raw|bal}}_{{readout}}', got {arm!r}"
        )
    budget, balance, readout = parts[1], parts[2], parts[3]
    if budget not in ("total", "active"):
        raise ValueError(f"budget must be 'total' or 'active', got {budget!r}")
    if balance not in ("raw", "bal"):
        raise ValueError(f"balance must be 'raw' or 'bal', got {balance!r}")
    if readout not in ARMS:
        raise ValueError(f"unsupported readout {readout!r}; expected one of {sorted(ARMS)}")
    return budget, balance, readout


class Internal(Predictor):
    """Dense-simulated 4-expert Top-2 SwiGLU MoE on 1-based even Transformer layers.

    Initializes ``Predictor(readout, **kw)`` first so all parent backbone and readout
    parameters keep identical names and initial values under the same RNG seed.
    All added modules/parameters/buffers use the ``intra_`` prefix.
    """

    def __init__(self, arm: str, **kw) -> None:
        budget, balance, readout = _parse_intra_arm(arm)
        super().__init__(readout, **kw)
        self.arm = arm

        self.intra_budget = budget
        self.intra_balance = balance
        self.intra_readout = readout
        # 1-based even layers (2, 4, ...) -> 0-based odd indices (1, 3, ...).
        self.intra_layers: tuple[int, ...] = tuple(i for i in range(self.layers) if i % 2 == 1)
        self._intra_layer_to_idx: dict[int, int] = {
            layer_idx: moe_idx for moe_idx, layer_idx in enumerate(self.intra_layers)
        }

        num_moe = len(self.intra_layers)
        self.intra_routers = nn.ModuleList(
            [nn.Linear(self.dim, _NUM_EXPERTS, bias=False) for _ in range(num_moe)]
        )
        with torch.no_grad():
            for router in self.intra_routers:
                nn.init.normal_(router.weight, mean=0.0, std=0.02)

        if self.intra_budget == "active":
            self.intra_extra_ffns = nn.ModuleList([SwiGLU(self.dim) for _ in range(num_moe)])

        # Persistent cumulative training selection counts [num_moe_layers, 4] for both raw & bal.
        self.register_buffer(
            "intra_counts",
            torch.zeros((num_moe, _NUM_EXPERTS), dtype=torch.long),
        )
        if self.intra_balance == "bal":
            self.register_buffer(
                "intra_bias",
                torch.zeros((num_moe, _NUM_EXPERTS), dtype=torch.float32),
            )

        for layer_idx in self.intra_layers:
            hidden_dim = self.blocks[layer_idx].ffn.hidden_dim
            if hidden_dim % _NUM_EXPERTS != 0:
                raise ValueError(
                    f"FFN hidden_dim ({hidden_dim}) must be divisible by {_NUM_EXPERTS}"
                )

    def route(
        self,
        x_in: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 Top-2 expert gate weights [B, T, 4] and boolean mask [B, T, 4].

        In ``bal`` mode, ``intra_bias[moe_idx]`` shifts only Top-2 selection scores;
        mixture weights are always softmax-normalized from the unbiased raw logits
        of the two selected experts.
        """
        if isinstance(moe_idx, bool) or not isinstance(moe_idx, int):
            raise TypeError(f"moe_idx must be an int, got {type(moe_idx).__name__}")
        if not (0 <= moe_idx < len(self.intra_layers)):
            raise IndexError(f"moe_idx {moe_idx} out of range [0, {len(self.intra_layers) - 1}]")

        with torch.autocast(device_type=x_in.device.type, enabled=False):
            router = self.intra_routers[moe_idx]
            logits = F.linear(x_in.float(), router.weight.float())  # [B, T, 4]
            if self.intra_balance == "bal":
                sel_scores = logits + self.intra_bias[moe_idx].float()
            else:
                sel_scores = logits

            top2_idx = torch.topk(sel_scores, k=_TOP_K, dim=-1).indices  # [B, T, 2]
            selected = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, top2_idx, True)

            top2_raw = logits.gather(-1, top2_idx)  # [B, T, 2] unbiased raw logits
            top2_weights = torch.softmax(top2_raw, dim=-1)
            gate = torch.zeros_like(logits).scatter(-1, top2_idx, top2_weights)  # [B, T, 4]
            return gate, selected

    def _moe_ffn(
        self,
        ffn: SwiGLU,
        x_in: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dense-simulated 4-expert Top-2 SwiGLU equivalent to 4 separate expert FFNs."""
        bsz, seq_len, _ = x_in.shape
        gate, selected = self.route(x_in, moe_idx)  # [B, T, 4] FP32, [B, T, 4] bool
        hidden_dim = ffn.hidden_dim

        if self.intra_budget == "total":
            # Split H into 4 contiguous expert blocks of width H / 4.
            hid = F.silu(ffn.w_gate(x_in)) * ffn.w_up(x_in)  # [B, T, H]
            w = gate.to(dtype=hid.dtype).unsqueeze(-1)  # [B, T, 4, 1]
            weighted = (hid.reshape(bsz, seq_len, _NUM_EXPERTS, hidden_dim // _NUM_EXPERTS) * w)
            out = ffn.w_down(weighted.reshape(bsz, seq_len, hidden_dim))
        else:
            # Experts 0,1 from original FFN (width H/2 each); experts 2,3 from extra FFN.
            extra_ffn = self.intra_extra_ffns[moe_idx]
            hid01 = F.silu(ffn.w_gate(x_in)) * ffn.w_up(x_in)  # [B, T, H]
            w01 = gate[..., :2].to(dtype=hid01.dtype).unsqueeze(-1)  # [B, T, 2, 1]
            weighted01 = hid01.reshape(bsz, seq_len, 2, hidden_dim // 2) * w01
            out01 = ffn.w_down(weighted01.reshape(bsz, seq_len, hidden_dim))

            hid23 = F.silu(extra_ffn.w_gate(x_in)) * extra_ffn.w_up(x_in)  # [B, T, H]
            w23 = gate[..., 2:].to(dtype=hid23.dtype).unsqueeze(-1)  # [B, T, 2, 1]
            weighted23 = hid23.reshape(bsz, seq_len, 2, hidden_dim // 2) * w23
            out23 = extra_ffn.w_down(weighted23.reshape(bsz, seq_len, hidden_dim))

            out = out01 + out23

        return out, selected

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode x [B, T] using Top-2 MoE FFN on 1-based even layers and dense FFN on odd layers."""
        self._validate_tokens(x, "x")
        bsz, seq_len = x.shape
        h = self.tok_emb(x)
        if bsz == 0 or seq_len == 0:
            return self.norm(h)

        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        batch_counts: list[tuple[int, torch.Tensor]] = []

        for layer_idx, block in enumerate(self.blocks):
            moe_idx = self._intra_layer_to_idx.get(layer_idx)
            if moe_idx is None:
                h = block(h, cos, sin)
            else:
                h = h + block.attn(block.norm1(h), cos, sin)
                ffn_out, selected = self._moe_ffn(block.ffn, block.norm2(h), moe_idx)
                h = h + ffn_out
                if self.training:
                    batch_counts.append((moe_idx, selected.detach().sum(dim=(0, 1)).to(torch.long)))

        out = self.norm(h)

        # Update persistent counts and balance bias ONLY after forward, affecting future batches.
        if self.training and batch_counts:
            with torch.no_grad():
                for moe_idx, c_vec in batch_counts:
                    self.intra_counts[moe_idx].add_(c_vec)
                    if self.intra_balance == "bal":
                        c_f = c_vec.float()
                        step = _BAL_STEP * torch.sign(c_f.mean() - c_f)
                        updated = self.intra_bias[moe_idx] + step
                        updated = updated - updated.mean()
                        self.intra_bias[moe_idx].copy_(updated)

        return out
