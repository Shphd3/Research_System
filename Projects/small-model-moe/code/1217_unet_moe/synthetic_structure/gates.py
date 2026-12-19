from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_MODES = ("flat", "shared", "residual", "nested")


class Bank(nn.Module):
    def __init__(
        self, dim: int, hidden: int, mode: str, experts: int = 8
    ) -> None:
        super().__init__()
        if experts != 8:
            raise ValueError(f"experts must be 8, got {experts}")
        if mode not in _MODES:
            raise ValueError(f"unsupported mode: {mode}")

        self.dim = dim
        self.hidden = hidden
        self.mode = mode
        self.experts = experts

        self.w1 = nn.Parameter(torch.empty(experts, dim, hidden))
        self.w2 = nn.Parameter(torch.empty(experts, hidden, dim))
        self.router = nn.Linear(dim, experts, bias=False)
        self.refine = nn.Linear(dim, 4, bias=False)

        with torch.no_grad():
            self.w1.normal_(mean=0.0, std=1.0 / math.sqrt(dim))
            self.w2.normal_(mean=0.0, std=1.0 / math.sqrt(hidden))
            self.router.weight.normal_(mean=0.0, std=0.1 / math.sqrt(dim))
            self.refine.weight.normal_(mean=0.0, std=0.1 / math.sqrt(dim))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
        b_size, d_dim = x.shape

        h_first = F.gelu(
            torch.bmm(x.unsqueeze(0).expand(4, -1, -1), self.w1[:4])
        )
        y_first = torch.bmm(h_first, self.w2[:4])

        s = self.router(z)
        s_first = s[:, :4]
        s_second = s[:, 4:]

        if self.mode == "residual":
            x_second = x + y_first[0]
            refine_in = x
        elif self.mode == "nested":
            p = torch.argmax(s_first, dim=-1)
            y_p = (
                y_first.transpose(0, 1)
                .gather(1, p.view(-1, 1, 1).expand(-1, 1, d_dim))
                .squeeze(1)
            )
            x_second = x + y_p
            refine_in = x_second
        else:
            x_second = x
            refine_in = x

        h_second = F.gelu(
            torch.bmm(x_second.unsqueeze(0).expand(4, -1, -1), self.w1[4:])
        )
        y_second = torch.bmm(h_second, self.w2[4:])
        y_all = torch.cat([y_first, y_second], dim=0).transpose(0, 1)

        scores = torch.cat([s_first, s_second + self.refine(refine_in)], dim=-1)

        if self.mode == "flat":
            selected_idx = torch.topk(scores, k=2, dim=-1).indices
        elif self.mode == "nested":
            idx1 = torch.argmax(scores[:, 4:], dim=-1) + 4
            selected_idx = torch.stack([p, idx1], dim=-1)
        else:
            idx1 = torch.argmax(scores[:, 1:], dim=-1) + 1
            idx0 = torch.zeros_like(idx1)
            selected_idx = torch.stack([idx0, idx1], dim=-1)

        selected_scores = scores.gather(1, selected_idx)
        selected_weights = F.softmax(selected_scores.float(), dim=-1).to(
            scores.dtype
        )
        weights = torch.zeros_like(scores).scatter(
            1, selected_idx, selected_weights
        )
        delta = (weights.unsqueeze(-1) * y_all).sum(dim=1)

        with torch.no_grad():
            loads = (
                F.one_hot(selected_idx, num_classes=self.experts)
                .to(torch.float32)
                .sum(dim=(0, 1))
                / (2.0 * b_size)
            )

        if self.mode == "flat":
            probs = F.softmax(scores.float(), dim=-1)
            aux = 8.0 * torch.dot(loads, probs.mean(dim=0))
        elif self.mode == "nested":
            probs_first = F.softmax(scores[:, :4].float(), dim=-1)
            probs_second = F.softmax(scores[:, 4:].float(), dim=-1)
            aux_first = 4.0 * torch.dot(2.0 * loads[:4], probs_first.mean(dim=0))
            aux_second = 4.0 * torch.dot(2.0 * loads[4:], probs_second.mean(dim=0))
            aux = 0.5 * (aux_first + aux_second)
        else:
            probs = F.softmax(scores[:, 1:].float(), dim=-1)
            aux = 7.0 * torch.dot(2.0 * loads[1:], probs.mean(dim=0))

        return {
            "delta": delta,
            "aux": aux,
            "weights": weights,
            "scores": scores,
            "loads": loads,
        }
