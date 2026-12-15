"""Four candidate scoring policies. No training loop, data loader or job submission."""
from dataclasses import dataclass

import torch
from torch import nn

from roster import render, VALUES

# Only the ordinary templates and the public list of values define this alphabet.
ALPHABET = sorted(set("".join(sum(VALUES, ())) + "".join(
    render([v[0] for v in VALUES], range(4), (0, 1), style) for style in range(4))))
TOKENS = {c: i + 2 for i, c in enumerate(ALPHABET)}


@dataclass(frozen=True)
class Visible:
    chars: torch.Tensor      # [batch, length], left padded with zero
    mentions: torch.Tensor   # [batch, row, field], includes all distractors


def encode(inputs):
    if not inputs or any(set(item) != {"question", "rows"} for item in inputs):
        raise ValueError("only the question and records can enter the scorer")
    width = max(len(x["question"]) for x in inputs)
    chars, hits = [], []
    for x in inputs:
        q, rows = x["question"], x["rows"]
        if len(rows) != 16 or any(len(row) != 4 for row in rows):
            raise ValueError("expected 16 records with four visible fields")
        chars.append([0] * (width - len(q)) + [TOKENS.get(c, 1) for c in q])
        hits.append([[float(v in q) for v in row] for row in rows])
    return Visible(torch.tensor(chars), torch.tensor(hits))


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(TOKENS) + 2, 16, padding_idx=0)
        self.rnn = nn.GRU(16, 32, batch_first=True)

    def forward(self, chars):
        # Run right-to-left, stopping at the actual length so batch padding is invisible.
        out, _ = self.rnn(self.embed(chars.flip(1)))
        n = (chars != 0).sum(1)
        return out[torch.arange(len(chars), device=chars.device), n - 1]


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = Text()
        self.score = nn.Sequential(nn.Linear(36, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, chars, mentions):
        q = self.text(chars)[:, None].expand(-1, mentions.size(1), -1)
        return self.score(torch.cat((q, mentions), -1)).squeeze(-1)


def top_two(gate_scores):
    scores, ids = torch.topk(gate_scores, 2, dim=1)
    soft = scores.softmax(1)
    # Equal forward scores for all three sparse policies. The backward pass
    # uses a selected-pair softmax surrogate, not a derivative of hard top-k.
    weights = 0.5 + (soft - soft.detach())
    return torch.zeros_like(gate_scores).scatter(1, ids, weights)


def fixed_weights(indices, x, k):
    if not isinstance(indices, torch.Tensor) or indices.shape != (len(x.chars), k):
        raise ValueError(f"expected one choice of {k} expert(s) per question")
    if indices.dtype != torch.long or torch.any((indices < 0) | (indices >= 4)):
        raise ValueError("unknown expert")
    if k == 2 and torch.any(indices[:, 0] >= indices[:, 1]):
        raise ValueError("ordered distinct expert indices required")
    return x.mentions.new_zeros((len(indices), 4)).scatter(1, indices, 1.0 / k)


class RosterScorer(nn.Module):
    def __init__(self, policy):
        super().__init__()
        if policy not in ("oracle", "random", "learned", "dense"):
            raise ValueError(policy)
        self.policy = policy
        self.bank = nn.ModuleList(Expert() for _ in range(4))
        self.gate = nn.Sequential(Text(), nn.Linear(32, 4)) if policy == "learned" else None

    def forward(self, x, *, single=None, oracle=None, random_pair=None):
        if single is not None:
            if oracle is not None or random_pair is not None:
                raise ValueError("single-task practice never gets a pair")
            w = fixed_weights(single, x, 1)
        elif self.policy == "oracle" and random_pair is None:
            w = fixed_weights(oracle, x, 2)
        elif self.policy == "random" and oracle is None:
            w = fixed_weights(random_pair, x, 2)
        elif oracle is not None or random_pair is not None:
            raise ValueError("side information blocked")
        elif self.policy == "learned":
            w = top_two(self.gate(x.chars))
        else:
            w = x.mentions.new_full((len(x.chars), 4), 0.25)
        # Only execute the chosen experts. Keep row positions out of the network.
        result = x.mentions.new_zeros(x.mentions.shape[:2])
        for k, module in enumerate(self.bank):
            idx = (w[:, k] > 0).nonzero(as_tuple=True)[0]
            if len(idx):
                part = module(x.chars[idx], x.mentions[idx])
                result = result.index_add(0, idx, w[idx, k, None] * part)
        return result, w


def per_question_loss(scores, correct_rows):
    """correct_rows is a Boolean mask. Each question carries one unit of weight."""
    if correct_rows.dtype != torch.bool or correct_rows.shape != scores.shape:
        raise ValueError("expected Boolean mask matching the scores")
    n = correct_rows.sum(1)
    if not torch.all((n == 1) | (n == 4)):
        raise ValueError("expected one or four correct rows")
    return -(scores.log_softmax(1) * correct_rows).sum(1) / n
