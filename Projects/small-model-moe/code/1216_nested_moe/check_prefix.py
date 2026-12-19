"""CPU wiring check for the existing two-layer town model. No training or files."""

import math
from pathlib import Path
import random
import sys

import torch

from nested_moe import NestedMoE


class ItemCorrection:
    """The acquisition.net adapter returns only the increment to shared O."""

    key = "layers.1.o"

    def __init__(self, moe, position):
        self.moe = moe
        self.position = position

    def __call__(self, context):
        # The old runner batches independent models on axis 0. Never pool their keys.
        if context.shape[0] != 1:
            raise ValueError("Use one router per independent model")
        x = context[0, :, self.position]
        self.keys = x.detach().clone()
        inc, self.ids = self.moe(torch.zeros_like(x), x, self.keys)
        result = torch.zeros_like(context)
        result[0, :, self.position] = inc
        return result


def check_router():
    """Check the batched policy against lists and sets, including FIFO eviction."""
    threshold, capacity, window = 0.817, 5, 8

    def unit(key):
        length = math.hypot(*key)
        return tuple(value / length if length else 0. for value in key)

    def close(x, y):
        return sum(a * b for a, b in zip(x, y)) >= threshold

    def route(key):
        return next((i for i, center in enumerate(centers) if close(key, center)), -1)

    for seed in range(13):
        rng = random.Random(seed)
        support = 2 + seed % 2
        model = NestedMoE(torch.eye(3, dtype=torch.double), out_dim=3, key_dim=3,
                          max_experts=capacity, min_support=support, threshold=1.,
                          similarity=threshold, history_size=window)
        centers, pending = [], []
        for step in range(40):
            rows = [[rng.randint(-2, 2) for _ in range(3)] for _ in range(rng.randrange(7))]
            losses = [rng.choice([.25, 1., 2.]) for _ in rows]
            keys = torch.tensor(rows, dtype=torch.double).reshape(-1, 3)
            refs = [unit(row) for row in rows]
            assert model.route(keys).tolist() == [route(x) for x in refs]
            fresh = [(x, step) for x, loss in zip(refs, losses)
                     if any(x) and route(x) == -1 and loss >= 1.]
            expected = None
            if fresh and len(centers) < capacity:
                pending = (pending + fresh)[-window:]
                votes = [len({b for y, b in pending if close(x, y)}) for x, _ in pending]
                if max(votes) >= support:
                    expected = len(centers)
                    centers.append(pending[votes.index(max(votes))][0])
                    pending = [(x, b) for x, b in pending if route(x) < 0]
            actual = model.observe(keys, torch.tensor(losses, dtype=torch.double))
            assert actual == expected and model.history_len == len(pending), (seed, step)
            assert model.route(keys).tolist() == [route(x) for x in refs], (seed, step)
    print("PASS  520 synthetic batches against scalar routing and growth rules")


@torch.no_grad()
def check_model():
    # Reuse the original word vocabulary, parameter names and causal forward pass.
    code = Path(__file__).resolve().parent.parent
    sys.path[:0] = [str(code / "1215_attention_update_allocation"),
                    str(code / "1215_tail_acquisition")]
    from acquisition import net
    from tiny import LM, WIDTH
    from world import ANSWER, IDX, sentence

    torch.manual_seed(42)
    weights = net.copies(LM().eval(), 1)
    # Same Brook prefix, two incompatible continuations. Only the town differs
    # between the first two prefixes. The tool token is at ANSWER + 1.
    rows = [sentence(0, town, item, 0) for town, item in ((0, 0), (1, 11), (1, 13))]
    tokens = torch.tensor([[IDX[w] for w in row] for row in rows])
    assert torch.equal(tokens[1, :ANSWER + 1], tokens[2, :ANSWER + 1])
    assert tokens[1, ANSWER + 1] != tokens[2, ANSWER + 1]
    src = tokens[None, :, :-1]
    baseline = net.forward(weights, src)
    moe = NestedMoE(basis=torch.eye(WIDTH, 8), out_dim=WIDTH, key_dim=WIDTH,
                    max_experts=2, min_support=2, threshold=1.,
                    similarity=0.99999, history_size=8)
    hook = ItemCorrection(moe, ANSWER)
    assert torch.equal(net.forward(weights, src, hook), baseline)
    assert hook.ids.tolist() == [-1, -1, -1]
    assert torch.equal(hook.keys[1], hook.keys[2])
    # Synthetic feedback, deliberately duplicated within each batch.
    # No labels, losses or future tokens are passed to the gate.
    feedback = torch.tensor([0.25, 2., 2.])
    assert moe.observe(hook.keys, feedback) is None
    assert torch.equal(net.forward(weights, src, hook), baseline)
    assert hook.ids.tolist() == [-1, -1, -1]
    assert moe.observe(hook.keys, feedback) == 0
    moe.eval()
    assert torch.equal(net.forward(weights, src, hook), baseline)
    assert hook.ids.tolist() == [-1, 0, 0]

    # A known nonzero test weight distinguishes an unused hook from a safe start.
    moe.delta[0, :8].copy_(torch.eye(8))
    changed = net.forward(weights, src, hook)
    assert torch.equal(changed[:, 0], baseline[:, 0])
    assert torch.equal(changed[:, :, :ANSWER], baseline[:, :, :ANSWER])
    assert torch.equal(changed[:, 1, ANSWER], changed[:, 2, ANSWER])
    assert not torch.equal(changed[:, 1, ANSWER], baseline[:, 1, ANSWER])
    print("PASS  routes", hook.ids.tolist(),
          "| same prefix, different targets | zero-init parity | local correction")


if __name__ == "__main__":
    check_router()
    check_model()
