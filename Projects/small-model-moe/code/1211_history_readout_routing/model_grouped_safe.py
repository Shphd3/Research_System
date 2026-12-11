"""Execute ragged SwiGLU experts using standard batched matrix multiplication."""
from collections import defaultdict

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def padded_swiglu(x_sorted, counts, w1, w3, w2):
    """Return the output in the original expert-sorted dispatch order.

    Each nonempty expert is paired with others of comparable load. At most
    twice as many rows are allocated as routed within a load bin, and no GEMM
    is issued for an empty group. Padded rows are discarded before combine.
    """
    sizes = counts.tolist()
    if sum(sizes) != len(x_sorted) or not len(x_sorted):
        raise ValueError("Expected nonempty inputs partitioned by expert counts")
    groups = defaultdict(list)
    for expert, size in enumerate(sizes):
        if size:
            groups[(size - 1).bit_length()].append(expert)

    # Match the grouped H100 path's explicit BF16 matrix inputs. CPU tests use
    # the input dtype so they can compare against the FP32 reference.
    dtype = torch.bfloat16 if x_sorted.is_cuda else x_sorted.dtype
    inputs = x_sorted.to(dtype).split(sizes)
    w1, w3, w2 = (weight.to(dtype) for weight in (w1, w3, w2))
    outputs = [None] * len(sizes)
    for experts in groups.values():
        ids = torch.tensor(experts, dtype=torch.long, device=x_sorted.device)
        padded = pad_sequence([inputs[e] for e in experts], batch_first=True)
        up = torch.bmm(padded, w1.index_select(0, ids))
        gate = torch.bmm(padded, w3.index_select(0, ids))
        computed = torch.bmm(F.silu(up) * gate, w2.index_select(0, ids))
        for row, expert in enumerate(experts):
            outputs[expert] = computed[row, :sizes[expert]]
    return torch.cat([out for out in outputs if out is not None], dim=0)
