"""Forward-local expert weights and per-loop FP32 gradient reduction."""

import torch


class CachedCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, prepared):
        ctx.dtype = weight.dtype
        # Distinct tensor metadata lets each call own its backward edge.
        return prepared.detach()

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.dtype), None


class Split(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, loops):
        ctx.shape, ctx.dtype, ctx.device = weight.shape, weight.dtype, weight.device
        ctx.set_materialize_grads(False)
        # Distinct storage aliases bypass strided view backward, which cannot
        # consume the hybrid COO gradients returned by ActiveCast.
        return tuple(weight.detach() for _ in range(loops))

    @staticmethod
    def backward(ctx, *loop_grads):
        merged = torch.zeros(ctx.shape, dtype=ctx.dtype, device=ctx.device)
        for grad in reversed(loop_grads):
            if grad is not None:
                merged.index_add_(0, grad.indices()[0], grad.values())
        return merged, None


class ActiveCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, active, dtype):
        ctx.shape, ctx.dtype = weight.shape, weight.dtype
        ctx.save_for_backward(active)
        return weight.index_select(0, active).to(dtype)

    @staticmethod
    def backward(ctx, grad):
        active, = ctx.saved_tensors
        # One sparse expert dimension and two dense matrix dimensions.
        sparse = torch.sparse_coo_tensor(active.unsqueeze(0), grad.to(ctx.dtype), ctx.shape,
                                         is_coalesced=True)
        return sparse, None, None


class ExpertBank:
    def __init__(self, weights, loops, policy, dtype):
        self.dtype = dtype
        if policy == 'cached':
            self.cached = tuple((w, w.detach().to(dtype)) for w in weights)
            self.views = None
        elif policy == 'compact':
            self.views = tuple(Split.apply(w, loops) for w in weights)
        else:
            raise ValueError(f'Unknown expert bank policy: {policy}')

    def for_loop(self, step, counts):
        if self.views is None:
            weights = tuple(CachedCast.apply(w, prepared) for w, prepared in self.cached)
        else:
            active = (counts > 0).nonzero(as_tuple=True)[0]
            weights = tuple(ActiveCast.apply(views[step], active, self.dtype) for views in self.views)
            counts = counts.index_select(0, active)
        return counts.cumsum(0, dtype=torch.int32), weights


def training_bank(ffn, ids, loops):
    """Create a bank only for the opted-in, differentiable CUDA BF16 path."""
    policy = getattr(ffn, 'bank_policy', None)
    if policy is None or not ffn.training or not torch.is_grad_enabled():
        return None
    if (not ids.is_cuda or not ffn._use_grouped_mm or not torch.is_autocast_enabled('cuda')
            or torch.get_autocast_dtype('cuda') != torch.bfloat16):
        raise RuntimeError('Expert bank training requires CUDA GroupedMM with BF16 autocast')
    weights = ffn.w1, ffn.w3, ffn.w2
    if any(w.dtype != torch.float32 for w in weights):
        raise RuntimeError('Expert bank training requires FP32 expert weights')
    return ExpertBank(weights, loops, policy, torch.bfloat16)
