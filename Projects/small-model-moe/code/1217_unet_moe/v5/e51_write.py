"""Replace only the selected experts' W2 adjoints in a factual sparse FFN."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional as F


METHODS = ('support', 'repair', 'coin', 'equal', 'native')
FEATURE_RULES = ('feat_pair', 'feat_fixed')
COIN_SEED = 510021
_ACTIVE = ContextVar('e51_ffn_write', default=None)


def supports(mode, rule):
    return (mode == 'standard' and rule is None) or (mode == 'continuous' and rule in FEATURE_RULES)


@contextmanager
def capture(model, method, seed, step):
    token = _ACTIVE.set((model, method, seed, step))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active(model, rule):
    capture_state = _ACTIVE.get()
    if capture_state is None or not model.training or not torch.is_grad_enabled():
        return None
    owner, method, seed, step = capture_state
    if owner is model and method != 'native' and model.ffn_execution == 'selected' and supports(model.mode, rule):
        return method, COIN_SEED + seed + (step - 1) * model.base.depth
    return None


def coin_slots(probabilities, seed):
    generator = torch.Generator(device=probabilities.device).manual_seed(seed % (1 << 64))
    return torch.randint(2, probabilities.shape[:-1], device=probabilities.device, generator=generator)


def write_weights(p, values, grad, method, seed):
    if method == 'equal':
        return .5 * p + .25
    if method == 'coin':
        choice = coin_slots(p, seed)
        return .5 * (p + F.one_hot(choice, 2))
    delta = values[..., 0, :].to(p.dtype) - values[..., 1, :].to(p.dtype)
    slope = (grad.to(p.dtype) * delta).sum(-1)
    choice = slope > 0 if method == 'support' else slope < 0
    target = F.one_hot(choice.long(), 2)
    return torch.where(slope.unsqueeze(-1) == 0, p, .5 * (p + target))


class LayerWrite:
    def __init__(self, method, seed):
        self.method, self.seed = method, seed

    def attach(self, output, values, probabilities):
        values, probabilities = values.detach(), probabilities.detach()

        def record(grad):
            with torch.no_grad():
                q = write_weights(probabilities, values, grad, self.method, self.seed)
                replacement = (grad.to(q.dtype).unsqueeze(-2) * q.unsqueeze(-1)).to(values.dtype)
                self.grouped_grad = replacement.flatten(0, 2).index_select(0, self.order)
            return grad

        output.register_hook(record)

    def project(self, hidden, weight, start):
        is_cuda = hidden.device.type == 'cuda'
        enabled = torch.is_autocast_enabled() if is_cuda else torch.is_autocast_cpu_enabled()
        if enabled and hidden.dtype != torch.float64:
            dtype = torch.get_autocast_gpu_dtype() if is_cuda else torch.get_autocast_cpu_dtype()
            hidden, weight = hidden.to(dtype), weight.to(dtype)
        return _WriteProjection.apply(hidden, weight, self, start)


class _WriteProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, record, start):
        ctx.save_for_backward(hidden, weight)
        ctx.record, ctx.start = record, start
        return hidden @ weight

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        with torch.autocast(hidden.device.type, enabled=False):
            grad_hidden = grad @ weight.T if ctx.needs_input_grad[0] else None
            replacement = ctx.record.grouped_grad.narrow(0, ctx.start, hidden.shape[0])
            grad_weight = hidden.T @ replacement
        return grad_hidden, grad_weight, None, None
