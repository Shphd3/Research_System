"""Route the E82 conditional CE adjoint at the factual output projection."""
from contextlib import contextmanager

import torch


PATHS = ('body', 'head', 'both')
WIDTH_FIELD = 'e89_tail_width'


def settings(cfg):
    return dict(path=cfg['credit_path'], phase='mix', steps=cfg['mix'],
                definition='Route only the extra within-tail CE adjoint. Body writes through the factual '
                           'final-normalized LM head input. Head writes to the untied LM head tail rows. '
                           'Both writes to both. Native CE and balance keep their original gradients. '
                           'Targets, loss values, normalization, clipping and AdamW follow E82.',
                precision='Adjoint matrix products use the factual logits dtype.',
                accounting='credit_count counts valid gold tail targets. e89_tail_width is the number of '
                           'tail vocabulary columns when a rectangle is used and zero otherwise. '
                           'Review uses native CE and records zero for both dimensions.')


def matrix_flops(path, rows, width, dim):
    return 2 * rows * width * dim * (2 if path == 'both' else 1)


@contextmanager
def capture(base):
    head = base.lm_head
    assert head.bias is None
    assert head.weight.untyped_storage().data_ptr() != base.tok_emb.weight.untyped_storage().data_ptr()
    inputs = []

    def record(_, args):
        (hidden,) = args
        inputs.append(hidden)

    handle = head.register_forward_pre_hook(record)
    try:
        yield inputs
    finally:
        handle.remove()


class ConditionalAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, factual, hidden, weight, path):
        ctx.save_for_backward(hidden, weight)
        ctx.path = path
        return factual

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        with torch.autocast(device_type=grad.device.type, enabled=False):
            delta = grad.to(hidden.dtype)
            grad_hidden = delta @ weight if ctx.path != 'head' else None
            grad_weight = delta.T @ hidden if ctx.path != 'body' else None
        return None, grad_hidden, grad_weight, None


def route(factual, hidden, weight, positions, tail_ids, dtype, path):
    # Both maps are unique: flattened valid positions and sealed tail vocabulary IDs.
    selected_hidden = hidden.flatten(0, 1).index_select(0, positions).to(dtype=dtype)
    selected_weight = weight.index_select(0, tail_ids).to(dtype=dtype)
    return ConditionalAdjoint.apply(factual.detach(), selected_hidden, selected_weight, path)
