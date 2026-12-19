"""Compute answer-selected gradients for the private query projections."""
import torch
from torch.nn import functional as F

from e9_task import task_labels


WRITE_LOSS_FIELDS = ('write_loss', 'write_count', 'write_first', 'write_tail', 'write_denominator')
WRITE_GRAD_FIELDS = ('write_cosine', 'write_original_norm', 'write_new_norm')
WRITE_FIELDS = (*WRITE_LOSS_FIELDS, *WRITE_GRAD_FIELDS)
WRITE_SEED = 121825


def zero_fields():
    return dict.fromkeys(WRITE_FIELDS, 0) | dict.fromkeys(('write_loss', *WRITE_GRAD_FIELDS), 0.)


def private_parameters(model):
    assert model.residual_rank is not None and model.gain_side == 'query'
    assert model.mode in ('continuous', 'split')
    return tuple(adapter.private for adapter in model.adapters)


def write_gradients(model, logits, x, y, groups, method, step):
    """Differentiate the selected answer loss through the full factual graph."""
    assert method in ('first', 'random')
    parameters = private_parameters(model)
    common, _, tail_ids = groups
    labels = task_labels(x, y, common).flatten()
    first = labels.eq(1).nonzero(as_tuple=True)[0]
    tail = labels.ne(0).nonzero(as_tuple=True)[0]
    count = first.numel()
    assert count > 0, 'write supervision requires a tail-first answer in every mix batch'
    generator = torch.Generator(device=y.device).manual_seed(WRITE_SEED + step)
    permutation = torch.randperm(tail.numel(), generator=generator, device=y.device)
    random_rows = tail[permutation[:count]]
    rows = first if method == 'first' else random_rows
    targets = torch.searchsorted(tail_ids, y.flatten()[rows])
    denominator = y.numel()
    with torch.autocast(logits.device.type, enabled=False):
        scores = logits.flatten(0, 1)[rows[:, None], tail_ids]
        loss = F.cross_entropy(scores.float(), targets, reduction='sum') / denominator
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True)
    fields = dict(write_loss=float(loss.detach()), write_count=count,
                  write_first=int(labels[rows].eq(1).sum()), write_tail=tail.numel(),
                  write_denominator=denominator)
    return tuple(gradient.detach() for gradient in gradients), fields


@torch.no_grad()
def replace_gradients(model, gradients):
    """Replace private gradients after the native backward and before clipping."""
    pairs = tuple(zip(private_parameters(model), gradients, strict=True))
    for parameter, replacement in pairs:
        original = parameter.grad
        assert original is not None, 'run the native backward before replacing private gradients'
        assert original.shape == replacement.shape == parameter.shape
        assert original.dtype == replacement.dtype == parameter.dtype
        assert torch.isfinite(original).all() and torch.isfinite(replacement).all()
    original = torch.cat([parameter.grad.reshape(-1) for parameter, _ in pairs]).double()
    replacement = torch.cat([gradient.reshape(-1) for _, gradient in pairs]).double()
    original_norm, new_norm = float(original.norm()), float(replacement.norm())
    cosine = float(original.dot(replacement)) / (original_norm * new_norm) if original_norm and new_norm else 0.
    for parameter, gradient in pairs:
        parameter.grad.copy_(gradient)
    return dict(write_cosine=cosine, write_original_norm=original_norm, write_new_norm=new_norm)
