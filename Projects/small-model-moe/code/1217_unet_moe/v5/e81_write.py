"""Redistribute the factual Q projection gradient within each document half."""
import torch


METHODS = ('align', 'anti', 'shift', 'same')
FIELDS = ('ew_enabled', 'ew_mean_abs_delta', 'ew_load_error', 'ew_score_inner', 'ew_residual_norm')


def cross_scores(z, error, gate):
    """Score each position against the centered write from the opposite half."""
    centered = gate - gate.mean(dim=1, keepdim=True)
    weighted = (centered.unsqueeze(-1) * error).flatten(1, 2)
    features = z.flatten(1, 2)
    direction = torch.bmm(weighted.transpose(1, 2), features)
    applied = torch.bmm(features, direction.flip((0,)).transpose(1, 2))
    return (applied * error.flatten(1, 2)).sum(-1).reshape_as(gate)


def assign(gate, scores, method):
    if method == 'same':
        return gate
    if method == 'shift':
        return gate.roll(1, dims=1)
    signed = -scores if method == 'anti' else scores
    gate_order = gate.argsort(dim=1, stable=True)
    ordered_scores = signed.gather(1, gate_order)
    # Within a score tie, retain the relative order of the original gates.
    order = gate_order.gather(1, ordered_scores.argsort(dim=1, stable=True))
    assigned = torch.empty_like(gate).scatter_(1, order, gate.gather(1, gate_order))
    tied = (scores == scores[:, :1]).all(dim=1, keepdim=True)
    return torch.where(tied, gate, assigned)


@torch.no_grad()
def apply(weight, captured, method):
    z, g, projected = captured
    with torch.autocast(device_type=z.device.type, enabled=False):
        dq0, _, dq1, _ = projected.grad.float().chunk(4, dim=-1)
        error = (dq0 + dq1).unflatten(0, (2, -1))
        features = z.float().unflatten(0, (2, -1))
        gate = g.unflatten(0, (2, -1))
        scores = cross_scores(features, error, gate)
        delta = assign(gate, scores, method) - gate
        weighted = (delta.unsqueeze(-1) * error).flatten(0, 2)
        residual = weighted.T @ features.flatten(0, 2)
        if method != 'same':
            first, _, second, _ = weight.grad.chunk(4, dim=0)
            first.sub_(residual)
            second.add_(residual)
        return (delta.abs().mean(), delta.sum(dim=1).abs().amax(),
                (delta * scores).sum(), residual.norm())
