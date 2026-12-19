"""Selected-position CE transfer for the standard rotary PerLayer model."""
from copy import deepcopy
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn import functional as F


BATCH_SIZE = 32
UPDATE_NORM = 0.03


@dataclass(frozen=True)
class Panel:
    """Device tensors in input order: x[N,T], pos[N], y[N], kind[N]."""

    x: torch.Tensor
    pos: torch.Tensor
    y: torch.Tensor
    kind: torch.Tensor


class Prediction(NamedTuple):
    """Selected hidden state [N,D], logits [N,V], sorted expert IDs [N,L,2]."""

    h: torch.Tensor
    logits: torch.Tensor
    top2: torch.Tensor


@dataclass(frozen=True)
class AdamStep:
    """Exact written parameter values and their differences from the checkpoint."""

    values: dict[str, torch.Tensor]
    delta: dict[str, torch.Tensor]


def parameter_groups(model):
    """Map sweep names to parameter names. Layer numbers are zero-based."""
    groups = {}
    body = []
    rest = ['tok_emb.weight', 'final_norm.weight', 'lm_head.weight']
    for number in range(model.depth):
        layer = f'l{number}'
        prefix = f'layers.{number}'
        for part in ('q', 'k', 'v', 'o'):
            groups[f'{layer}.{part}'] = (f'{prefix}.attn.{part}_proj.weight',)
            body.extend(groups[f'{layer}.{part}'])
        groups[f'{layer}.qk'] = groups[f'{layer}.q'] + groups[f'{layer}.k']
        groups[f'{layer}.ffn'] = (f'{prefix}.expert_w1', f'{prefix}.expert_w2')
        groups[f'{layer}.router'] = (f'{prefix}.router.weight',)
        body.extend(groups[f'{layer}.ffn'] + groups[f'{layer}.router'])
        rest.extend((f'{prefix}.norm1.weight', f'{prefix}.norm2.weight'))
    names = tuple(name for name, _ in model.named_parameters())
    assert len(body + rest) == len(names) and set(body + rest) == set(names)
    groups.update(body=tuple(body), rest=tuple(rest), all=names)
    return groups


def _top2(scores, topk):
    return scores.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values


def _replay(model, x, pos, *, start=0, h=None, layer_inputs=None, routes=True):
    """Replay from the input to layer start. Returned routes cover start onward."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        if h is None:
            h = model.tok_emb(x)
        width = x.shape[1]
        phase = model._rope_cos[:width], model._rope_sin[:width]
        row = torch.arange(len(x), device=x.device)
        top2 = []
        for layer in model.layers[start:]:
            if layer_inputs is not None:
                layer_inputs.append(h)
            h, _, _, _, scores, _ = layer(h, model.topk, None, rotary=phase)
            if routes:
                top2.append(_top2(scores[row, pos].detach(), model.topk))
        selected = h[row, pos]
        logits = model.lm_head(model.final_norm(selected))
    return Prediction(selected, logits, torch.stack(top2, dim=1) if routes else None)


def predict(model, x, pos):
    """Run the native layers and project only the requested positions. No labels enter."""
    return _replay(model, x, pos)


@torch.no_grad()
def check_native(model, panel, batch_size=BATCH_SIZE):
    """Check all panel rows against the full native forward and return maximum errors."""
    max_logit_error = max_nll_error = 0.0
    for start in range(0, len(panel.x), batch_size):
        part = slice(start, start + batch_size)
        x, pos, y = panel.x[part], panel.pos[part], panel.y[part]
        row = torch.arange(len(x), device=x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            native = model(x, trace=True)
            logits = native['logits'][row, pos]
            expected = F.cross_entropy(logits, y, reduction='none')
        actual = predict(model, x, pos)
        loss = F.cross_entropy(actual.logits, y, reduction='none')
        torch.testing.assert_close(actual.logits, logits, atol=1e-4, rtol=3e-5)
        torch.testing.assert_close(loss, expected, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(actual.top2, _top2(native['scores'][row, pos], model.topk))
        max_logit_error = max(max_logit_error, (actual.logits - logits).abs().max().item())
        max_nll_error = max(max_nll_error, (loss - expected).abs().max().item())
    return dict(max_logit_error=max_logit_error, max_nll_error=max_nll_error, top2_mismatches=0)


@torch.enable_grad()
def class_gradients(model, panel, batch_size=BATCH_SIZE):
    """Return a tuple of name-to-gradient maps in dense class order, with no aux loss."""
    names, params = zip(*model.named_parameters())
    gradients = []
    for kind in range(int(panel.kind.max()) + 1):
        rows = torch.where(panel.kind == kind)[0]
        totals = [torch.zeros_like(param) for param in params]
        for take in rows.split(batch_size):
            with torch.autocast(device_type=panel.x.device.type, enabled=False):
                logits = _replay(model, panel.x[take], panel.pos[take], routes=False).logits
                loss = F.cross_entropy(logits, panel.y[take], reduction='sum') / len(rows)
            for total, grad in zip(totals, torch.autograd.grad(loss, params), strict=True):
                total.add_(grad)
        gradients.append(dict(zip(names, totals, strict=True)))
    return tuple(gradients)


@torch.no_grad()
def adamw_steps(model, optimizer, gradients, *, sources=None, include_zero=True):
    """Run independent native steps. Key None is zero; integer keys are source classes."""
    params = dict(model.named_parameters())
    original = {name: param.detach().clone() for name, param in params.items()}
    original_grads = {name: param.grad for name, param in params.items()}
    state = deepcopy(optimizer.state_dict())
    sources = tuple(range(len(gradients)) if sources is None else sources)
    keys = (None, *sources) if include_zero else sources
    steps = {}

    def restore_parameters():
        for name, param in params.items():
            param.copy_(original[name])

    try:
        for source in keys:
            restore_parameters()
            optimizer.load_state_dict(deepcopy(state))
            for name, param in params.items():
                param.grad = (torch.zeros_like(param) if source is None else gradients[source][name].clone())
            torch.nn.utils.clip_grad_norm_(tuple(params.values()), 1.0, foreach=True)
            optimizer.step()
            values = {name: param.detach().clone() for name, param in params.items()}
            steps[source] = AdamStep(values, {name: value - original[name] for name, value in values.items()})
    finally:
        restore_parameters()
        for name, param in params.items():
            param.grad = original_grads[name]
        optimizer.load_state_dict(state)
    return steps


def _flat(tensors):
    return torch.cat([tensor.reshape(-1) for tensor in tensors]).to(torch.float64)


@torch.no_grad()
def _target_baseline(model, target, batch_size, cache_starts):
    cached = []
    losses, routes = [], []
    for start in range(0, len(target.x), batch_size):
        part = slice(start, start + batch_size)
        x, pos = target.x[part], target.pos[part]
        inputs = []
        baseline = _replay(model, x, pos, layer_inputs=inputs if cache_starts else None)
        if start == 0:
            for layer in sorted(cache_starts):
                probe = _replay(model, x, pos, start=layer, h=inputs[layer])
                torch.testing.assert_close(probe.logits, baseline.logits, rtol=0, atol=0)
                torch.testing.assert_close(probe.top2, baseline.top2[:, layer:])
        cached.append((part, {layer: inputs[layer] for layer in cache_starts}))
        losses.append(F.cross_entropy(baseline.logits, target.y[part], reduction='none'))
        routes.append(baseline.top2)
    return cached, torch.cat(losses), torch.cat(routes)


@torch.no_grad()
def _read_arm(model, target, cached, baseline_top2, params, original, values, start, reuse_input):
    losses, changed = [], []
    try:
        for name, value in values.items():
            params[name].copy_(value)
        delta = _flat(params[name] - original[name] for name in values)
        for part, inputs in cached:
            h = inputs[start] if reuse_input else None
            read = _replay(model, target.x[part], target.pos[part], start=start, h=h)
            losses.append(F.cross_entropy(read.logits, target.y[part], reduction='none'))
            before = baseline_top2[part]
            suffix = (read.top2 != before[:, start:]).any(dim=-1)
            # A layer-local write cannot change routing in preceding layers.
            changed.append(F.pad(suffix, (start, 0), value=False))
        return torch.cat(losses), torch.cat(changed), delta
    finally:
        for name, value in original.items():
            params[name].copy_(value)


def sweep(model, optimizer, source, target, *, groups=None, actions=('normalized', 'adam', 'zero'),
          sources=None, batch_size=BATCH_SIZE, progress=None):
    """Yield one restored arm at a time; progress(arm) runs after restoration.

    Each arm has group/action/source metadata, baseline_nll/nll/gain [N], and
    switched [N,L]. Target class metrics are in ascending class ID, with
    target_switch_rate [K,L]. All row arrays preserve target input order.
    Adam uses checkpoint optimizer settings. Pass optimizer=None for a
    normalized-only sweep. The zero arm has source=None and no source geometry.
    """
    group_names = parameter_groups(model)
    groups = tuple(group_names if groups is None else groups)
    source_grad = class_gradients(model, source, batch_size)
    target_grad = class_gradients(model, target, batch_size)
    sources = tuple(range(len(source_grad)) if sources is None else sources)
    assert set(actions) <= {'normalized', 'adam', 'zero'}
    steps = {}
    if 'adam' in actions or 'zero' in actions:
        steps = adamw_steps(model, optimizer, source_grad, sources=sources if 'adam' in actions else (),
                            include_zero='zero' in actions)
    cache_starts = {int(group.split('.')[0][1:]) for group in groups if '.' in group}
    if 'body' in groups:
        cache_starts.add(0)
    cached, baseline, baseline_top2 = _target_baseline(model, target, batch_size, cache_starts)
    params = dict(model.named_parameters())
    target_rows = tuple(torch.where(target.kind == j)[0] for j in range(len(target_grad)))
    for group in groups:
        names = group_names[group]
        start = int(group.split('.')[0][1:]) if '.' in group else 0
        reuse_input = group not in ('rest', 'all')
        original = {name: params[name].detach().clone() for name in names}
        target_vectors = torch.stack([_flat(grad[name] for name in names) for grad in target_grad])
        target_norm = torch.linalg.vector_norm(target_vectors, dim=1)
        for action in actions:
            for i in ((None,) if action == 'zero' else sources):
                source_norm = grad_dot = cosine = zero_gradient = None
                if i is not None:
                    source_vector = _flat(source_grad[i][name] for name in names)
                    source_norm = torch.linalg.vector_norm(source_vector)
                    zero_gradient = source_norm.item() == 0
                    grad_dot = target_vectors @ source_vector
                    denominator = target_norm * source_norm
                    nonzero = denominator != 0
                    cosine = torch.zeros_like(grad_dot)
                    cosine[nonzero] = grad_dot[nonzero] / denominator[nonzero]
                if action == 'normalized':
                    scale = 0.0 if zero_gradient else -UPDATE_NORM / source_norm.item()
                    values = {name: original[name].add(source_grad[i][name], alpha=scale) for name in names}
                else:
                    values = {name: steps[i].values[name] for name in names}
                loss, switched, delta = _read_arm(model, target, cached, baseline_top2, params, original,
                                                 values, start, reuse_input)
                gain = baseline - loss
                arm = dict(group=group, action=action, source=i, baseline_nll=baseline, nll=loss, gain=gain,
                           switched=switched, switch_rate=switched.float().mean(dim=0),
                           target_switch_rate=torch.stack([switched[rows].float().mean(dim=0) for rows in target_rows]),
                           target_mean_gain=torch.stack([gain[rows].mean() for rows in target_rows]),
                           first_order=-(target_vectors @ delta), update_norm=torch.linalg.vector_norm(delta),
                           grad_dot=grad_dot, cosine=cosine, source_grad_norm=source_norm,
                           target_grad_norm=target_norm, zero_gradient=zero_gradient, parameter_count=delta.numel())
                if progress is not None:
                    progress(arm)
                yield arm
