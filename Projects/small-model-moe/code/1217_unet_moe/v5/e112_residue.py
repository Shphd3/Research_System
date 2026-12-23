"""One-batch marginal CE and finite AdamW residue along a factual trajectory."""
from math import sqrt
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import e110_pulse as pulse


def compute_marginal(model, batch, device, *, micro=32, lb=.01):
    """Accumulate native grads with the same empirical label marginal on every row.

    The receipt can be passed directly to e110_pulse.apply_pulse.
    """
    device = torch.device(device)
    examples = len(batch['x'])
    assert batch['y'].shape == (examples,)
    labels, counts = np.unique(batch['y'], return_counts=True)
    ids = torch.as_tensor(labels, dtype=torch.long, device=device)
    frequencies = torch.as_tensor(counts, dtype=torch.float32, device=device) / examples
    inputs = torch.as_tensor(batch['x'], device=device)
    model.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    tick = perf_counter()
    rows, finite = [], []
    with pulse.full_precision(), torch.autocast(device.type, enabled=False), torch.enable_grad():
        for x in inputs.split(micro):
            output = model(x, last=True)
            logits = output['logits'].float()
            log_probs = F.log_softmax(logits, dim=-1).index_select(-1, ids)
            ce = -(log_probs * frequencies).sum() / examples
            weight = len(x) / examples
            aux, loads = output['aux'] * weight, output['loads'] * weight
            objective = ce + lb * aux
            objective.backward()
            rows.append(torch.cat((torch.stack((ce.detach(), aux.detach(), objective.detach())),
                                   loads.detach().flatten())))
            finite.append(logits.detach().isfinite().all())
    totals = torch.stack(rows).sum(0)
    assert torch.stack((*finite, totals.isfinite().all())).all().item()
    gradients = []
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        gradients.append(param.grad)
    pulse._check_gradients(gradients)
    values = totals.cpu().tolist()
    return dict(arm='marginal', ce=values[0], aux=values[1], objective=values[2],
                loads=totals[3:].reshape_as(loads), count=examples, active_count=examples,
                backward_wall_seconds=perf_counter() - tick)


def _layout(model, opt):
    assert isinstance(opt, torch.optim.AdamW)
    params = dict(model.named_parameters())
    names = {param: name for name, param in params.items()}
    layout = tuple(tuple(names[param] for param in group['params']) for group in opt.param_groups)
    flat = tuple(name for group in layout for name in group)
    assert len(flat) == len(params) and set(flat) == params.keys() and set(opt.state) == set(params.values())
    assert all(not group['amsgrad'] and not group['maximize'] for group in opt.param_groups)
    return params, layout


def _rate(group, device):
    return torch.as_tensor(group['lr'], device=device, dtype=torch.float64)


class Tracker:
    """Track selected W_t - W_q after a pulse, assuming shared subsequent gradients.

    Pass two (model, AdamW) pairs just after their respective pulse updates.
    Groups map labels to parameter names and may overlap. Call update once per
    factual optimizer step. Freeze audits the clocks and returns independent FP32 tensors.
    """

    @torch.no_grad()
    def __init__(self, factual, reference, groups):
        model, opt = factual
        model_q, opt_q = reference
        params, self._layout = _layout(model, opt)
        params_q, layout_q = _layout(model_q, opt_q)
        assert self._layout == layout_q
        self._groups = {group: tuple(names) for group, names in groups.items()}
        for names in self._groups.values():
            assert len(names) == len(set(names)) and set(names) <= params.keys()
        self._selected = tuple(dict.fromkeys(name for names in self._groups.values() for name in names))
        self._identities = {name: id(param) for name, param in params.items()}
        self._betas = tuple(group['betas'] for group in opt.param_groups)
        self._clocks = tuple(opt.state[params[name]]['step'] for name in params)
        self._origin = int(self._clocks[0].item())
        self._elapsed = 0
        device = self._clocks[0].device
        checks = [torch.stack(self._clocks).eq(self._origin).all(), self._clocks[0].gt(0)]
        for group, other in zip(opt.param_groups, opt_q.param_groups, strict=True):
            assert (group['betas'], group['weight_decay'], group['eps']) == (
                other['betas'], other['weight_decay'], other['eps'])
            checks.append(_rate(group, device).eq(_rate(other, device)))
        for name, param in params.items():
            other = params_q[name]
            assert (param.shape, param.dtype, param.device) == (other.shape, other.dtype, other.device), name
        checks.extend(opt_q.state[param]['step'].eq(self._origin) for param in params_q.values())
        self._d0, self._dm, self._dv = {}, {}, {}
        for name in self._selected:
            t, q = params[name], params_q[name]
            live, ref = opt.state[t], opt_q.state[q]
            self._d0[name] = t.double() - q.double()
            self._dm[name] = live['exp_avg'].double() - ref['exp_avg'].double()
            self._dv[name] = live['exp_avg_sq'].double() - ref['exp_avg_sq'].double()
            checks.extend((live['exp_avg_sq'].ge(0).all().to(device), ref['exp_avg_sq'].ge(0).all().to(device)))
            for difference in (self._d0[name], self._dm[name], self._dv[name]):
                checks.append(difference.isfinite().all().to(device))
        self._clock_ok = torch.stack(checks).all()
        self._variance_ok = torch.ones_like(self._clock_ok)
        self._d = {name: value.clone() for name, value in self._d0.items()}

    @property
    def D0(self):
        """Return independent FP32 copies of the pulse displacement."""
        return {name: value.float() for name, value in self._d0.items()}

    @torch.no_grad()
    def update(self, model_t, opt_t):
        params, layout = _layout(model_t, opt_t)
        assert layout == self._layout and {name: id(param) for name, param in params.items()} == self._identities
        assert tuple(group['betas'] for group in opt_t.param_groups) == self._betas
        self._elapsed += 1
        h = self._elapsed
        step = self._origin + h
        self._clocks = tuple(opt_t.state[params[name]]['step'] for name in params)
        self._clock_ok.logical_and_(torch.stack(self._clocks).eq(step).all())
        checks = []
        for names, group in zip(layout, opt_t.param_groups, strict=True):
            beta1, beta2 = group['betas']
            m_decay, v_decay = beta1 ** h, beta2 ** h
            m_bias, v_bias_sqrt = 1 - beta1 ** step, sqrt(1 - beta2 ** step)
            lr = _rate(group, params[names[0]].device)
            step_size = lr / m_bias
            decay = 1 - lr * group['weight_decay']
            eps = group['eps']
            for name in names:
                if name not in self._d:
                    continue
                slot = opt_t.state[params[name]]
                mt, vt = slot['exp_avg'].double(), slot['exp_avg_sq'].double()
                mq = mt - m_decay * self._dm[name]
                dv = v_decay * self._dv[name]
                vq = vt - dv
                # Allow cancellation error from the native moment's finite-precision recurrence.
                tolerance = torch.finfo(slot['exp_avg_sq'].dtype).eps * (h + 2) * (vt.abs() + dv.abs())
                valid = (vt.ge(0) & vt.isfinite() & vq.ge(-tolerance)).all()
                checks.append(valid.to(self._variance_ok.device))
                den_t = vt.sqrt() / v_bias_sqrt + eps
                den_q = vq.clamp_min(0).sqrt() / v_bias_sqrt + eps
                self._d[name].mul_(decay).sub_(step_size * (mt / den_t - mq / den_q))
        if checks:
            self._variance_ok.logical_and_(torch.stack(checks).all())

    def _audit(self, values):
        clock = self._clock_ok & torch.stack(self._clocks).eq(self._origin + self._elapsed).all()
        finite = [value.isfinite().all().to(clock.device) for value in values.values()]
        clock_ok, variance_ok, *finite_flags = torch.stack((clock, self._variance_ok, *finite)).tolist()
        assert clock_ok, 'AdamW clock or pulse setup mismatch'
        assert variance_ok, 'Invalid AdamW second moment along the factual trajectory'
        assert all(finite_flags), 'Nonfinite FP32 residue'

    @torch.no_grad()
    def freeze(self):
        """Latch independent FP32 residues and audit the consumed steps."""
        values = {name: value.float() for name, value in self._d.items()}
        self._audit(values)
        return values

    @torch.no_grad()
    def metrics(self):
        """Measure initial, current and changed displacement by parameter group."""
        current = self.freeze()
        rows = []
        for name, value in current.items():
            initial, final = self._d0[name], value.double()
            rows.append(torch.stack((initial.square().sum(), final.square().sum(),
                                     (final - initial).square().sum(), (initial * final).sum())))
        stats = dict(zip(current, torch.stack(rows).cpu().tolist(), strict=True)) if rows else {}
        result = {}
        for group, names in self._groups.items():
            initial, final, change, dot = (sum(stats[name][i] for name in names) for i in range(4))
            result[group] = dict(parameters=sum(current[name].numel() for name in names),
                                 d0_norm=sqrt(initial), d_norm=sqrt(final), change_norm=sqrt(change), dot=dot)
        return result
