"""Measure direct routing and input effects on the existing V7 trace."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from math import sqrt


LAYERS = (8, 9)
MODES = ('parent', 'native', 'coupled', 'gain', 'pick', 'view')
_ACTIVE = ContextVar('direct_view_audit', default=None)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class DirectView:
    def __init__(self, mode):
        require(mode in MODES, f'Unsupported direct-view mode: {mode}')
        self.mode = mode
        self.input_changed = mode in ('coupled', 'gain', 'view')
        self.score_changed = mode in ('coupled', 'gain', 'pick')
        self.totals = {t: dict(positions=0, top3_set_changed=0, top1_changed=0,
                               input_delta_sq_sum=0., input_base_sq_sum=0.) for t in LAYERS}

    def trace(self, trace_forward, model, ids, experts, loops):
        ffn = model.ffn
        require((model.n_loops, loops, ffn.E, ffn.k, ffn.route_act, ffn.aux_free, ffn.anti_repeat)
                == (10, 10, experts, 3, 'sigmoid', True, 0), 'Expected V7 sigmoid Top3 routing')
        require(len(ffn.gates) >= loops and not hasattr(ffn, 'extra_gates'), 'Unexpected V7 gate configuration')
        require(ffn.expert_bias.shape == ((len(ffn.gates), experts) if ffn.per_loop_bias else (experts,)),
                'Unexpected expert bias shape')
        view = getattr(ffn, 'delta_view', None)
        if self.mode in ('parent', 'native'):
            require(view is None, 'Native direct-view audit requires native routing')
        else:
            require(view is not None and view.mode == self.mode and view.A.shape == (2, experts, ffn.d),
                    'Unexpected delta-view mode or coefficient shape')

        gates, deltas = {}, {}

        def before_ffn(_module, _args, kwargs):
            step = kwargs['step_idx']
            if step in LAYERS and view is not None:
                require(step not in deltas, f'Duplicate FFN call at layer {step}')
                deltas[step] = kwargs['delta'].detach()

        def gate_hook(step):
            def capture_gate(_module, args, output):
                require(step not in gates, f'Duplicate gate at layer {step}')
                gates[step] = args[0].detach(), output.detach()
            return capture_gate

        with ExitStack() as cleanup:
            cleanup.callback(ffn.register_forward_pre_hook(before_ffn, with_kwargs=True).remove)
            for step in LAYERS:
                cleanup.callback(ffn.gates[step].register_forward_hook(gate_hook(step)).remove)
            output, selected = trace_forward(model, ids, experts, loops)

        self.accumulate(ffn, ids, selected, gates, deltas)
        return output, selected

    def accumulate(self, ffn, ids, selected, gates, deltas):
        import torch

        n = ids.numel()
        require(selected.shape == (*ids.shape, 10, 3) and gates.keys() == set(LAYERS),
                'Unexpected direct-view trace shape or missing gate')
        with torch.no_grad(), torch.autocast(ids.device.type, enabled=False):
            for step in LAYERS:
                x, logits = gates[step]
                require(x.shape == (n, ffn.d) and logits.shape == (n, ffn.E),
                        f'Unexpected gate tensor shape at layer {step}')
                actual = selected[:, :, step, :].reshape(n, 3)
                bias = ffn.expert_bias[step] if ffn.per_loop_bias else ffn.expert_bias
                plain = (logits.float().sigmoid() + bias).topk(3, dim=-1).indices
                set_count = int((plain.sort(dim=-1).values != actual.sort(dim=-1).values).any(dim=-1).sum())
                first_count = int((plain[:, 0] != actual[:, 0]).sum())
                require(self.score_changed or (set_count == first_count == 0),
                        f'{self.mode}: unexpected direct routing change at layer {step}')
                base_sq = float(x.double().square().sum()) * 3
                change_sq = 0.
                if step in deltas:
                    require(deltas[step].shape == (*ids.shape, ffn.d),
                            f'Unexpected delta shape at layer {step}')
                if self.input_changed:
                    delta = deltas[step].reshape(n, 1, ffn.d)
                    change = ffn.delta_view.A[step - LAYERS[0]][actual] * delta
                    change_sq = float(change.double().square().sum())
                totals = self.totals[step]
                totals['positions'] += n
                totals['top3_set_changed'] += set_count
                totals['top1_changed'] += first_count
                totals['input_delta_sq_sum'] += change_sq
                totals['input_base_sq_sum'] += base_sq

    def report(self):
        report = {}
        for step, row in self.totals.items():
            n = row['positions']
            base = row['input_base_sq_sum']
            report[f'L{step}'] = dict(row, selected_pairs=3 * n,
                                     top3_set_changed_rate=row['top3_set_changed'] / n,
                                     top1_changed_rate=row['top1_changed'] / n,
                                     input_relative_norm=sqrt(row['input_delta_sq_sum'] / base) if base else None)
        return report


@contextmanager
def capture(enabled, mode):
    if not enabled:
        yield None
        return
    audit = DirectView(mode)
    token = _ACTIVE.set(audit)
    try:
        yield audit
    finally:
        _ACTIVE.reset(token)


def trace_batch(trace_forward, model, ids, experts, loops):
    audit = _ACTIVE.get()
    if audit is None:
        return trace_forward(model, ids, experts, loops)
    return audit.trace(trace_forward, model, ids, experts, loops)
