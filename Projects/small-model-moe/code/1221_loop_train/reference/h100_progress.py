"""Pad expert GEMMs and supervise update progress in the H100 worker."""

import atexit
import faulthandler

import torch


TIMEOUT_SECONDS = 600


def grouped_mm(x, w, *, offs):
    """Append one zero row per expert and discard its output after the native GEMM."""
    n_rows, width = x.shape
    n_experts = w.shape[0]
    rows = torch.arange(n_rows, device=offs.device, dtype=torch.int32)
    experts = torch.searchsorted(offs, rows, right=True)
    real_rows = rows + experts
    padded_ends = offs + torch.arange(1, n_experts + 1, device=offs.device, dtype=torch.int32)
    padded_x = x.new_zeros((n_rows + n_experts, width)).index_copy_(0, real_rows, x)
    return torch._grouped_mm(padded_x, w, offs=padded_ends).index_select(0, real_rows)


def install():
    import runner

    def refresh():
        faulthandler.dump_traceback_later(TIMEOUT_SECONDS, exit=True)

    refresh()
    atexit.register(faulthandler.cancel_dump_traceback_later)

    from train_d3_v6_ceiling import FastGroupedSwiGLUMoE

    reports_left = 3
    step_peak = None
    # Replace only the torch binding in the frozen expert module.
    class ExpertTorch:
        def __getattr__(self, name):
            return getattr(torch, name)

        def _grouped_mm(self, x, w, *, offs):
            nonlocal step_peak
            if reports_left and torch.is_grad_enabled():
                counts = offs.diff(prepend=offs.new_zeros(1))
                empty = (counts == 0).sum(dtype=torch.int32)
                step_peak = empty if step_peak is None else torch.maximum(step_peak, empty)
            return grouped_mm(x, w, offs=offs)

    FastGroupedSwiGLUMoE.forward.__globals__['torch'] = ExpertTorch()
    emit_train = runner.emit_train

    def emit_and_refresh(log, writer, name, record):
        nonlocal reports_left, step_peak
        result = emit_train(log, writer, name, record)
        if step_peak is not None:
            empty = step_peak.item()
            step_peak = None
            if empty:
                print(f'{name} step={record["step"]} peak_empty_experts={empty}', flush=True)
                reports_left -= 1
        refresh()
        return result

    runner.emit_train = emit_and_refresh
