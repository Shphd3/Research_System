"""Separate E116 incremental protection from tail-mass logit calibration on a native work model."""
import argparse
from contextlib import contextmanager
import math
from math import sqrt
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e114_restore as e114


train, guard, start, u = e114.train, e114.guard, e114.start, e114.u
review, engine, e99 = e114.review, e114.engine, e114.e99
keep = guard.keep
WORLDS = e114.WORLDS
STOP, LOCK, GROUP = e114.STOP, e114.LOCK, e114.GROUP
SPAN, BATCH = start.e70.SPAN, start.e70.BATCH
DIRECT_MULTIPLIER = 10
RANDOM_SEED = 116
CAL_SLICE = (0, 32)
VAL_SLICE = (32768, 32832)
CONDITIONS = ('native', 'direct', 'project', 'random', 'bias', 'corrected')


def unlabeled_slices(rows, *, span=SPAN, cal_slice=CAL_SLICE, val_slice=VAL_SLICE):
    """Return disjoint unlabeled prefix slices preserving exact document and token order."""
    cal_lo, cal_hi = cal_slice
    val_lo, val_hi = val_slice
    assert rows.ndim == 2 and rows.shape[1] == span + 1
    assert 0 <= cal_lo < cal_hi <= val_lo < val_hi <= len(rows)
    cal = np.ascontiguousarray(rows[cal_lo:cal_hi, :span])
    val = np.ascontiguousarray(rows[val_lo:val_hi, :span])
    assert cal.shape == (cal_hi - cal_lo, span) and val.shape == (val_hi - val_lo, span)
    return cal, val


def tail_logmass_gap(logits, tail):
    """Return FP64 (head_lse, tail_lse, gap, u_pos) where u_pos = -log sum_{v in S} softmax(logits)_v."""
    assert tail.dtype == torch.bool and tail.ndim == 1 and tail.shape[0] == logits.shape[-1]
    assert tail.any().item() and (~tail).any().item()
    head_lse = logits[..., ~tail].double().logsumexp(dim=-1)
    tail_lse = logits[..., tail].double().logsumexp(dim=-1)
    gap = head_lse - tail_lse
    u_pos = torch.logaddexp(gap.new_zeros(()), gap)
    return head_lse, tail_lse, gap, u_pos


def u_at_bias(gap, bias):
    """Return mean[-log P(S | logits + bias * 1_S)] in FP64 from per-position head-minus-tail logmass."""
    shifted = gap.to(dtype=torch.float64) - float(bias)
    return float(torch.logaddexp(shifted.new_zeros(()), shifted).mean().item())


def solve_tail_bias(gap, target_u, *, max_expand=64, iterations=100):
    """Solve mean(log(1 + exp(gap - b))) == target_u in FP64 by bisection."""
    gap64 = gap.detach().to(device='cpu', dtype=torch.float64)
    assert gap64.numel() > 0 and torch.isfinite(gap64).all().item()
    target = float(target_u)
    assert math.isfinite(target) and target > 0.0
    u0 = u_at_bias(gap64, 0.0)
    if u0 == target:
        return 0.0, dict(
            b=0.0, target_u=target, initial_u=u0, solved_u=u0,
            residual=0.0, bracket=(0.0, 0.0), iterations=0,
        )
    if u0 > target:
        lo, hi = 0.0, 1.0
        for _ in range(max_expand):
            if u_at_bias(gap64, hi) <= target:
                break
            lo = hi
            hi *= 2.0
        else:
            raise RuntimeError('Failed to bracket positive tail logit bias')
    else:
        lo, hi = -1.0, 0.0
        for _ in range(max_expand):
            if u_at_bias(gap64, lo) >= target:
                break
            hi = lo
            lo *= 2.0
        else:
            raise RuntimeError('Failed to bracket negative tail logit bias')
    bracket = (lo, hi)
    steps = 0
    for steps in range(1, iterations + 1):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if u_at_bias(gap64, mid) > target:
            lo = mid
        else:
            hi = mid
    b = 0.5 * (lo + hi)
    solved_u = u_at_bias(gap64, b)
    return b, dict(
        b=b, target_u=target, initial_u=u0, solved_u=solved_u,
        residual=solved_u - target, bracket=bracket, iterations=steps,
    )


def tail_objective_grad(model, tokens, tail, names, *, batch=BATCH):
    """Compute U(W) and its full-group VO_FFN gradient via autograd.grad in eval mode without writing .grad."""
    names = tuple(names)
    assert names and len(names) == len(set(names))
    params = dict(model.named_parameters())
    selected = [params[name] for name in names]
    device = selected[0].device
    ids = torch.as_tensor(np.asarray(tokens, dtype=np.int64), device=device)
    assert ids.ndim == 2 and ids.numel() > 0
    total_positions = ids.numel()
    mask = tail.to(device=device, dtype=torch.bool)
    training = model.training
    accum = {name: torch.zeros_like(params[name], device='cpu', dtype=torch.float64) for name in names}
    head_chunks, tail_chunks, u_chunks = [], [], []
    model.eval()
    try:
        with review.swap.full_precision(), torch.autocast(device.type, enabled=False), torch.enable_grad():
            for chunk in ids.split(batch):
                logits = model(chunk)['logits']
                assert logits.dtype in (torch.float32, torch.float64) and torch.isfinite(logits).all().item()
                head_lse, tail_lse, _, u_pos = tail_logmass_gap(logits, mask)
                loss = u_pos.sum() / float(total_positions)
                grads = torch.autograd.grad(loss, selected, retain_graph=False, create_graph=False)
                for name, grad in zip(names, grads, strict=True):
                    assert torch.isfinite(grad).all().item(), name
                    accum[name] += grad.detach().to(device='cpu', dtype=torch.float64)
                head_chunks.append(head_lse.detach().cpu())
                tail_chunks.append(tail_lse.detach().cpu())
                u_chunks.append(u_pos.detach().cpu())
    finally:
        model.train(training)
    head_all = torch.cat(head_chunks, dim=0)
    tail_all = torch.cat(tail_chunks, dim=0)
    u_all = torch.cat(u_chunks, dim=0)
    gap_all = head_all - tail_all
    summary = dict(
        u=float(u_all.mean().item()),
        mean_tail_mass=float(torch.exp(-u_all).mean().item()),
        mean_head_lse=float(head_all.mean().item()),
        mean_tail_lse=float(tail_all.mean().item()),
        positions=int(total_positions),
    )
    return accum, summary, gap_all


@torch.no_grad()
def measure_tail_u(model, tokens, tail, *, batch=BATCH):
    """Measure unlabeled tail negative log-mass U and head-minus-tail gaps in FP32 full precision."""
    device = next(model.parameters()).device
    ids = torch.as_tensor(np.asarray(tokens, dtype=np.int64), device=device)
    assert ids.ndim == 2 and ids.numel() > 0
    total_positions = ids.numel()
    mask = tail.to(device=device, dtype=torch.bool)
    training = model.training
    head_chunks, tail_chunks, u_chunks = [], [], []
    model.eval()
    try:
        with review.swap.full_precision(), torch.autocast(device.type, enabled=False):
            for chunk in ids.split(batch):
                logits = model(chunk)['logits']
                assert logits.dtype in (torch.float32, torch.float64) and torch.isfinite(logits).all().item()
                head_lse, tail_lse, _, u_pos = tail_logmass_gap(logits, mask)
                head_chunks.append(head_lse.cpu())
                tail_chunks.append(tail_lse.cpu())
                u_chunks.append(u_pos.cpu())
    finally:
        model.train(training)
    head_all = torch.cat(head_chunks, dim=0)
    tail_all = torch.cat(tail_chunks, dim=0)
    u_all = torch.cat(u_chunks, dim=0)
    gap_all = head_all - tail_all
    summary = dict(
        u=float(u_all.mean().item()),
        mean_tail_mass=float(torch.exp(-u_all).mean().item()),
        mean_head_lse=float(head_all.mean().item()),
        mean_tail_lse=float(tail_all.mean().item()),
        positions=int(total_positions),
    )
    return summary, gap_all


def _dot(left, right, names):
    return sum(float((left[name] * right[name]).sum().item()) for name in names)


def project_and_random(delta, grad, names, *, seed=RANDOM_SEED):
    """Orthogonally project D against full-group G in FP64, match ||D||, and form equal-dose random R."""
    names = tuple(names)
    assert names and len(names) == len(set(names))
    assert delta.keys() == set(names) and grad.keys() == set(names)
    d = {name: delta[name].detach().to(device='cpu', dtype=torch.float64) for name in names}
    g = {name: grad[name].detach().to(device='cpu', dtype=torch.float64) for name in names}
    for name in names:
        assert d[name].shape == g[name].shape, name
        assert torch.isfinite(d[name]).all().item() and torch.isfinite(g[name]).all().item(), name

    d_sq = _dot(d, d, names)
    d_norm = sqrt(d_sq)
    g_sq = _dot(g, g, names)
    g_norm = sqrt(g_sq)
    g_dot_d = _dot(g, d, names)

    if g_sq > 0.0:
        proj_coeff = g_dot_d / g_sq
        p_raw = {name: d[name] - proj_coeff * g[name] for name in names}
        removed_energy = (g_dot_d * g_dot_d) / g_sq
    else:
        proj_coeff = 0.0
        p_raw = {name: d[name].clone() for name in names}
        removed_energy = 0.0

    p_raw_sq = _dot(p_raw, p_raw, names)
    p_raw_norm = sqrt(p_raw_sq)
    g_dot_p_raw = _dot(g, p_raw, names)
    d_dot_p_raw = _dot(d, p_raw, names)

    if d_sq == 0.0:
        rescale = 1.0
        p = {name: torch.zeros_like(d[name]) for name in names}
        r = {name: torch.zeros_like(d[name]) for name in names}
        cos_phi, phi, sin_phi = 1.0, 0.0, 0.0
        v_raw_norm, v_dot_d = 0.0, 0.0
    else:
        assert p_raw_norm > 0.0, 'Projected increment vanished; cannot rescale to match ||D||'
        rescale = d_norm / p_raw_norm
        p = {name: p_raw[name] * rescale for name in names}
        d_dot_p = _dot(d, p, names)
        cos_phi = d_dot_p / d_sq
        cos_clamped = min(1.0, max(-1.0, cos_phi))
        phi = math.acos(cos_clamped)
        sin_phi = math.sin(phi)

        if sin_phi == 0.0 or g_sq == 0.0 or g_dot_d == 0.0:
            r = {name: d[name].clone() for name in names}
            v_raw_norm, v_dot_d = 0.0, 0.0
        else:
            g_flip = {name: g[name] * keep._signs(name, g[name], seed) for name in names}
            alpha_d = _dot(g_flip, d, names) / d_sq
            v_raw = {name: g_flip[name] - alpha_d * d[name] for name in names}
            v_raw_norm = sqrt(_dot(v_raw, v_raw, names))
            assert v_raw_norm > 0.0, 'Column-flipped gradient became collinear with D'
            v = {name: v_raw[name] / v_raw_norm for name in names}
            v_dot_d = _dot(v, d, names)
            r = {name: cos_clamped * d[name] + (d_norm * sin_phi) * v[name] for name in names}

    p_sq = _dot(p, p, names)
    p_norm = sqrt(p_sq)
    r_sq = _dot(r, r, names)
    r_norm = sqrt(r_sq)
    d_dot_p_val = _dot(d, p, names)
    d_dot_r_val = _dot(d, r, names)
    g_dot_p_val = _dot(g, p, names)
    g_dot_r_val = _dot(g, r, names)

    metrics = dict(
        random_seed=seed,
        d_norm=d_norm,
        d_squared_norm=d_sq,
        g_norm=g_norm,
        g_squared_norm=g_sq,
        g_dot_d=g_dot_d,
        projection_coeff=proj_coeff,
        removed_energy=removed_energy,
        removed_energy_fraction=removed_energy / d_sq if d_sq > 0.0 else 0.0,
        p_raw_norm=p_raw_norm,
        p_raw_squared_norm=p_raw_sq,
        g_dot_p_raw=g_dot_p_raw,
        d_dot_p_raw=d_dot_p_raw,
        rescale=rescale,
        p_norm=p_norm,
        p_squared_norm=p_sq,
        g_dot_p=g_dot_p_val,
        d_dot_p=d_dot_p_val,
        cos_phi=cos_phi,
        phi=phi,
        sin_phi=sin_phi,
        v_raw_norm=v_raw_norm,
        v_dot_d=v_dot_d,
        r_norm=r_norm,
        r_squared_norm=r_sq,
        d_dot_r=d_dot_r_val,
        g_dot_r=g_dot_r_val,
        r_cos_d=d_dot_r_val / (d_norm * r_norm) if d_norm > 0.0 and r_norm > 0.0 else 1.0,
    )
    return p, r, metrics


def apply_delta(native, delta):
    """Apply an FP64 parameter increment dict onto a copy of native FP32 state_dict."""
    result = dict(native)
    for name, value in delta.items():
        result[name] = (native[name].double() + value.double()).float()
    return result


@contextmanager
def tail_logit_bias(model, tail, bias):
    """Temporarily add a constant FP32 bias to tail logits via lm_head forward hook."""
    bias = float(bias)
    assert math.isfinite(bias)
    if bias == 0.0:
        yield model
        return
    device = next(model.parameters()).device
    mask = tail.to(device=device, dtype=torch.bool)
    assert mask.ndim == 1
    delta_f32 = mask.to(dtype=torch.float32) * bias

    def hook(_module, _inputs, output):
        with torch.autocast(output.device.type, enabled=False):
            if output.dtype == torch.float64:
                return output + mask.to(dtype=torch.float64) * bias
            return output.float() + delta_f32

    handle = model.lm_head.register_forward_hook(hook)
    try:
        yield model
    finally:
        handle.remove()


def snapshot_code(out):
    code = e114.snapshot_code(out)
    script = Path(__file__).resolve()
    keep_path = Path(keep.__file__).resolve()
    for path in (keep_path, script, script.with_name('test_e116_calibrate.py')):
        key = str(path)
        if key not in code:
            code[key] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, native_tag, guard_tag):
    assert all(name.isidentifier() for name in (tag, native_tag, guard_tag))
    home = u.ROOT / 'analysis'
    out = home / tag
    assert not out.exists(), out
    context, endpoints = e114.open_inputs(home / native_tag, home / guard_tag)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    model, definitions, factors = e114.load_work_model(context)
    tail_np = np.ascontiguousarray(context['groups'] >= 2)
    tail = torch.as_tensor(tail_np, device=device, dtype=torch.bool)
    cal_rows, val_rows = unlabeled_slices(context['rows'])
    cfg = context['cfg']
    sources = dict(context['bindings'], native=endpoints['native'][1], protected=endpoints['guard'][1])
    settings = dict(
        command=sys.orig_argv,
        native=native_tag,
        guard=guard_tag,
        parent=context['lock_settings']['parent'],
        lock=sources['lock']['path'],
        origin_step=context['at'],
        group=GROUP,
        lock_local=LOCK,
        local=STOP,
        elapsed_updates=STOP - LOCK,
        lr=start.LR,
        decay_factors=factors,
        direct_multiplier=DIRECT_MULTIPLIER,
        random_seed=RANDOM_SEED,
        conditions=CONDITIONS,
        calibration_slice=dict(
            start=CAL_SLICE[0],
            stop=CAL_SLICE[1],
            documents=CAL_SLICE[1] - CAL_SLICE[0],
            span=SPAN,
            positions=int(cal_rows.size),
            sha256=u.digest(cal_rows),
        ),
        validation_slice=dict(
            start=VAL_SLICE[0],
            stop=VAL_SLICE[1],
            documents=VAL_SLICE[1] - VAL_SLICE[0],
            span=SPAN,
            positions=int(val_rows.size),
            sha256=u.digest(val_rows),
        ),
        tail_mask=dict(
            rule='groups >= 2',
            tail_vocab=int(tail_np.sum()),
            head_vocab=int((~tail_np).sum()),
            vocab=int(tail_np.size),
            sha256=u.digest(tail_np),
        ),
        source_artifact='effective.pt',
        precision=dict(
            calibration='FP32, TF32 disabled',
            facts='FP32, TF32 disabled',
            dev='Native E99 BF16 with FP32 logit bias hook',
            arithmetic='FP64 projection, random control, and bias bisection; FP32 weights',
        ),
        timing='Synchronized weight installation, readouts, calibration, and slice U measurements.',
        environment=dict(
            python=sys.version,
            torch=str(torch.__version__),
            numpy=np.__version__,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            gpu=torch.cuda.get_device_name(device),
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            endpoints={name: endpoint[0]['settings']['environment'] for name, endpoint in endpoints.items()},
        ),
    )
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    u.save(out / 'groups.json', definitions)

    records = {condition: {} for condition in CONDITIONS}
    calibration = {}
    restored = {}
    names = definitions['all']
    vo_ffn_names = definitions[GROUP]

    for arm in WORLDS:
        w = e114.read_weights(endpoints['native'], arm, model)
        s0 = e114.read_increment(context, arm, 'D0', w, factors)
        d = {name: float(DIRECT_MULTIPLIER) * value for name, value in s0.items()}
        w_direct = apply_delta(w, d)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        tick = perf_counter()
        e114.restore_native(model, w)
        grad, u_native_cal, _ = tail_objective_grad(model, cal_rows, tail, vo_ffn_names, batch=BATCH)
        torch.cuda.synchronize(device)
        grad_seconds = perf_counter() - tick
        assert all(param.grad is None for param in model.parameters())

        tick = perf_counter()
        p, r, proj_metrics = project_and_random(d, grad, vo_ffn_names, seed=RANDOM_SEED)
        w_project = apply_delta(w, p)
        w_random = apply_delta(w, r)
        proj_seconds = perf_counter() - tick

        torch.cuda.synchronize(device)
        tick = perf_counter()
        model.load_state_dict(w_direct, strict=True)
        u_direct_cal, gap_direct_cal = measure_tail_u(model, cal_rows, tail, batch=BATCH)
        b, bias_metrics = solve_tail_bias(gap_direct_cal, u_native_cal['u'])
        torch.cuda.synchronize(device)
        bias_seconds = perf_counter() - tick
        cal_peak = dict(
            allocated=torch.cuda.max_memory_allocated(device),
            reserved=torch.cuda.max_memory_reserved(device),
        )
        calibration[arm] = dict(
            u_native_cal=u_native_cal,
            u_direct_cal=u_direct_cal,
            projection=proj_metrics,
            bias=bias_metrics,
            timing=dict(
                grad_wall_seconds=grad_seconds,
                projection_wall_seconds=proj_seconds,
                bias_wall_seconds=bias_seconds,
                total_wall_seconds=grad_seconds + proj_seconds + bias_seconds,
            ),
            peak_bytes=cal_peak,
        )

        plan = (
            ('native', w, 0.0, endpoints['native']),
            ('direct', w_direct, 0.0, None),
            ('project', w_project, 0.0, None),
            ('random', w_random, 0.0, None),
            ('bias', w, b, None),
            ('corrected', w_direct, b, None),
        )
        for condition, weights, bias_val, endpoint in plan:
            torch.cuda.reset_peak_memory_stats(device)
            with tail_logit_bias(model, tail, bias_val):
                record = e114.assess(
                    out, context, model, tail, arm, condition, w, weights, names, endpoint=endpoint
                )
                torch.cuda.synchronize(device)
                t_slice = perf_counter()
                u_cal, _ = measure_tail_u(model, cal_rows, tail, batch=BATCH)
                u_val, _ = measure_tail_u(model, val_rows, tail, batch=BATCH)
                torch.cuda.synchronize(device)
                slice_seconds = perf_counter() - t_slice
            assert not model.lm_head._forward_hooks
            folder = out / condition / arm
            record['tail_logit_bias'] = float(bias_val)
            record['tail_u'] = dict(calibration=u_cal, validation=u_val)
            record['slice_wall_seconds'] = slice_seconds
            record['peak_bytes'] = dict(
                allocated=torch.cuda.max_memory_allocated(device),
                reserved=torch.cuda.max_memory_reserved(device),
            )
            record['vo_ffn_displacement'] = e114.displacement(w, weights, vo_ffn_names)
            record['file_sha256'] = dict(
                facts=u.sha(folder / f'facts_{STOP}.npz'),
                dev=u.sha(folder / f'dev_{STOP}.npz'),
            )
            assert (
                record['displacement_from_native']['changed_elements']
                == record['vo_ffn_displacement']['changed_elements']
            )
            u.save(folder / 'record.json', record)
            records[condition][arm] = record

        e114.restore_native(model, w)
        assert not model.lm_head._forward_hooks
        assert all(param.grad is None for param in model.parameters())
        assert not model.training
        fp = engine.fingerprint(model)
        assert fp == records['native'][arm]['parameter_fingerprint']
        restored[arm] = dict(
            exact=True,
            parameter_fingerprint=fp,
            hooks_removed=True,
            grads_none=True,
        )
        del w, s0, d, grad, p, r, w_direct, w_project, w_random, gap_direct_cal

    for binding in sources.values():
        e99.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest

    finish = dict(records=records, calibration=calibration, restored=restored)
    u.save(out / 'finish.json', finish)
    u.seal(
        out,
        dict(kind='v5_e116_calibrate', settings=settings, sources=sources, code=code, finish=finish),
    )
    manifest = u.read(out / 'manifest.json')
    u.check_files(out, manifest['files'])
    assert manifest['finish'] == u.read(out / 'finish.json')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--native', required=True)
    parser.add_argument('--guard', required=True)
    args = parser.parse_args(argv)
    return run(args.tag, args.native, args.guard)


if __name__ == '__main__':
    main()
