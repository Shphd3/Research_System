"""Run E119 real-language training with lm_head update decomposition and direction control."""
import argparse
from contextlib import contextmanager
import math
from math import sqrt
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e115_train as e115


base, pulse, u = e115.base, e115.pulse, e115.u
PAIRS = 'e115'
ARMS = ('X', 'Y', 'skip')
AT = base.AT
STARTS = (0, 32)
MODES = ('native', 'scale', 'eps', 'coupled', 'mean', 'random')
KINDS = {False: 'v5_e119_train', True: 'v5_e119_train_pilot'}
BETA1, BETA2, EPS0 = 0.9, 0.95, 1e-8
RANDOM_SEED = 119


@torch.no_grad()
def compute_mean_direction(model, x):
    """Return unit FP32 mean of model.final_norm(x) over sample and token dims in eval mode."""
    device = next(model.parameters()).device
    ids = torch.as_tensor(x, dtype=torch.long, device=device)
    assert ids.ndim == 2 and ids.numel() > 0
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output.detach().float())

    training = model.training
    handle = model.final_norm.register_forward_hook(hook)
    model.eval()
    try:
        with base.review.swap.full_precision(), torch.autocast(device.type, enabled=False):
            model(ids)
    finally:
        handle.remove()
        model.train(training)
    assert len(captured) == 1 and not model.final_norm._forward_hooks
    hidden = captured[0]
    assert hidden.ndim == 3 and hidden.shape[:2] == ids.shape
    assert hidden.shape[-1] == model.lm_head.weight.shape[1]
    assert torch.isfinite(hidden).all().item()
    mean_vec = hidden.mean(dim=(0, 1))
    raw_norm = float(mean_vec.norm().item())
    assert raw_norm > 0.0 and math.isfinite(raw_norm)
    v = (mean_vec / mean_vec.norm()).contiguous()
    assert torch.isfinite(v).all().item()
    return v, dict(
        source='final_norm_first_32_x_mean',
        documents=int(ids.shape[0]),
        span=int(ids.shape[1]),
        positions=int(ids.numel()),
        dim=int(v.shape[0]),
        raw_norm=raw_norm,
        unit_norm=float(v.norm().item()),
        sha256=u.digest(v.detach().cpu().numpy()),
    )


def make_random_direction(dim, *, seed=RANDOM_SEED, device='cpu'):
    """Return a unit FP32 Gaussian direction from an isolated CPU Generator."""
    assert isinstance(dim, int) and dim > 0
    gen = torch.Generator(device='cpu').manual_seed(seed)
    raw = torch.randn((dim,), generator=gen, dtype=torch.float32, device='cpu')
    raw_norm = float(raw.norm().item())
    assert raw_norm > 0.0 and math.isfinite(raw_norm)
    v = (raw / raw.norm()).to(device=device).contiguous()
    assert torch.isfinite(v).all().item()
    return v, dict(
        source='cpu_generator_normal',
        seed=int(seed),
        dim=int(dim),
        raw_norm=raw_norm,
        unit_norm=float(v.norm().item()),
        sha256=u.digest(v.detach().cpu().numpy()),
    )


def prepare_direction(model, first_x, *, mode, seed=RANDOM_SEED):
    if mode == 'mean':
        return compute_mean_direction(model, first_x)
    if mode == 'random':
        w = model.lm_head.weight
        return make_random_direction(int(w.shape[1]), seed=seed, device=w.device)
    return None, None


def compute_step_shift(
    *,
    mode,
    old,
    p,
    eff_lr,
    wd,
    step,
    exp_avg,
    exp_avg_sq,
    gain,
    along,
    direction=None,
):
    """Return (u, u_new, diff = u_new - u) for lm_head.weight without mutating optimizer state."""
    if mode == 'scale':
        u_step = p - old * (1.0 - eff_lr * wd)
        u_new = u_step * gain
        return u_step, u_new, u_new - u_step
    if mode in ('mean', 'random'):
        u_step = p - old * (1.0 - eff_lr * wd)
        proj = (u_step @ direction).unsqueeze(1) * direction.unsqueeze(0)
        u_new = u_step * gain + (along - gain) * proj
        return u_step, u_new, u_new - u_step
    if mode in ('eps', 'coupled'):
        bc1 = 1.0 - (BETA1 ** step)
        bc2 = 1.0 - (BETA2 ** step)
        mhat = exp_avg / bc1
        vhat = exp_avg_sq / bc2
        sqrt_vhat = torch.sqrt(vhat)
        orig_denom = sqrt_vhat + EPS0
        if mode == 'eps':
            target_denom = sqrt_vhat + gain
            num = 1.0
        else:
            target_denom = torch.sqrt(vhat.mean(dim=0, keepdim=True)) + EPS0
            num = gain
        inv_orig = 1.0 / orig_denom
        inv_target = num / target_denom
        neg_lr_mhat = -eff_lr * mhat
        u_step = neg_lr_mhat * inv_orig
        u_new = neg_lr_mhat * inv_target
        diff = neg_lr_mhat * (inv_target - inv_orig)
        return u_step, u_new, diff
    raise ValueError(f'Unknown mode: {mode!r}')


def make_iteration(
    model,
    opt,
    *,
    at,
    mode,
    gain=1.0,
    along=1.0,
    start=32,
    direction=None,
    base_iteration=None,
):
    """Build one per-arm CUDAGraph-safe iteration closure and its post-run stats reader."""
    assert mode in MODES
    assert isinstance(start, int) and not isinstance(start, bool) and start >= 0
    assert math.isfinite(gain) and math.isfinite(along)
    if mode == 'eps':
        assert gain > 0.0
    if base_iteration is None:
        base_iteration = base.review.common.iteration_for('mixed')

    if mode == 'native':
        assert direction is None

        def read_native_stats(expected_active):
            return dict(
                active_steps=0,
                expected_active_steps=int(expected_active),
                u_squared_norm=0.0,
                u_norm=0.0,
                u_new_squared_norm=0.0,
                u_new_norm=0.0,
                diff_squared_norm=0.0,
                diff_norm=0.0,
                dose_ratio=None,
                nonfinite=False,
                native_passthrough=True,
            )

        return base_iteration, read_native_stats

    w = model.lm_head.weight
    device = w.device
    assert w.ndim == 2 and w.dtype == torch.float32
    matched = [g for g in opt.param_groups if any(param is w for param in g['params'])]
    assert len(matched) == 1, 'lm_head.weight must belong to exactly one optimizer param group'
    group = matched[0]
    assert group['betas'] == (BETA1, BETA2) and group['eps'] == EPS0
    wd = float(group['weight_decay'])
    threshold = float(at + 1 + start)
    gain_f = float(gain)
    along_f = float(along)

    v_dir = None
    if mode in ('mean', 'random'):
        assert direction is not None and direction.shape == (w.shape[1],)
        v_dir = direction.detach().to(device=device, dtype=torch.float32).contiguous()
        assert torch.isfinite(v_dir).all().item()
        assert abs(float(v_dir.norm().item()) - 1.0) < 1e-5
    else:
        assert direction is None

    old_buf = torch.empty_like(w)
    active_steps = torch.zeros((), dtype=torch.int64, device=device)
    u_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
    u_new_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
    diff_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
    nonfinite = torch.zeros((), dtype=torch.bool, device=device)
    zero_f64 = torch.zeros((), dtype=torch.float64, device=device)

    def step_fn(cfg, m, o, x, y, lr, guard=None):
        assert m is model and o is opt
        with torch.no_grad():
            old_buf.copy_(w)
        out = base_iteration(cfg, m, o, x, y, lr, guard)
        with torch.no_grad():
            state = opt.state[w]
            step = state['step']
            active = step > threshold
            eff_lr = group['lr']
            p = w
            u_step, u_new, diff = compute_step_shift(
                mode=mode,
                old=old_buf,
                p=p,
                eff_lr=eff_lr,
                wd=wd,
                step=step,
                exp_avg=state['exp_avg'],
                exp_avg_sq=state['exp_avg_sq'],
                gain=gain_f,
                along=along_f,
                direction=v_dir,
            )
            w.copy_(torch.where(active, p + diff, p))
            active_steps.add_(active.to(dtype=torch.int64))
            u_sq_sum.add_(torch.where(active, u_step.double().square().sum(), zero_f64))
            u_new_sq_sum.add_(torch.where(active, u_new.double().square().sum(), zero_f64))
            diff_sq_sum.add_(torch.where(active, diff.double().square().sum(), zero_f64))
            bad = ~(
                torch.isfinite(w).all()
                & torch.isfinite(u_step).all()
                & torch.isfinite(u_new).all()
                & torch.isfinite(diff).all()
            )
            nonfinite.logical_or_(bad & active)
        return out

    def read_stats(expected_active):
        actual_steps = int(active_steps.item())
        bad_flag = bool(nonfinite.item())
        assert not bad_flag, f'Non-finite lm_head update detected in mode={mode}'
        assert actual_steps == expected_active, (actual_steps, expected_active)
        u_sq = float(u_sq_sum.item())
        u_new_sq = float(u_new_sq_sum.item())
        diff_sq = float(diff_sq_sum.item())
        return dict(
            active_steps=actual_steps,
            expected_active_steps=int(expected_active),
            u_squared_norm=u_sq,
            u_norm=sqrt(u_sq),
            u_new_squared_norm=u_new_sq,
            u_new_norm=sqrt(u_new_sq),
            diff_squared_norm=diff_sq,
            diff_norm=sqrt(diff_sq),
            dose_ratio=sqrt(u_new_sq / u_sq) if u_sq > 0.0 else None,
            nonfinite=bad_flag,
            native_passthrough=False,
        )

    return step_fn, read_stats


def snapshot_code(out):
    code = e115.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e119_train.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


@contextmanager
def patched_engine(*, at, mode, gain, along, start, pilot):
    assert at in AT and start in STARTS and mode in MODES
    assert math.isfinite(gain) and math.isfinite(along)
    if mode == 'eps':
        assert gain > 0.0

    arm_extras = {}
    original_continue_arm = base.continue_arm
    original_iteration_for = base.review.common.iteration_for
    original_seal = u.seal
    intervention_spec = dict(
        mode=mode,
        gain=float(gain),
        along=float(along),
        start=int(start),
        at=int(at),
        pairs=PAIRS,
        pilot=bool(pilot),
        arms=list(ARMS),
        target_parameter='lm_head.weight',
        threshold_step=int(at + 1 + start),
        effective_from_step=int(at + 2 + start),
        random_seed=RANDOM_SEED if mode == 'random' else None,
        beta1=BETA1,
        beta2=BETA2,
        eps0=EPS0,
    )

    def wrapped_continue_arm(out, context, model, opt, bundle, active, tail, plan, arm, pulse_record):
        assert arm in ARMS
        device = tail.device
        stop = plan[0]
        expected_active = max(0, stop - start)

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        tick = perf_counter()
        direction, dir_meta = prepare_direction(model, bundle['x'][0], mode=mode, seed=RANDOM_SEED)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        prep_seconds = perf_counter() - tick
        if direction is not None:
            dir_path = out / 'direction.npy'
            np.save(dir_path, direction.detach().cpu().numpy(), allow_pickle=False)
            dir_meta['file'] = f'{arm}/direction.npy'
            dir_meta['file_sha256'] = u.sha(dir_path)

        step_fn, read_stats = make_iteration(
            model,
            opt,
            at=context['at'],
            mode=mode,
            gain=gain,
            along=along,
            start=start,
            direction=direction,
            base_iteration=original_iteration_for('mixed'),
        )

        def scoped_iteration_for(stream_mode):
            if stream_mode == 'mixed':
                return step_fn
            return original_iteration_for(stream_mode)

        with patch.object(base.review.common, 'iteration_for', scoped_iteration_for):
            result = original_continue_arm(out, context, model, opt, bundle, active, tail, plan, arm, pulse_record)

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        stats = read_stats(expected_active)
        arm_extra = dict(
            arm=arm,
            mode=mode,
            gain=float(gain),
            along=float(along),
            start=int(start),
            threshold_step=int(context['at'] + 1 + start),
            effective_from_step=int(context['at'] + 2 + start),
            expected_active_steps=int(expected_active),
            preprocess_wall_seconds=prep_seconds,
            direction=dir_meta,
            dose=stats,
        )
        u.save(out / 'extra.json', arm_extra)
        arm_extras[arm] = arm_extra
        return result

    def seal_e119(out, metadata):
        expected = 'v5_e113_train_pilot' if pilot else 'v5_e113_train'
        assert metadata['kind'] == expected and tuple(metadata['settings']['variants']) == e115.VARIANTS
        assert tuple(metadata['settings']['arms']) == ARMS
        assert set(arm_extras) == set(ARMS)
        e115.write_contrasts(out, metadata['settings'])
        extra = dict(intervention=intervention_spec, arms=arm_extras)
        u.save(out / 'extra.json', extra)
        synced_settings = dict(metadata['settings'], intervention=intervention_spec)
        u.save(out / 'settings.json', synced_settings)
        original_seal(
            out,
            dict(
                metadata,
                kind=KINDS[pilot],
                settings=synced_settings,
                summary='summary.json',
                extra=extra,
                extra_file='extra.json',
            ),
        )

    with e115.scoring(), \
            patch.object(base, 'ARMS', ARMS), \
            patch.object(base.prepare, 'open_prepared', e115.open_prepared), \
            patch.object(base, 'snapshot_code', snapshot_code), \
            patch.object(base, 'continue_arm', wrapped_continue_arm), \
            patch.object(u, 'seal', seal_e119):
        yield


def run(tag, *, at=2048, mode='native', gain=1.0, along=1.0, start=32, pilot=False):
    assert tag.isidentifier()
    with patched_engine(at=at, mode=mode, gain=gain, along=along, start=start, pilot=pilot):
        return base.run(tag, PAIRS, at, pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--at', type=int, default=2048, choices=AT)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--gain', type=float, default=1.0)
    parser.add_argument('--along', type=float, default=1.0)
    parser.add_argument('--start', type=int, default=32, choices=STARTS)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run(
        args.tag,
        at=args.at,
        mode=args.mode,
        gain=args.gain,
        along=args.along,
        start=args.start,
        pilot=args.pilot,
    )


if __name__ == '__main__':
    main()
