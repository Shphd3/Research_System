"""Run E124 native DCLM pretraining with dynamic value-protected lm_head updates."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import torch

import e70_train as e70
import engine
import universal as u


MODES = ('native', 'scale', 'eps', 'absent', 'coord', 'dose', 'shuffle', 'allcoord')
ROW_MODES = frozenset({'absent', 'coord', 'dose', 'shuffle'})
OLD_V_MODES = frozenset({'coord', 'dose', 'shuffle', 'allcoord'})
KIND = 'v5_e124_train'
DEFAULT_SEED = 2841
DEFAULT_LR = 0.002
DEFAULT_START = 0
DEFAULT_GAIN = 1.0
BETA1, BETA2, EPS0 = 0.9, 0.95, 1e-8
V_EPS = 1e-16
ROLL_SHIFT = 97
TOTAL_STEPS = e70.MARKS[-1]
_original_config_for = e70.config_for
_original_snapshot = e70.snapshot


def validate_options(*, mode, gain, start, lr):
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}, got {mode!r}')
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain):
        raise ValueError(f'gain must be finite real, got {gain!r}')
    if isinstance(start, bool) or not isinstance(start, int) or not (0 <= start <= TOTAL_STEPS):
        raise ValueError(f'start must be int in [0, {TOTAL_STEPS}], got {start!r}')
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f'lr must be finite and > 0, got {lr!r}')
    if mode == 'native' and gain != 1.0:
        raise ValueError(f'native mode requires gain == 1.0, got {gain!r}')
    if mode in ('scale', 'eps') and gain <= 0.0:
        raise ValueError(f'{mode} mode requires gain > 0, got {gain!r}')
    if mode in ('absent', 'coord', 'dose', 'shuffle', 'allcoord') and not (0.0 <= gain <= 1.0):
        raise ValueError(f'{mode} mode requires gain in [0, 1], got {gain!r}')


def config_for(parent, seed, *, mode, gain, start, lr):
    validate_options(mode=mode, gain=gain, start=start, lr=lr)
    cfg = _original_config_for(parent, seed)
    cfg['lr'] = float(lr)
    cfg['e124'] = dict(
        mode=mode,
        gain=float(gain),
        start=int(start),
        lr=float(lr),
        target_parameter='lm_head.weight',
        beta1=BETA1,
        beta2=BETA2,
        eps0=EPS0,
        v_eps=V_EPS if mode in OLD_V_MODES else None,
        roll_shift=ROLL_SHIFT if mode == 'shuffle' else None,
    )
    return cfg


def cost_formulas(mode):
    storage = {
        'native': '0',
        'scale': 'V*D fp32 (old_w)',
        'eps': 'V*D fp32 (old_w)',
        'absent': 'V*D fp32 (old_w) + V bool (seen)',
        'coord': '2*V*D fp32 (old_w, old_v) + V bool (seen)',
        'dose': '2*V*D fp32 (old_w, old_v) + V bool (seen)',
        'shuffle': '2*V*D fp32 (old_w, old_v) + V bool (seen)',
        'allcoord': '2*V*D fp32 (old_w, old_v)',
    }[mode]
    ops = {
        'native': 'none (direct engine.iteration)',
        'scale': 'u=p-old*(1-lr*wd); p+=where(step>start, u*(gain-1), 0)',
        'eps': 'u=p-old*(1-lr*wd); u_new=u*(sqrt(vhat)+eps0)/(sqrt(vhat)+gain); p+=where(step>start, u_new-u, 0)',
        'absent': 'seen.scatter_(0,y,True); u_new=u*gain on ~seen; p+=where(step>start & ~seen, u_new-u, 0)',
        'coord': 'seen.scatter_; r=sqrt(min(1,(mean_row(old_v)+1e-16)/(old_v+1e-16))); b=1-gain*(1-r); u_new=b*u on ~seen',
        'dose': 'same b on ~seen; u_new=u*(||b*u||/||u||) with zero-row guard',
        'shuffle': 'same b on ~seen; su=roll(b,97,-1)*u; u_new=su*(||b*u||/||su||) with zero-row guard',
        'allcoord': 'same b as coord applied to all rows on step>start',
    }[mode]
    return dict(storage=storage, ops=ops)


def compute_modified_step(*, mode, u_step, gain, old_v=None, post_v=None, step=None, seen=None):
    """Return (u_new, row_mask) where row_mask is None (all rows) or [V, 1] bool (~seen)."""
    if mode == 'scale':
        return u_step * gain, None
    if mode == 'eps':
        bc2 = 1.0 - (BETA2 ** step)
        sqrt_vhat = torch.sqrt(post_v / bc2)
        return u_step * ((sqrt_vhat + EPS0) / (sqrt_vhat + gain)), None
    if mode == 'absent':
        return u_step * gain, (~seen).unsqueeze(1)
    if mode in OLD_V_MODES:
        row_mean = old_v.mean(dim=-1, keepdim=True)
        r = torch.sqrt(((row_mean + V_EPS) / (old_v + V_EPS)).clamp_max(1.0))
        b = 1.0 - gain * (1.0 - r)
        bu = b * u_step
        row_mask = None if mode == 'allcoord' else (~seen).unsqueeze(1)
        if mode in ('coord', 'allcoord'):
            return bu, row_mask
        bu_norm = torch.linalg.vector_norm(bu, dim=-1, keepdim=True)
        if mode == 'dose':
            u_norm = torch.linalg.vector_norm(u_step, dim=-1, keepdim=True)
            nonzero = u_norm > 0
            safe_u = torch.where(nonzero, u_norm, u_norm.new_ones(()))
            scale = torch.where(nonzero, bu_norm / safe_u, u_norm.new_zeros(()))
            return u_step * scale, row_mask
        if mode == 'shuffle':
            b_shuf = torch.roll(b, shifts=ROLL_SHIFT, dims=-1)
            su = b_shuf * u_step
            su_norm = torch.linalg.vector_norm(su, dim=-1, keepdim=True)
            nonzero = su_norm > 0
            safe_su = torch.where(nonzero, su_norm, su_norm.new_ones(()))
            u_new = torch.where(nonzero, su * (bu_norm / safe_su), su.new_zeros(()))
            return u_new, row_mask
    raise ValueError(f'Unknown mode: {mode!r}')


def make_iteration(model, opt, *, mode, gain=DEFAULT_GAIN, start=DEFAULT_START, base_iteration=None):
    """Build a CUDAGraph-safe iteration wrapper modifying only lm_head.weight after AdamW."""
    validate_options(mode=mode, gain=gain, start=start, lr=DEFAULT_LR)
    if base_iteration is None:
        base_iteration = engine.iteration

    if mode == 'native':
        def read_native_stats(expected_active):
            return dict(
                active_steps=0,
                expected_active_steps=int(expected_active),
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
    gain_f = float(gain)
    threshold = float(start)
    needs_seen = mode in ROW_MODES
    needs_old_v = mode in OLD_V_MODES

    old_w = torch.empty_like(w)
    old_v = torch.zeros_like(w) if needs_old_v else None
    seen_buf = torch.zeros((w.shape[0],), dtype=torch.bool, device=device) if needs_seen else None
    active_steps = torch.zeros((), dtype=torch.int64, device=device)
    zero_f32 = torch.zeros((), dtype=torch.float32, device=device)

    def step_fn(c, m, o, x, y, lr, guard=None):
        assert m is model and o is opt
        with torch.no_grad():
            old_w.copy_(w)
            if needs_old_v:
                pre_state = opt.state.get(w)
                if pre_state is not None and 'exp_avg_sq' in pre_state:
                    old_v.copy_(pre_state['exp_avg_sq'])
                else:
                    old_v.zero_()
        out = base_iteration(c, m, o, x, y, lr, guard)
        with torch.no_grad():
            state = opt.state[w]
            step = state['step']
            active = step > threshold
            eff_lr = group['lr']
            p = w
            u_step = p - old_w * (1.0 - eff_lr * wd)
            if needs_seen:
                seen_buf.zero_()
                seen_buf.scatter_(0, y.reshape(-1), True)
            u_new, row_mask = compute_modified_step(
                mode=mode,
                u_step=u_step,
                gain=gain_f,
                old_v=old_v,
                post_v=state['exp_avg_sq'] if mode == 'eps' else None,
                step=step if mode == 'eps' else None,
                seen=seen_buf,
            )
            apply_mask = active if row_mask is None else (active & row_mask)
            p.add_(torch.where(apply_mask, u_new - u_step, zero_f32))
            active_steps.add_(active.to(dtype=torch.int64))
        return out

    def read_stats(expected_active):
        actual = int(active_steps.item())
        assert actual == expected_active, (actual, expected_active)
        return dict(
            active_steps=actual,
            expected_active_steps=int(expected_active),
            native_passthrough=False,
        )

    return step_fn, read_stats


def snapshot_code(out, u_mod, modules):
    hashes = _original_snapshot(out, u_mod, modules)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e124_train.py')):
        hashes[str(path)] = u_mod.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return hashes


@contextmanager
def patched_e70(*, seed, mode, gain, start, lr):
    validate_options(mode=mode, gain=gain, start=start, lr=lr)
    original_iteration = engine.iteration
    original_seal = u.seal
    holder = dict(fn=None, read_stats=None)
    t_start = perf_counter()

    def wrapped_config_for(parent, s):
        assert s == seed
        return config_for(parent, s, mode=mode, gain=gain, start=start, lr=lr)

    def lazy_iteration(c, m, o, x, y, rate_lr, guard=None):
        if holder['fn'] is None:
            holder['fn'], holder['read_stats'] = make_iteration(
                m, o, mode=mode, gain=gain, start=start, base_iteration=original_iteration
            )
        return holder['fn'](c, m, o, x, y, rate_lr, guard)

    def seal_e124(out, metadata):
        assert metadata['kind'] == 'v5_e70_train'
        expected_active = max(0, TOTAL_STEPS - start)
        if mode == 'native':
            stats = dict(active_steps=0, expected_active_steps=expected_active, native_passthrough=True)
        else:
            assert holder['read_stats'] is not None
            stats = holder['read_stats'](expected_active)
        settings = dict(
            command=sys.orig_argv,
            seed=int(seed),
            mode=mode,
            gain=float(gain),
            start=int(start),
            lr=float(lr),
            effective_from_step=int(start + 1),
            total_steps=int(TOTAL_STEPS),
            target_parameter='lm_head.weight',
            costs=cost_formulas(mode),
            stats=stats,
            total_wall_seconds=perf_counter() - t_start,
        )
        u.save(out / 'settings.json', settings)
        original_seal(out, dict(metadata, kind=KIND, settings=settings))

    with patch.object(e70, 'config_for', wrapped_config_for), \
            patch.object(e70, 'snapshot', snapshot_code), \
            patch.object(u, 'seal', seal_e124):
        if mode == 'native':
            yield
        else:
            with patch.object(engine, 'iteration', lazy_iteration):
                yield


def run(tag, *, seed=DEFAULT_SEED, mode='native', gain=DEFAULT_GAIN, start=DEFAULT_START, lr=DEFAULT_LR):
    assert tag.isidentifier()
    with patched_e70(seed=seed, mode=mode, gain=gain, start=start, lr=lr):
        return e70.run(tag, seed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--gain', type=float, default=DEFAULT_GAIN)
    parser.add_argument('--start', type=int, default=DEFAULT_START)
    parser.add_argument('--lr', type=float, default=DEFAULT_LR)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run(
        args.tag,
        seed=args.seed,
        mode=args.mode,
        gain=args.gain,
        start=args.start,
        lr=args.lr,
    )


if __name__ == '__main__':
    main()
