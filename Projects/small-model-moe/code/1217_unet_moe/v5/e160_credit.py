"""Change credit assignment only during the E158 cross-document pulse."""
import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import shutil
from unittest.mock import patch

import torch
from torch.nn import functional as F

import e158_retain as retain
from pyramid import _disable_autocast


u, e99, read = retain.u, retain.e99, retain.read
MODES = ('base', 'scale', 'straight', 'joint')
KIND = 'v5_e160_credit'
REFERENCES = {'e158n': 'e145bn', 'e158o': 'e149o'}
GROUPS = ('gate', 'head', 'QK', 'V', 'O', 'FFN', 'router', 'embedding', 'norm', 'other')
LAYER_GROUPS = {
    'e149_gate': 'gate', 'attn.q_proj.weight': 'QK', 'attn.k_proj.weight': 'QK',
    'attn.v_proj.weight': 'V', 'attn.o_proj.weight': 'O', 'expert_w1': 'FFN',
    'expert_w2': 'FFN', 'router.weight': 'router', 'norm1.weight': 'norm',
    'norm2.weight': 'norm',
}
TOP_GROUPS = {'lm_head.weight': 'head', 'tok_emb.weight': 'embedding', 'final_norm.weight': 'norm'}


def open_references(home):
    """Bind the two completed E158 runs using only their manifests and pulse receipts."""
    names = tuple(f'{arm}/pulse.json' for arm in retain.ARMS)
    manifests, bindings, factors = {}, {}, {}
    for tag, parent in REFERENCES.items():
        root = home / tag
        manifest, binding = e99.open_seal(root, names)
        settings = manifest['settings']
        assert manifest['kind'] == retain.KIND and settings['pilot'] is False
        assert (settings['parent'], settings['origin_step'], settings['pairs']) == (parent, retain.ORIGIN, 'e120')
        assert tuple(settings['arms']) == retain.ARMS
        assert (settings['lr'], settings['lb'], settings['head_beta'], settings['pulse_micro']) == (
            retain.LR, retain.LB, retain.HEAD_BETA, retain.start.MICRO)
        assert set(manifest['finish']['arms']) == set(retain.ARMS)
        factors[tag] = {}
        for arm, name in zip(retain.ARMS, names, strict=True):
            pulse = u.read(root / name)
            active = retain.clock(arm, 0)['pulse_active']
            assert (pulse['arm'], pulse['count'], pulse['active_count'], pulse['lr']) == (
                arm, retain.start.SLOTS, active, retain.LR)
            assert manifest['finish']['arms'][arm]['pulse'] == 'pulse.json'
            factor = pulse['clip_factor']
            assert 0. < factor <= 1., (tag, arm, factor)
            factors[tag][arm] = factor
        manifests[tag], bindings[tag] = manifest, binding
    return manifests, bindings, factors


def straight_output(x, z, gate, strength):
    """Keep E149's values and gate VJP while dropping the product's read VJP."""
    with _disable_autocast(z.device):
        dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        weight, bias = gate[:, :-1].to(dtype), gate[:, -1].to(dtype)
        score = F.linear(x.detach().to(dtype), weight, bias)
        alpha = (strength * score.tanh()).to(z.dtype).unsqueeze(-1)
    heads = z.unflatten(-1, (bias.numel(), -1))
    return (heads + alpha * heads.detach()).flatten(-2)


def parameter_group(name, depth):
    module, index, suffix = (name.split('.', 2) if name.startswith('layers.') else ('', '', ''))
    if module == 'layers' and index in map(str, range(depth)) and suffix in LAYER_GROUPS:
        return LAYER_GROUPS[suffix]
    return TOP_GROUPS[name] if name in TOP_GROUPS else 'other'


@torch.no_grad()
def gradient_audit(model, params):
    """Reduce every live gradient to a scalar before copying group statistics to the host."""
    groups = dict.fromkeys(GROUPS, 0.)
    other = []
    named = tuple(model.named_parameters())
    assert all(p is q for (_, p), q in zip(named, params, strict=True))
    for name, param in named:
        assert param.grad is not None, name
    squares = torch.stack([p.grad.detach().double().square().sum() for _, p in named]).tolist()
    for (name, _), value in zip(named, squares, strict=True):
        group = parameter_group(name, model.depth)
        groups[group] += value
        if group == 'other':
            other.append(name)
    return dict(unclipped_grad_sq_by_group=groups, unclipped_grad_sq_total=math.fsum(groups.values()),
                other_parameter_names=other)


def pulse_update(native, mode, reference):
    def apply(model, opt, batch, arm):
        fixed = arm != 'skip' and mode in ('scale', 'joint')
        straight = arm != 'skip' and mode in ('straight', 'joint')
        native_read = read.read_correction
        native_clip = torch.nn.utils.clip_grad_norm_
        audit = {}

        def correction(x, v, z, gate, *, mode, strength):
            if mode == 'output':
                return straight_output(x, z, gate, strength)
            return native_read(x, v, z, gate, mode=mode, strength=strength)

        @torch.no_grad()
        def clip(parameters, max_norm, *, foreach, error_if_nonfinite):
            params = tuple(parameters)
            audit.update(gradient_audit(model, params))
            grads = [p.grad for p in params]
            if fixed:
                norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.)), 2.)
                assert norm.isfinite().item()
                torch._foreach_mul_(grads, reference[arm])
            else:
                norm = native_clip(params, max_norm, foreach=foreach, error_if_nonfinite=error_if_nonfinite)
            post = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.)), 2.)
            audit['post_clip_grad_norm'] = post.item()
            return norm

        read_scope = patch.object(read, 'read_correction', correction) if straight else nullcontext()
        with read_scope, patch.object(torch.nn.utils, 'clip_grad_norm_', clip):
            record = native(model, opt, batch, arm)
        assert math.isclose(record['grad_norm'] ** 2, audit['unclipped_grad_sq_total'], rel_tol=1.e-5)
        factor = reference[arm] if fixed else record['clip_factor']
        return dict(record, **audit, clip_factor=factor, fixed_clip_factor_applied=fixed,
                    straight_read_gradient_applied=straight)

    return apply


def run(tag, *, mode, pilot=False):
    assert tag.isidentifier() and mode in MODES
    home = u.ROOT / 'analysis'
    assert not (home / tag).exists()
    manifests, bindings, factors = open_references(home)
    native_inputs, native_snapshot, native_seal = retain.open_inputs, retain.snapshot_code, u.seal
    policy = dict(mode=mode, reference_run='e158n', reference_field='clip_factor',
                  reference_clip_factors=factors, reference_bindings=bindings,
                  fixed_clip_note='On X and Y, scale and joint multiply raw gradients by the archived coefficient. The resulting norm may exceed 1.',
                  skip='E158o update', review='E158o review', timing='Pulse timing includes E160 gradient diagnostics.')
    suffix = '_pilot' if pilot else ''

    def open_inputs(parent, steps):
        cfg, panel, groups, rows, fixed, sources, certificates = native_inputs(parent, steps)
        for manifest in manifests.values():
            assert manifest['sources']['panel'] == sources['panel']
            assert tuple(manifest['certificates']) == certificates
            assert manifest['settings']['fixed_last_group_indices'] == fixed
        origin = sources['continuation_parent']
        assert manifests['e158o']['settings']['origin_checkpoint'] == dict(
            path=str(Path(origin['path']) / 'final.pt'), sha256=origin['files']['final.pt'])
        return cfg, panel, groups, rows, fixed, dict(sources, **bindings), certificates

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e160_credit.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal(out, metadata):
        assert metadata['kind'] == retain.KIND + suffix and metadata['settings']['parent'] == 'e149o'
        native_seal(out, dict(metadata, kind=KIND + suffix, credit=policy))

    with patch.object(retain, 'open_inputs', open_inputs), patch.object(retain, 'snapshot_code', snapshot), \
            patch.object(retain, 'apply_pulse', pulse_update(retain.apply_pulse, mode, factors['e158n'])), \
            patch.object(u, 'seal', seal):
        return retain.run(tag, parent='e149o', pilot=pilot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--pilot', action='store_true')
    return run(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
