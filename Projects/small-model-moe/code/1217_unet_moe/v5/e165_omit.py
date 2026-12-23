"""Replace selected E158 pulse endpoints with their paired skip endpoints."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import e158_retain as retain


u, engine, e99 = retain.u, retain.engine, retain.e99
load_checkpoint = retain.load_checkpoint
KIND = 'v5_e165_omit'
PARENT = 'e149o'
LAYER_PARAMETERS = {
    'qk': ('attn.q_proj.weight', 'attn.k_proj.weight'),
    'v': ('attn.v_proj.weight',),
    'o': ('attn.o_proj.weight',),
    'ffn': ('expert_w1', 'expert_w2'),
    'router': ('router.weight',),
    'gate': ('e149_gate',),
}
GLOBAL_PARAMETERS = {'embedding': 'tok_emb.weight', 'head': 'lm_head.weight'}
SITES = ('qk', 'v', 'o', 'ffn', 'embedding', 'head', 'router', 'gate', 'none', 'all')
ADAM_FIELDS = ('exp_avg', 'exp_avg_sq', 'step')


def parameter_names(model, site):
    if site == 'none':
        return ()
    if site == 'all':
        return tuple(name for name, _ in model.named_parameters())
    if site in GLOBAL_PARAMETERS:
        return (GLOBAL_PARAMETERS[site],)
    return tuple(f'layers.{i}.{suffix}' for i in range(model.depth) for suffix in LAYER_PARAMETERS[site])


@contextmanager
def preserve_rng(device):
    rng = engine.store_rng(device.type)
    try:
        yield
    finally:
        engine.load_rng(rng)


def timed(device, operation, *args):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    tick = perf_counter()
    result = operation(*args)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return result, perf_counter() - tick


@torch.no_grad()
def donor_nll(model, batch):
    """Read full-vocabulary CE in the original flat A order."""
    device = model.lm_head.weight.device
    x = torch.as_tensor(batch['x'], device=device)
    y = torch.as_tensor(batch['y'], device=device)
    training = model.training
    with preserve_rng(device), retain.pulse.native.full_precision(), torch.autocast(device.type, enabled=False):
        model.eval()
        try:
            losses = [F.cross_entropy(model(inputs, last=True)['logits'].float(), gold, reduction='none')
                      for inputs, gold in zip(x.split(retain.start.MICRO), y.split(retain.start.MICRO), strict=True)]
        finally:
            model.train(training)
    return torch.cat(losses).cpu().numpy()


def replay_skip(model, opt, batch, settings, names, apply_pulse):
    """Restore the sealed parent independently and cache selected skip tensors on CPU."""
    device = model.lm_head.weight.device
    origin = settings['origin_checkpoint']
    with preserve_rng(device):
        reference, ref_opt, saved = retain.read.load_checkpoint(Path(origin['path']), sha256=origin['sha256'])
        assert saved['step'] == retain.ORIGIN and saved['fork_config'] == retain.parent_spec(PARENT)
        del saved
        reference.train()
        origin_fingerprint = engine.fingerprint(reference)
        assert origin_fingerprint == engine.fingerprint(model)
        e99.exact_tree(reference.state_dict(), model.state_dict())
        e99.exact_tree(ref_opt.state_dict(), opt.state_dict())
        record = apply_pulse(reference, ref_opt, batch, 'skip')
        assert record['ce'] == 0. and record['active_count'] == 0
        fingerprint = engine.fingerprint(reference)
        parameters = dict(reference.named_parameters())
        cached = {name: (parameters[name].detach().to('cpu', copy=True), {
            field: ref_opt.state[parameters[name]][field].detach().to('cpu', copy=True)
            for field in ADAM_FIELDS}) for name in names}
    return cached, origin_fingerprint, fingerprint


@torch.no_grad()
def replace_endpoint(model, opt, names, cached):
    """Copy selected endpoint tensors in place and audit the actual displacement."""
    parameters = dict(model.named_parameters())
    distances = []
    clocks = {}
    checks = []
    same_bits = retain.start.swap.same_bits
    for name in names:
        parameter = parameters[name]
        weight, source = cached[name]
        old = parameter.detach().clone()
        weight = weight.to(parameter.device)
        parameter.copy_(weight)
        distances.append(torch.stack(((parameter.double() - old.double()).square().sum(),
                                      (parameter.double() - weight.double()).square().sum())))
        checks.append(same_bits(parameter, weight))
        slot = opt.state[parameter]
        before = int(slot['step'].item())
        for field in ADAM_FIELDS:
            value = slot[field]
            expected = source[field].to(value.device)
            value.copy_(expected)
            checks.append(same_bits(value, expected).to(parameter.device))
        clocks[name] = dict(before=before, skip=int(source['step'].item()), after=int(slot['step'].item()))
    if names:
        assert torch.stack(checks).all().item()
        displacement_sq, remaining_sq = torch.stack(distances).sum(0).tolist()
    else:
        displacement_sq = remaining_sq = 0.
    return dict(parameter_names=list(names), parameter_elements=sum(parameters[name].numel() for name in names),
                replacement_l2=math.sqrt(displacement_sq), distance_to_skip_after_l2=math.sqrt(remaining_sq),
                adamw=dict(fields=list(ADAM_FIELDS), exact_to_skip=True, clocks=clocks))


def run(tag, *, site, parent=PARENT, pilot=False):
    assert parent == PARENT and site in SITES
    native_train, native_apply, native_snapshot = retain.train_arm, retain.apply_pulse, retain.snapshot_code
    native_save = u.save
    protocol = dict(reference='Fresh sealed parent followed by the intact E158 skip pulse',
                    recipient_arms=['X', 'Y'], fields=['parameter', *ADAM_FIELDS],
                    boundary='After E158 pulse and before local-0 evaluation or review',
                    donor=dict(file='donor.npz', order='Group-major, context-minor',
                               mask_columns=['X', 'Y'], loss='FP32 full-vocabulary CE'))
    reference = None
    donor_index = None

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e165_omit.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def train_arm(folder, arm, model, opt, cfg, settings, panel, groups, batch, bundle):
        nonlocal reference, donor_index
        device = model.lm_head.weight.device
        names = parameter_names(model, site)
        replay_seconds = 0.
        if reference is None:
            settings.update(site=site, omit_protocol=protocol)
            native_save(folder.parent / 'settings.json', settings)
            reference, replay_seconds = timed(device, replay_skip, model, opt, batch, settings, names, native_apply)
            donor_index = {key: batch[key].copy() for key in ('y', 'arm_mask')}
        else:
            for key, value in donor_index.items():
                np.testing.assert_array_equal(batch[key], value)
        cached, origin_fingerprint, skip_fingerprint = reference
        native_seconds = None

        def apply(live, optimizer, pulse_batch, active_arm):
            nonlocal native_seconds
            before, before_seconds = timed(device, donor_nll, live, pulse_batch)
            record, native_seconds = timed(device, native_apply, live, optimizer, pulse_batch, active_arm)

            def intervene():
                factual = engine.fingerprint(live)
                replaced = names if active_arm != 'skip' else ()
                receipt = replace_endpoint(live, optimizer, replaced, cached)
                endpoint = engine.fingerprint(live) if replaced else factual
                if active_arm == 'skip' or site == 'all':
                    assert endpoint == skip_fingerprint
                return dict(receipt, factual_fingerprint=factual, endpoint_fingerprint=endpoint)

            receipt, intervention_seconds = timed(device, intervene)
            after, after_seconds = timed(device, donor_nll, live, pulse_batch)
            tick = perf_counter()
            path = folder / 'donor.npz'
            np.savez_compressed(path, y=pulse_batch['y'], arm_mask=pulse_batch['arm_mask'], before=before, after=after)
            artifact = dict(file=path.name, sha256=u.sha(path), rows=len(before))
            receipt.update(site=site, origin_fingerprint=origin_fingerprint, skip_fingerprint=skip_fingerprint,
                           donor=artifact, extra_wall_seconds=dict(skip_replay=replay_seconds,
                               endpoint_audit_and_copy=intervention_seconds, donor_before=before_seconds,
                               donor_after=after_seconds, donor_persist=perf_counter() - tick))
            return dict(record, omit=receipt)

        def save(path, value):
            if path == folder / 'pulse.json':
                value['omit']['pulse_wrapper_wall_seconds'] = value['update_wall_seconds']
                value['update_wall_seconds'] = native_seconds
            return native_save(path, value)

        with patch.object(retain, 'apply_pulse', apply), patch.object(u, 'save', save):
            return native_train(folder, arm, model, opt, cfg, settings, panel, groups, batch, bundle)

    with patch.object(retain, 'train_arm', train_arm), patch.object(retain, 'snapshot_code', snapshot), \
            patch.object(retain, 'KIND', KIND):
        return retain.run(tag, parent=parent, pilot=pilot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--site', choices=SITES, required=True)
    parser.add_argument('--parent', choices=(PARENT,), default=PARENT)
    parser.add_argument('--pilot', action='store_true')
    return run(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
