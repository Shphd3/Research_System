"""Single-arm write protection on a sealed E110 reference trajectory."""
from contextlib import contextmanager
from pathlib import Path

import torch

import e109_delta as delta
import e110_review as review
from e106_swap import same_bits


start, u = review.start, review.u
ARMS = review.ARMS
MODES = ('native', 'remove', 'sham', 'protect', 'random')


def _signs(name, tensor, seed):
    width = tensor.shape[-1]
    signs = delta._column_signs(name, width, seed, tensor.device)
    if width > 1:
        # A uniform draw would only preserve or reverse the whole tensor.
        signs[-1] = torch.where((signs == signs[0]).all(), -signs[-1], signs[-1])
    return signs


class SingleKeep:
    """Install a single-world intervention in one model and restore learned_t.

    Snapshots may be on CPU or on the model device. Use sequential contexts
    and call audit inside a context to inspect the realized FP32 displacement.
    Groups map names to tuples of native parameter names.
    """

    @torch.no_grad()
    def __init__(self, model, learned_s, reference_s, learned_t, reference_t, groups):
        self.model = model
        self.groups = {group: tuple(names) for group, names in groups.items()}
        self._params = dict(model.named_parameters())
        self._state = model.state_dict(keep_vars=True)
        self._buffers = dict(model.named_buffers())
        self._extra_buffers = {name: value.detach().clone() for name, value in self._buffers.items()
                               if name not in self._state}
        device = next(model.parameters()).device
        for names in self.groups.values():
            assert len(names) == len(set(names)) and set(names) <= self._params.keys()
        endpoints = (learned_s, reference_s, learned_t, reference_t)
        self._snapshots = tuple({} for _ in endpoints)
        checks = []
        for source, snapshot in zip(endpoints, self._snapshots, strict=True):
            assert source.keys() == self._state.keys()
            for name, live in self._state.items():
                value = source[name]
                assert live.device == device and value.device in (torch.device('cpu'), device)
                assert (value.shape, value.dtype) == (live.shape, live.dtype), name
                copy = value.detach().to(device=device, copy=True)
                if name in self._params:
                    assert live.dtype == torch.float32
                    checks.append(copy.isfinite().all())
                else:
                    checks.append(same_bits(copy, live))
                snapshot[name] = copy
        assert all(buffer.device == device for buffer in self._buffers.values())
        assert torch.stack(checks).all().item(), 'Nonfinite parameters or unequal fixed state'
        self._learned_s, self._reference_s, self._learned_t, self._reference_t = self._snapshots

    def _target(self, name, mode, seed):
        native = self._learned_t[name]
        reference = self._reference_t[name]
        if mode == 'native':
            return native, native
        if mode == 'remove':
            return reference, reference
        base = reference.double()
        current = native.double()
        if mode == 'sham':
            ideal = base + (current - base)
        else:
            increment = self._learned_s[name].double() - self._reference_s[name].double()
            ideal = base + increment
            if mode == 'random':
                displacement = ideal.float().double() - current
                ideal = current + _signs(name, displacement, seed) * displacement
        return ideal.float(), ideal

    @torch.no_grad()
    def _restore(self):
        for name, value in self._state.items():
            value.copy_(self._learned_t[name])
        for name, value in self._extra_buffers.items():
            self._buffers[name].copy_(value)

    @torch.no_grad()
    def verify_restored(self):
        checks = [same_bits(value, self._learned_t[name]) for name, value in self._state.items()]
        checks.extend(same_bits(self._buffers[name], value) for name, value in self._extra_buffers.items())
        assert torch.stack(checks).all().item(), 'Work model differs from learned_t'

    @contextmanager
    def intervene(self, *, group, mode, seed=111):
        """Yield the work model with only the specified group intervened on."""
        assert mode in MODES
        names = self.groups[group]
        try:
            with torch.no_grad():
                self._restore()
                checks = []
                for name in names:
                    value, _ = self._target(name, mode, seed)
                    self._params[name].copy_(value)
                    check = same_bits(value, self._learned_t[name]) if mode == 'sham' else value.isfinite().all()
                    checks.append(check)
                if checks:
                    assert torch.stack(checks).all().item(), 'Sham mismatch or nonfinite intervention'
            yield self.model
        finally:
            self._restore()

    @torch.no_grad()
    def metrics(self):
        """Return group statistics for D_s=T_s−R_s and D_t=T_t−R_t."""
        rows = []
        for name in self._params:
            ds = self._learned_s[name].double() - self._reference_s[name].double()
            dt = self._learned_t[name].double() - self._reference_t[name].double()
            rows.append(torch.stack((ds.square().sum(), dt.square().sum(), (ds * dt).sum(),
                                     (ds - dt).square().sum())))
        stats = dict(zip(self._params, torch.stack(rows).cpu().tolist(), strict=True))
        result = {}
        for group, names in self.groups.items():
            ds2, dt2, dot, displacement2 = (sum(stats[name][i] for name in names) for i in range(4))
            result[group] = dict(parameters=sum(self._params[name].numel() for name in names),
                                 ds_squared_norm=ds2, dt_squared_norm=dt2, dot=dot,
                                 retention=dot / ds2 if ds2 else None,
                                 cosine=dot / (ds2 * dt2) ** .5 if ds2 and dt2 else None,
                                 displacement_squared_norm=displacement2)
        return result

    @torch.no_grad()
    def audit(self, *, group, mode, seed=111):
        """Verify the live intervention and quantify the selected displacement."""
        assert mode in MODES
        names = set(self.groups[group])
        checks, stats = [], []
        for name, live in self._state.items():
            reference = self._learned_t[name]
            if name in names:
                expected, ideal = self._target(name, mode, seed)
                checks.append(same_bits(live, expected))
                base = reference.double()
                actual = live.double()
                ideal = ideal.double()
                stats.append(torch.stack(((actual - base).square().sum(), (ideal - base).square().sum(),
                                          (actual - ideal).square().sum())))
            else:
                checks.append(same_bits(live, reference))
        checks.extend(same_bits(self._buffers[name], value) for name, value in self._extra_buffers.items())
        assert torch.stack(checks).all().item(), 'Work model differs from the requested intervention'
        actual, ideal, rounding = torch.stack(stats).sum(0).cpu().tolist() if stats else (0., 0., 0.)
        return dict(exact=True, actual_squared_norm=actual, ideal_squared_norm=ideal, rounding_squared_norm=rounding)


def _point(binding, arm, filename, clock, receipt):
    relative = f'{arm}/{filename}'
    digest = binding['files'][relative]
    assert receipt == dict(clock, sha256=digest)
    return dict(receipt, path=str(Path(binding['path']) / relative), file=relative)


def open_review(path):
    """Verify the sealed four-arm review and return inputs and weight receipts."""
    path = Path(path)
    meta, binding = review.swap.open_complete(path)
    pilot = meta['kind'] == 'v5_e110_review_pilot'
    assert meta['kind'] in ('v5_e110_review', 'v5_e110_review_pilot')
    settings, finish = (u.read(path / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    assert settings['pilot'] == pilot and settings['arms'] == list(ARMS)
    assert settings['parent'].isidentifier()
    parent = path.parent / settings['parent']
    cfg, spec, at, rows, groups, held, arrays, stream, labels, arms, sources = review.open_parent(parent)
    for name, receipt in meta['sources'].items():
        review.review.check_reference(sources[name], receipt)
    stop, facts, dev, weights = review.schedule(pilot)
    assert (settings['origin_step'], settings['review_steps'], settings['coordinate']) == (at, stop, start.COORDINATE)
    assert (settings['start'], settings['start_tokens']) == start.coordinate(at)
    assert (settings['lr'], settings['lb'], settings['tokens_per_review_step']) == (
        review.LR, review.LB, start.e99.TOKENS_PER_STEP)
    assert settings['binding_local_steps'] == list(facts) and settings['natural_dev_local_steps'] == list(dev)
    assert settings['weight_local_steps'] == list(weights) and settings['candidate_order'] == list(review.review.WORLDS)
    assert settings['stream_sha256'] == stream['stream_sha256'] and settings['dev_sha256'] == u.digest(held)
    assert settings['random_seed'] == stream['random_seed'] and cfg == u.read(path / 'config.json')
    assert finish['registration_arm'] == 'Y' and finish['checkpoint'] == finish['arms']['Y']['checkpoint']
    assert set(finish['arms']) == set(ARMS) and binding['files']['final.pt'] == binding['files']['Y/final.pt']
    points = {}
    for arm in ARMS:
        record = u.read(path / arm / 'finish.json')
        assert record == finish['arms'][arm] and record['arm'] == arm and record['mode'] == settings['mode']
        assert u.read(path / arm / 'config.json') == cfg and record['parent_checkpoint'] == arms[arm]['checkpoint']
        step, tokens = start.coordinate(at, stop)
        assert (record['origin_step'], record['review_steps'], record['step'], record['tokens']) == (at, stop, step, tokens)
        assert record['reload']['exact'] and (record['reload']['step'], record['reload']['tokens']) == (step, tokens)
        assert record['targets'] == stop * start.e99.TOKENS_PER_STEP
        assert set(record['weights']) == {f'weights_{k}.pt' for k in weights}
        for name in ('updates.npz', *(f'facts_{k}.npz' for k in facts), *(f'dev_{k}.npz' for k in dev)):
            assert f'{arm}/{name}' in binding['files']
        active = arms[arm]['checkpoint']['active_count']
        points[arm] = {}
        for k, source, receipt in ((0, sources['pulse'], arms[arm]['checkpoint']), (stop, binding, record['checkpoint'])):
            clock = start.checkpoint_clock(origin_step=at, arm=arm, review_steps=k, active_count=active)
            points[arm][k] = _point(source, arm, 'final.pt', clock, receipt)
        for k in weights:
            name = f'weights_{k}.pt'
            step, tokens = start.coordinate(at, k)
            points[arm][k] = _point(binding, arm, name, dict(local=k, step=step, tokens=tokens), record['weights'][name])
    return dict(cfg=cfg, spec=spec, at=at, rows=rows, groups=groups, held=held, arrays=arrays, labels=labels,
                settings=settings, pilot=pilot, points=points, bindings=dict(sources, review=binding))


def load_weights(context, arm, k):
    """Return the CPU state_dict and its sealed receipt for one arm and point."""
    receipt = context['points'][arm][k].copy()
    path = Path(receipt['path'])
    digest = receipt['sha256']
    assert u.sha(path) == digest
    full = path.name == 'final.pt'
    saved = torch.load(path, map_location='cpu', weights_only=not full)
    if full:
        assert saved['config'] == context['cfg']
        clock = start.check_clock(saved)
        assert (clock['origin_step'], clock['arm'], clock['review_steps']) == (context['at'], arm, k)
        assert all(receipt[key] == value for key, value in clock.items())
        saved = saved['model']
    else:
        step, tokens = start.coordinate(context['at'], k)
        assert (receipt['local'], receipt['step'], receipt['tokens']) == (k, step, tokens)
    assert u.sha(path) == digest
    return saved, receipt
