"""Load sealed E112 starts and isolate a fixed, co-decayed displacement."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from math import sqrt
from pathlib import Path

import torch

import e112_lock as lock
import e112_residue as residue


keep, start, u = lock.keep, lock.start, lock.u
POLICIES = ('native', 'protect', 'random', 'direct')
ADAMW_KEY = 'decoupled_weight_decay'


def group_definitions(model):
    atoms, unions = keep.delta._group_definitions(model)
    return dict(atoms, **unions, VO_FFN=unions['VO'] + unions['FFN'])


def _check_command(settings, tag):
    command = settings['command']
    script = next(i for i, word in enumerate(command) if Path(word).name == 'e112_lock.py')
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--pilot', action='store_true')
    args, unknown = parser.parse_known_args(command[script + 1:])
    assert not unknown and (args.tag, args.parent, args.pilot) == (tag, settings['parent'], settings['pilot'])


def open_lock(path):
    """Open an E112 lock and its original E110 review binding."""
    path = Path(path)
    meta, binding = lock.review.swap.open_complete(path)
    assert meta['kind'] in ('v5_e112_lock_pilot', 'v5_e112_lock')
    settings, finish = (u.read(path / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    pilot = meta['kind'] == 'v5_e112_lock_pilot'
    assert settings['pilot'] == pilot and settings['parent'].isidentifier()
    _check_command(settings, path.name)
    context = keep.open_review(path.parent / settings['parent'])
    sources = context['bindings']
    assert meta['sources'].keys() == sources.keys()
    for name, receipt in meta['sources'].items():
        lock.review.review.check_reference(sources[name], receipt)
    cfg, at = context['cfg'], context['at']
    k = lock.lock_point(context, pilot)
    step, tokens = start.coordinate(at, k)
    assert cfg == u.read(path / 'config.json')
    assert (settings['origin_step'], settings['local'], settings['step'], settings['tokens']) == (at, k, step, tokens)
    assert (settings['coordinate'], settings['lr'], settings['lb'], settings['pulse_micro']) == (
        start.COORDINATE, start.LR, start.LB, start.MICRO)
    assert settings['mode'] == 'mixed' and settings['arms'] == list(lock.WORLDS)
    pulse_settings = u.read(Path(sources['pulse']['path']) / 'settings.json')
    assert settings['origin_checkpoint'] == pulse_settings['origin_checkpoint']
    assert settings['round_index'] == pulse_settings['round_index']
    assert settings['stream_sha256'] == context['settings']['stream_sha256']
    assert set(finish['arms']) == set(lock.WORLDS) and finish['registration_arm'] == 'Y'
    files = binding['files']
    assert finish['checkpoint'] == finish['arms']['Y']['checkpoint']
    assert files['final.pt'] == files['Y/final.pt']
    arms, definitions = {}, {}
    for arm in lock.WORLDS:
        folder = path / arm
        record = u.read(folder / 'finish.json')
        assert record == finish['arms'][arm] and (record['arm'], record['local']) == (arm, k)
        assert u.read(folder / 'config.json') == cfg
        source = context['points'][arm][0]
        assert record['parent_checkpoint'] == {name: value for name, value in source.items()
                                               if name not in ('path', 'file')}
        assert record['archived_weights'] == context['points'][arm][k]
        assert record['updates']['exact'] and record['weights_exact']
        assert record['reload']['exact'] and (record['reload']['step'], record['reload']['tokens']) == (step, tokens)
        relative = f'{arm}/final.pt'
        clock = start.checkpoint_clock(origin_step=at, arm=arm, review_steps=k, active_count=start.SLOTS)
        assert record['checkpoint_file'] == relative
        assert record['checkpoint'] == dict(clock, sha256=files[relative])
        assert set(record['increments']) == {'D0', 'D'}
        for name in ('D0', 'D'):
            inc = record['increments'][name]
            relative = f'{arm}/{name}.pt'
            assert (inc['file'], inc['sha256']) == (relative, files[relative])
        for name in ('updates.npz', 'blocks.json', 'timing.json', 'metrics.json', 'groups.json'):
            assert f'{arm}/{name}' in files
        assert (record['timing'], record['metrics']) == ('timing.json', 'metrics.json')
        assert record['increments']['D']['elements'] == record['reconstruction']['elements']
        definitions[arm] = u.read(folder / 'groups.json')
        arms[arm] = record
    assert definitions['X'] == definitions['Y']
    names = dict(definitions['Y']['atomic'], **definitions['Y']['unions'])
    names['VO_FFN'] = names['VO'] + names['FFN']
    stream = u.read(Path(sources['stream']['path']) / 'manifest.json')
    return dict(context, stream=stream, lock_settings=settings, arms=arms, k=k,
                definitions={name: tuple(members) for name, members in names.items()},
                bindings=dict(sources, lock=binding))


def _exact(actual, expected):
    if torch.is_tensor(expected):
        assert torch.is_tensor(actual)
        assert (actual.shape, actual.dtype, actual.device) == (expected.shape, expected.dtype, expected.device)
        assert keep.same_bits(actual, expected).item()
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _exact(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        for left, right in zip(actual, expected, strict=True):
            _exact(left, right)
    else:
        assert type(actual) is type(expected) and actual == expected


def check_optimizer_reload(opt, actual, source):
    """Compare loaded AdamW state with at most the explicit PyTorch key addition."""
    groups, additions = [], []
    for i, (live, saved) in enumerate(zip(actual['param_groups'], source['param_groups'], strict=True)):
        if (ADAMW_KEY not in saved and live.keys() - saved.keys() == {ADAMW_KEY}
                and type(opt) is torch.optim.AdamW and live[ADAMW_KEY] is True):
            saved = dict(saved, **{ADAMW_KEY: True})
            additions.append(dict(group=i, key=ADAMW_KEY, value=True))
        groups.append(saved)
    _exact(actual, dict(source, param_groups=groups))
    return additions


def _increment_kind(policy):
    assert policy in POLICIES
    return {'native': None, 'protect': 'D', 'random': 'D', 'direct': 'D0'}[policy]


def load_arm(context, arm, *, policy):
    """Return model, optimizer, optional arm-bound increment and reload receipt."""
    kind = _increment_kind(policy)
    record = context['arms'][arm]
    checkpoint = record['checkpoint']
    assert checkpoint['arm'] == arm
    root = Path(context['bindings']['lock']['path'])
    model, opt, saved = start.load_pulse(root / record['checkpoint_file'], sha256=checkpoint['sha256'])
    assert saved['config'] == context['cfg']
    assert start.check_clock(saved) == {key: value for key, value in checkpoint.items() if key != 'sha256'}
    live_model, live_opt, live_rng = start.live_state(model, opt)
    _exact(live_model, saved['model'])
    _exact(live_rng, saved['rng'])
    additions = check_optimizer_reload(opt, live_opt, saved['optimizer'])
    increment = None
    if kind is not None:
        receipt = record['increments'][kind]
        path = root / receipt['file']
        assert u.sha(path) == receipt['sha256']
        values = torch.load(path, map_location='cpu', weights_only=True)
        params = dict(model.named_parameters())
        assert values.keys() == params.keys()
        assert len(values) == receipt['tensors'] and sum(value.numel() for value in values.values()) == receipt['elements']
        checks = []
        for name, value in values.items():
            assert value.dtype == params[name].dtype == torch.float32 and value.shape == params[name].shape, name
            checks.append(value.isfinite().all())
        assert torch.stack(checks).all().item(), 'Nonfinite sealed displacement'
        increment = dict(arm=arm, checkpoint_sha256=checkpoint['sha256'], kind=kind,
                         sha256=receipt['sha256'], values=values)
    model.train()
    return model, opt, increment, dict(exact=True, checkpoint=checkpoint, adamw_key_additions=additions)


def _base_digest(model):
    digest = sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(repr((name, str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _nbytes(tensor):
    return tensor.numel() * tensor.element_size()


class Guard:
    """Split once, use ordinary AdamW steps, and merge only inside effective(h).

    The lock's checkpoint receipt identifies the arm and the absolute origin of
    h. Save model/optimizer/RNG separately from state_dict(h). On resume load
    that base first, then call from_state_dict with the original lock receipt.
    """

    @torch.no_grad()
    def __init__(self, model, opt, *, arm, checkpoint, group, policy, increment=None, lr=start.LR, seed=111):
        kind = _increment_kind(policy)
        self._initialize(model, opt, arm, checkpoint, group, policy, lr, seed)
        self._check_clock(0)
        self.source_sha256 = None
        self._entries = {}
        if kind is not None:
            assert (increment['arm'], increment['checkpoint_sha256'], increment['kind']) == (
                arm, self.checkpoint_sha256, kind)
            self.source_sha256 = increment['sha256']
            checks = []
            staged = {}
            for name in self.names:
                param = self.params[name]
                source = increment['values'][name]
                assert source.shape == param.shape and source.dtype == param.dtype == torch.float32, name
                delta = source.to(device=param.device, copy=True)
                if policy == 'random':
                    delta.mul_(keep._signs(name, delta, seed).float())
                base = param - delta
                removed = param.double() - base.double()
                compact = removed.float()
                if torch.equal(compact.double(), removed):
                    removed = compact
                merged = (base.double() + removed.double()).float()
                # Preserve original bits at h=0 even when subtraction loses them.
                mismatch = merged.contiguous().view(torch.int32) != param.contiguous().view(torch.int32)
                indices = mismatch.flatten().nonzero().flatten()
                original = param.flatten()[indices]
                merged.flatten()[indices] = original
                checks.extend((delta.isfinite().all(), param.isfinite().all(), base.isfinite().all(),
                               removed.isfinite().all(), keep.same_bits(merged, param)))
                staged[name] = base
                self._entries[name] = dict(delta=delta, removed=removed, indices=indices, original=original)
            if checks:
                assert torch.stack(checks).all().item(), 'Nonfinite split or inexact initial reconstruction'
            for name, base in staged.items():
                self.params[name].copy_(base)
        else:
            assert increment is None

    def _initialize(self, model, opt, arm, checkpoint, group, policy, lr, seed):
        assert arm in lock.WORLDS and checkpoint['arm'] == arm
        clock = start.check_clock(checkpoint)
        self.model, self.opt = model, opt
        self.arm, self.group, self.policy, self.lr, self.seed = arm, group, policy, lr, seed
        self.start_step, self.checkpoint_sha256 = clock['step'], checkpoint['sha256']
        self.params, self.layout = residue._layout(model, opt)
        self.names = group_definitions(model)[group]
        self._active = False
        self.optimizer_contract = self._optimizer_metadata()
        self._decay = {}
        for names, options in zip(self.layout, opt.param_groups, strict=True):
            live_lr = options['lr']
            expected = live_lr.new_tensor(lr) * options['scale'] if torch.is_tensor(live_lr) else lr * options['scale']
            for name in names:
                self._decay[name] = 1 - float(expected) * options['weight_decay']

    def _optimizer_metadata(self):
        return tuple((group['betas'], group['eps'], group['weight_decay'], group['scale'])
                     for group in self.opt.param_groups)

    @torch.no_grad()
    def _check_clock(self, h):
        assert type(h) is int and h >= 0
        params, layout = residue._layout(self.model, self.opt)
        assert layout == self.layout and all(params[name] is value for name, value in self.params.items())
        assert self._optimizer_metadata() == self.optimizer_contract
        device = next(iter(params.values())).device
        checks = [self.opt.state[param]['step'].eq(self.start_step + h).to(device) for param in params.values()]
        for group in self.opt.param_groups:
            live = group['lr']
            rate = live.new_tensor(self.lr) * group['scale'] if torch.is_tensor(live) else self.lr * group['scale']
            checks.append(torch.as_tensor(live == rate, device=device))
        assert torch.stack(checks).all().item(), 'AdamW clock or fixed learning rate mismatch'

    @contextmanager
    def effective(self, h):
        """Yield the same model with merged evaluation weights, then restore its base."""
        assert not self._active, 'Effective contexts cannot be nested'
        self._check_clock(h)
        self._active = True
        base = {}
        try:
            with torch.no_grad():
                for name, entry in self._entries.items():
                    param = self.params[name]
                    base[name] = param.detach().clone()
                    effective = (param.double() + entry['removed'].double() * (self._decay[name] ** h)).float()
                    if h == 0:
                        effective.flatten()[entry['indices']] = entry['original']
                    param.copy_(effective)
                yield self.model
        finally:
            with torch.no_grad():
                for name, value in base.items():
                    self.params[name].copy_(value)
            self._active = False

    def audit_initial(self, x, expected, *, bf16):
        """Compare a caller-supplied lock-point forward with its reconstructed forward."""
        with self.effective(0) as model, torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
            _exact(model(x), expected)
        return dict(exact=True, step=self.start_step)

    @torch.no_grad()
    def metrics(self):
        rows = [torch.stack((entry['delta'].double().square().sum(), entry['removed'].double().square().sum(),
                             (entry['delta'].double() - entry['removed'].double()).square().sum()))
                for entry in self._entries.values()]
        applied, removed, rounding = torch.stack(rows).sum(0).tolist() if rows else (0., 0., 0.)
        return dict(elements=sum(entry['delta'].numel() for entry in self._entries.values()),
                    applied_norm=sqrt(applied), removed_norm=sqrt(removed), removal_rounding_norm=sqrt(rounding),
                    random_norm=sqrt(applied) if self.policy == 'random' else None,
                    extra_bytes=sum(_nbytes(value) for entry in self._entries.values() for value in entry.values()),
                    restoration_bytes=sum(_nbytes(self.params[name]) for name in self._entries),
                    initial_correction_elements=sum(entry['indices'].numel() for entry in self._entries.values()))

    @torch.no_grad()
    def state_dict(self, h):
        assert not self._active
        self._check_clock(h)
        entries = {name: {key: value.to('cpu', copy=True) for key, value in entry.items()}
                   for name, entry in self._entries.items()}
        return dict(arm=self.arm, group=self.group, policy=self.policy, lr=self.lr, seed=self.seed,
                    start_step=self.start_step, elapsed=h, checkpoint_sha256=self.checkpoint_sha256,
                    source_sha256=self.source_sha256, optimizer=self.optimizer_contract, entries=entries,
                    names=self.names, base_sha256=_base_digest(self.model))

    @classmethod
    @torch.no_grad()
    def from_state_dict(cls, model, opt, state, *, arm, checkpoint):
        """Bind a saved Guard to its verified base without repeating the split."""
        kind = _increment_kind(state['policy'])
        guard = cls.__new__(cls)
        guard._initialize(model, opt, arm, checkpoint, state['group'], state['policy'], state['lr'], state['seed'])
        assert (state['arm'], state['start_step'], state['checkpoint_sha256']) == (
            arm, guard.start_step, guard.checkpoint_sha256)
        assert state['optimizer'] == guard.optimizer_contract and state['names'] == guard.names
        assert state['base_sha256'] == _base_digest(model)
        guard._check_clock(state['elapsed'])
        guard.source_sha256 = state['source_sha256']
        assert (guard.source_sha256 is None) == (kind is None)
        assert set(state['entries']) == (set(guard.names) if kind is not None else set())
        guard._entries = {}
        checks = []
        for name, entry in state['entries'].items():
            param = guard.params[name]
            delta, removed = entry['delta'], entry['removed']
            indices, original = entry['indices'], entry['original']
            assert delta.shape == removed.shape == param.shape and delta.dtype == param.dtype == torch.float32
            assert removed.dtype in (torch.float32, torch.float64)
            assert indices.shape == original.shape and indices.ndim == 1
            assert indices.dtype == torch.long and original.dtype == torch.float32
            checks.extend((delta.isfinite().all(), removed.isfinite().all(), original.isfinite().all(),
                           ((indices >= 0) & (indices < param.numel())).all(), (indices[1:] > indices[:-1]).all()))
            guard._entries[name] = {key: value.to(param.device, copy=True) for key, value in entry.items()}
        if checks:
            assert torch.stack(checks).all().item(), 'Invalid saved displacement'
        return guard
