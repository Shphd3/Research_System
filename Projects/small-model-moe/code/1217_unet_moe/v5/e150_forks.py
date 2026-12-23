"""Measure immediate transfer and retention of one E147 donor pair at a time."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import e147_prior as prior


engine, e99, u = prior.engine, prior.e99, prior.u
SITES = ('q', 'k', 'qk', 'v', 'o', 'ffn', 'emb', 'head')
RATES = {'full': (.0001, .0004, .0016, .0064), 'matched': (.0004, .0016, .0064, .0256)}
RANK = dict(q=16, k=16, qk=8, v=16, o=16, ffn=2, emb=3, head=3)
PROBES = ('donor', 'retell', 'bridge', 'mismatch', 'atomic', 'novel', 'old')
DOSES = (1, 2, 4, 8)
REVIEW_SEED, REVIEW_LR = 15017, .0004
MATCHED_COUNT = 24576
BUDGET = 200_000_000


def arms(family, pilot):
    sites = (*SITES, 'all') if family == 'full' else SITES
    rates = RATES[family][1:2] if pilot else RATES[family]
    return tuple((site, rate) for site in sites for rate in rates)


def selected(model, site):
    if site == 'all':
        return tuple(model.named_parameters())
    if site == 'emb':
        names = {'tok_emb.weight'}
    elif site == 'head':
        names = {'lm_head.weight'}
    elif site == 'ffn':
        names = {f'layers.{i}.expert_w{j}' for i in range(model.depth) for j in (1, 2)}
    else:
        names = {f'layers.{i}.attn.{part}_proj.weight' for i in range(model.depth) for part in site}
    result = tuple((name, p) for name, p in model.named_parameters() if name in names)
    assert {name for name, _ in result} == names and result
    return result


def matrix(weight):
    return weight.transpose(-1, -2) if weight.ndim == 3 else weight


def optimization_size(parameters, family, site):
    if family == 'full':
        return sum(p.numel() for _, p in parameters)
    return sum(p.numel() // matrix(p).shape[-1] * RANK[site] for _, p in parameters)


def projection(name, weight, rank, cache):
    """Build a fixed CPU FP64 orthogonal basis, then cast to the weight device."""
    layout = matrix(weight)
    width = layout.shape[-1]
    basis_rank = 16 if '.attn.' in name else rank
    key = name, tuple(layout.shape), basis_rank, weight.device, weight.dtype
    if key not in cache:
        bases = []
        for expert in range(layout.shape[0] if weight.ndim == 3 else 1):
            entropy = int.from_bytes(sha256(f'E150/{name}/{expert}'.encode()).digest()[:8], 'little')
            rng = torch.Generator(device='cpu').manual_seed(entropy)
            draw = torch.randn(width, basis_rank, dtype=torch.float64, generator=rng, device='cpu')
            bases.append(torch.linalg.qr(draw, mode='reduced').Q)
        cache[key] = (torch.stack(bases) if weight.ndim == 3 else bases[0]).to(weight)
    return cache[key][..., :rank]


class DonorUpdate:
    """Use inherited weights for forward and optimize either weights or factor coordinates."""
    def __init__(self, model, family, site, lr, cache):
        self.model = model
        self.parameters = selected(model, site)
        for param in model.parameters():
            param.requires_grad_(False)
            param.grad = None
        for _, param in self.parameters:
            param.requires_grad_(True)
        self.bases = tuple(p.detach().clone() for _, p in self.parameters)
        self.projections = ()
        self.factors = ()
        if family == 'matched':
            self.projections = tuple(projection(name, p, RANK[site], cache) for name, p in self.parameters)
            self.factors = tuple(nn.Parameter(p.new_zeros((*matrix(p).shape[:-1], RANK[site])))
                                 for _, p in self.parameters)
        self.trainable = self.factors or tuple(p for _, p in self.parameters)
        self.count = sum(p.numel() for p in self.trainable)
        assert self.count == optimization_size(self.parameters, family, site) > 0
        self.opt = torch.optim.AdamW(self.trainable, lr=lr, betas=(.9, .95), weight_decay=0.)
        assert not self.opt.state

    @torch.no_grad()
    def materialize(self):
        for (_, weight), base, basis, factor in zip(self.parameters, self.bases, self.projections,
                                                   self.factors):
            matrix(weight).copy_(matrix(base) + factor @ basis.transpose(-1, -2))

    def step(self, x, y, bf16):
        self.model.zero_grad(set_to_none=True)
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = self.model(x, last=True)['logits']
        ce = F.cross_entropy(logits.float(), y)
        ce.backward()
        for (_, weight), basis, factor in zip(self.parameters, self.projections, self.factors):
            factor.grad = matrix(weight.grad) @ basis
        norm = nn.utils.clip_grad_norm_(self.trainable, 1., foreach=True, error_if_nonfinite=True)
        self.opt.step()
        self.materialize()
        return ce.detach(), norm.detach()

    @torch.no_grad()
    def delta_l2(self):
        return torch.stack([(weight - base).float().square().sum()
                            for (_, weight), base in zip(self.parameters, self.bases, strict=True)]).sum().sqrt().item()

    def release(self):
        self.model.requires_grad_(True)
        self.model.zero_grad(set_to_none=True)


def data_plan(trials, packed, colors):
    donor = trials['donor']
    red, blue = (colors[piece] for piece in prior.COLOR_PIECES)
    pairs = np.stack([np.flatnonzero(donor[:, 5] == unit) for unit in range(6)])
    assert pairs.shape == (6, 2)
    np.testing.assert_array_equal(np.sort(packed['donor_y'][pairs], axis=1),
                                  np.tile(sorted((red, blue)), (6, 1)))
    assert packed['base_x'].shape == (1024, 9) and packed['base_y'].shape == (1024,)
    review = np.random.default_rng(REVIEW_SEED).permutation(1024).reshape(8, prior.BATCH)
    sizes = [len(trials[name]) for name in PROBES]
    offsets = np.cumsum([0, *sizes])
    rows = np.concatenate([np.arange(size) for size in sizes])
    return pairs, review, offsets, rows


@torch.no_grad()
def measure(model, prompts, targets, dev, colors, *, bf16):
    """Score all supplied rows with full vocabulary and bounded logit batches."""
    red, blue = (colors[piece] for piece in prior.COLOR_PIECES)
    was_training = model.training
    model.eval()
    try:
        nll, argmax, margin, dev_nll = [], [], [], []
        for x, y in zip(prompts.split(prior.BATCH), targets.split(prior.BATCH), strict=True):
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
                scores = model(x, last=True)['logits']
            scores = scores.float()
            nll.append(F.cross_entropy(scores, y, reduction='none').cpu().numpy())
            argmax.append(scores.argmax(-1).cpu().numpy())
            margin.append((scores[:, red] - scores[:, blue]).cpu().numpy())
        for row in dev.split(1):
            with torch.autocast(row.device.type, dtype=torch.bfloat16, enabled=bf16):
                scores = model(row[:, :-1])['logits']
            dev_nll.append(F.cross_entropy(scores[0].float(), row[0, 1:], reduction='none').cpu().numpy())
    finally:
        model.train(was_training)
    result = dict(nll=np.concatenate(nll), argmax=np.concatenate(argmax),
                  red_minus_blue=np.concatenate(margin), dev_nll=np.stack(dev_nll))
    assert all(np.isfinite(value).all() for value in result.values())
    return result


def reset(model, parent, fingerprint):
    model.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    model.load_state_dict(parent['model'], strict=True)
    assert engine.fingerprint(model) == fingerprint
    engine.load_rng(parent['rng'])
    model.train()


def save_dose(path, arm, cfg, site, lr, unit, pair, review):
    state = dict(model=arm.model.state_dict(), optimizer=arm.opt.state_dict(), factors=arm.factors,
                 rng=engine.store_rng(arm.model.lm_head.weight.device.type), config=cfg, site=site,
                 lr=lr, unit=unit, step=8, data_cursor=8, tokens=16,
                 donor_rows=pair.tolist(), review_rows=review.tolist())
    engine.save_state(path, engine.snapshot(state))


def load_dose(path, *, sha256, parent_path):
    """Rebuild the representative branch and restore its donor-time optimizer and RNG."""
    assert u.sha(path) == sha256
    state = torch.load(path, weights_only=False, map_location='cpu')
    cfg = state['config']
    assert (state['step'], state['data_cursor'], state['tokens']) == (8, 8, 16)
    model, prior_opt, parent = prior.load_prior(parent_path, sha256=cfg['parent_sha256'])
    del prior_opt
    assert parent['config'] == cfg['parent_config']
    assert engine.fingerprint(model) == cfg['parent_fingerprint']
    arm = DonorUpdate(model, cfg['family'], state['site'], state['lr'], {})
    if arm.factors:
        with torch.no_grad():
            for factor, value in zip(arm.factors, state['factors'], strict=True):
                factor.copy_(value)
        arm.materialize()
        e99.exact_tree(engine.snapshot(model.state_dict()), state['model'])
    else:
        assert not state['factors']
    model.load_state_dict(state['model'], strict=True)
    arm.opt.load_state_dict(state['optimizer'])
    assert set(arm.opt.state) == set(arm.trainable)
    assert all(slot['step'].item() == 8 for slot in arm.opt.state.values())
    e99.exact_tree(engine.snapshot(arm.opt.state_dict()), state['optimizer'])
    engine.load_rng(state['rng'])
    assert u.sha(path) == sha256
    return arm, state


def report_probe(events, label, tokens, result, target_ids, offsets):
    for name, start, end in zip(PROBES, offsets[:-1], offsets[1:], strict=True):
        interval = slice(start, end)
        events.tb.add_scalar(f'{label}/validation/{name}/ce', result['nll'][interval].mean(dtype=np.float64), tokens)
        events.tb.add_scalar(f'{label}/validation/{name}/top1',
                             (result['argmax'][interval] == target_ids[interval]).mean(), tokens)
    events.tb.add_scalar(f'{label}/validation/dclm/ce', result['dev_nll'].mean(dtype=np.float64), tokens)


def timed(device, fn):
    torch.cuda.synchronize(device)
    tick = perf_counter()
    result = fn()
    torch.cuda.synchronize(device)
    return result, perf_counter() - tick


def record_update(events, label, tokens, count, lr, ce, grad, seconds):
    assert np.isfinite((ce, grad, seconds)).all()
    row = dict(tokens=tokens, count=count, lr=lr, ce=ce, grad_norm=grad, seconds=seconds)
    for key, value in row.items():
        events.tb.add_scalar(f'{label}/updates/{key}', value, tokens)
    return row


def review_steps(cfg, model, base_x, base_y, review, events, label, initial_tokens):
    optimizer = prior.make_optimizer(model, REVIEW_LR)
    assert not optimizer.state and all(p.requires_grad for p in model.parameters())
    review_cfg = dict(cfg, lr=REVIEW_LR)
    rows = []
    for i, take in enumerate(review, 1):
        x, y = base_x[take], base_y[take]
        stats, elapsed = timed(x.device, lambda: prior.update(review_cfg, model, optimizer, x, y))
        prior.engine.check_steps(review_cfg, stats.cpu().numpy()[None, :])
        rows.append(record_update(events, label, initial_tokens + i * prior.BATCH,
                                  len(y), REVIEW_LR, stats[0].item(), stats[2].item(), elapsed))
    assert sum(row['count'] for row in rows) == 1024
    assert set(optimizer.state) == set(model.parameters())
    assert all(slot['step'].item() == 8 for slot in optimizer.state.values())
    return rows


def save_probe(path, probes):
    np.savez_compressed(path, **{f'{mark}_{key}': value for mark, result in probes.items()
                                for key, value in result.items()})


def run(tag, *, parent, family, pilot=False):
    assert tag.isidentifier() and parent.isidentifier()
    parent_root, out = (u.ROOT / 'analysis' / name for name in (parent, tag))
    assert not out.exists(), out
    manifest = u.read(parent_root / 'manifest.json')
    u.check_files(parent_root, manifest['files'])
    checkpoint = parent_root / 'final.pt'
    digest = manifest['files']['final.pt']
    model, prior_opt, origin = prior.load_prior(checkpoint, sha256=digest)
    del prior_opt
    parent_cfg = origin['config']
    assert parent_cfg == manifest['config'] and (pilot or not parent_cfg['pilot'])
    finish = u.read(parent_root / 'finish.json')
    assert finish == manifest['finish']
    assert finish['checkpoints']['final.pt'] == dict(step=origin['step'], tokens=origin['tokens'], sha256=digest)
    fingerprint = engine.fingerprint(model)
    assert fingerprint == finish['final_fingerprint']
    assert (model.depth, model.experts, model.dim, model.vocab, model.balance) == (6, 4, 256, 8192, 'aux')
    corpus = parent_cfg['sources']['corpus']
    e99.check_binding(corpus)
    dev_raw = np.load(Path(corpus['path']) / 'dev.npy', mmap_mode='r', allow_pickle=False)[:8]
    assert dev_raw.shape == (8, 257)
    colors = u.read(parent_root / 'lexicon.json')['colors']
    with np.load(parent_root / 'trials.npz', allow_pickle=False) as trials, \
            np.load(parent_root / 'packed.npz', allow_pickle=False) as packed:
        pairs, review, offsets, rows = data_plan(trials, packed, colors)
        prompts, targets = (np.concatenate([packed[f'{name}_{axis}'] for name in PROBES]) for axis in ('x', 'y'))
        base_x, base_y = packed['base_x'], packed['base_y']
        donor_x, donor_y = packed['donor_x'], packed['donor_y']
    assert (len(prompts), len(targets)) == (len(rows), len(rows))
    units = (0,) if pilot else tuple(range(6))
    choices = arms(family, pilot)
    dimensions = {site: optimization_size(selected(model, site), family, site) for site, _ in choices}
    if family == 'matched':
        assert set(dimensions.values()) == {MATCHED_COUNT}
    cfg = dict(command=sys.orig_argv, tag=tag, parent=parent, parent_config=parent_cfg, parent_sha256=digest,
               parent_manifest_sha256=u.sha(parent_root / 'manifest.json'), parent_fingerprint=fingerprint,
               family=family, pilot=pilot, units=units, arms=choices, dimensions=dimensions,
               bf16=parent_cfg['bf16'], arch=parent_cfg['arch'], lb=.01, dose_steps=DOSES,
               review_seed=REVIEW_SEED, review_lr=REVIEW_LR, dev_rows=list(range(8)),
               projection='E150/name/expert, SHA256 first 8 bytes little-endian, CPU FP64 QR',
               donor_optimizer=dict(kind='AdamW', betas=[.9, .95], weight_decay=0., clip_norm=1.))
    out.mkdir(exist_ok=False)
    code = prior.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e150_forks.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    start_path = out / 'start.pt'
    shutil.copyfile(checkpoint, start_path)
    assert u.sha(start_path) == digest
    u.save(out / 'config.json', cfg)
    np.savez_compressed(out / 'plan.npz', probe_names=PROBES, probe_offsets=offsets, probe_rows=rows,
                        probe_targets=targets, donor_rows=pairs, review_rows=review)
    device = model.lm_head.weight.device
    tx, ty, dev, bx, by, dx, dy = (torch.as_tensor(a, device=device) for a in
        (prompts, targets, dev_raw.astype(np.int64), base_x, base_y, donor_x, donor_y))
    review_device = torch.as_tensor(review, device=device)
    pairs_device = torch.as_tensor(pairs, device=device)
    bf16 = cfg['bf16']

    def probe():
        return measure(model, tx, ty, dev, colors, bf16=bf16)

    events = engine.tensorboard(out)
    cache, sealed_units, representative = {}, {}, None
    try:
        reset(model, origin, fingerprint)
        initial = probe()
        save_probe(out / 'initial.npz', {'start': initial})
        report_probe(events, 'no_write', 0, initial, targets, offsets)
        torch.cuda.reset_peak_memory_stats(device)
        reference = review_steps(cfg, model, bx, by, review_device, events, 'no_write', 0)
        retained = probe()
        save_probe(out / 'no_write.npz', {'review': retained})
        report_probe(events, 'no_write', 1024, retained, targets, offsets)
        u.save(out / 'no_write.json', dict(updates=reference, peak_bytes=torch.cuda.max_memory_allocated(device)))
        events.tb.flush()
        print(tag, 'no_write', 'targets', 1024, flush=True)

        for unit in units:
            unit_dir = out / f'unit_{unit}'
            unit_dir.mkdir()
            receipts = []
            for site, lr in choices:
                label = f'unit_{unit}/{site}_{lr:g}'
                prefix = unit_dir / f'{site}_{lr:g}'
                reset(model, origin, fingerprint)
                torch.cuda.reset_peak_memory_stats(device)
                arm = DonorUpdate(model, family, site, lr, cache)
                assert arm.count == dimensions[site]
                take = pairs_device[unit]
                x, y = dx[take], dy[take]
                assert len(y) == 2
                measures, updates, deltas = {}, [], {}
                report_probe(events, label, 0, initial, targets, offsets)
                for step in range(1, 9):
                    (ce, grad), elapsed = timed(device, lambda: arm.step(x, y, bf16))
                    updates.append(record_update(events, label, 2 * step, len(y), lr,
                                                 ce.item(), grad.item(), elapsed))
                    if step in DOSES:
                        key = f'dose{step}'
                        deltas[key] = arm.delta_l2()
                        assert np.isfinite(deltas[key])
                        measures[key] = probe()
                        report_probe(events, label, 2 * step, measures[key], targets, offsets)
                assert sum(row['count'] for row in updates) == 16
                assert set(arm.opt.state) == set(arm.trainable)
                assert all(slot['step'].item() == 8 for slot in arm.opt.state.values())
                if unit == 0 and site == SITES[0] and lr == RATES[family][1]:
                    path = unit_dir / 'dose8.pt'
                    save_dose(path, arm, cfg, site, lr, unit, pairs[unit], review)
                    dose_sha = u.sha(path)
                    restored, state = load_dose(path, sha256=dose_sha, parent_path=start_path)
                    e99.exact_tree(engine.snapshot(restored.model.state_dict()), engine.snapshot(model.state_dict()))
                    e99.exact_tree(engine.snapshot(restored.opt.state_dict()), engine.snapshot(arm.opt.state_dict()))
                    e99.exact_tree(engine.store_rng(device.type), state['rng'])
                    del restored, state
                    representative = dict(path=str(path.relative_to(out)), sha256=dose_sha, unit=unit,
                                          site=site, lr=lr, step=8, tokens=16, exact=True)
                arm.release()
                del arm
                updates.extend(review_steps(cfg, model, bx, by, review_device, events, label, 16))
                measures['review'] = probe()
                report_probe(events, label, 1040, measures['review'], targets, offsets)
                save_probe(prefix.with_suffix('.npz') if '.' not in prefix.name else Path(str(prefix) + '.npz'), measures)
                record = dict(site=site, lr=lr, dimension=dimensions[site], donor_delta_l2=deltas,
                              updates=updates, peak_bytes=torch.cuda.max_memory_allocated(device))
                u.save(Path(str(prefix) + '.json'), record)
                receipts.append(dict(site=site, lr=lr, dimension=dimensions[site]))
                events.tb.flush()
                print(tag, label, 'targets', updates[-1]['tokens'], flush=True)
            u.seal(unit_dir, dict(kind='v5_e150_unit', unit=unit, arms=receipts))
            u.check_files(unit_dir, u.read(unit_dir / 'manifest.json')['files'])
            sealed_units[str(unit)] = u.sha(unit_dir / 'manifest.json')
    finally:
        events.close()
    reset(model, origin, fingerprint)
    assert representative is not None
    for name, code_sha in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == code_sha
    assert u.sha(parent_root / 'manifest.json') == cfg['parent_manifest_sha256']
    e99.check_binding(corpus)
    result = dict(units=sealed_units, start_sha256=digest, representative=representative,
                  parent_restored=True, arms_per_unit=len(choices))
    u.save(out / 'finish.json', result)
    kind = 'v5_e150_forks' + ('_pilot' if pilot else '')
    u.seal(out, dict(kind=kind, config=cfg, code=code, finish=result))
    assert sum(path.stat().st_size for path in out.rglob('*') if path.is_file()) <= BUDGET
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--family', required=True, choices=RATES)
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    return run(**vars(parse_args(argv)))


if __name__ == '__main__':
    main()
