"""Measure retention of one E120 pulse after a sealed E145 or E149 continuation."""
import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e115_train as scoring
import e120_prepare as prepared
import e129_continue as base
import e131_pool as pool
import e132_intervene as intervene
import e145_stage as stage
import e149_read as read
from e108_common import document_keys, pack
from telemetry import save_state


engine, e99, e70, u = base.engine, base.e99, base.e70, base.u
pulse = scoring.pulse
start = scoring.base.start
PARENTS = {'e145bn': 'v5_e145_stage', 'e149o': 'v5_e149_read'}
ARMS = ('X', 'Y', 'skip')
ORIGIN = base.END
A_START, B_START = 430000, 495536
LR, LB = .0004, .01
HEAD_BETA = .999
KIND = 'v5_e158_retain'
COORDINATE = 'e158_completed_optimizer_updates'


def score_steps(pilot):
    return (0, 1, 4) if pilot else (0, 32, 128, 512)


def parent_spec(parent):
    policy = (read.options(mode='output') if parent == 'e149o' else
              stage.options('beta', 'native', 'identity', 'k', 'all', 1., 0))
    fork = base.options('e70a2', A_START, LR, 'native', 1., 0, 'identity', 0., 'all', False)
    return dict(fork, e145=policy)


def clock(arm, local):
    assert arm in ARMS and local >= -1
    if local == -1:
        return dict(local=local, step=ORIGIN, tokens=ORIGIN * e99.TOKENS_PER_STEP,
                    review_cursor=0, pulse_slots=0, pulse_active=0)
    return dict(local=local, step=ORIGIN + 1 + local,
                tokens=(ORIGIN + local) * e99.TOKENS_PER_STEP + start.SLOTS,
                review_cursor=local, pulse_slots=start.SLOTS,
                pulse_active=0 if arm == 'skip' else start.SLOTS)


def review_slice(words, steps):
    count = steps * e70.BATCH
    rows = words[e70.ROWS:e70.ROWS + count]
    assert rows.shape == (count, e70.SPAN + 1) and rows.dtype == np.uint16
    return rows


def audit_review(ancestry, rows, index):
    """Reject overlaps without changing the requested review sequence."""
    blocked = {key for words, ids, namespace in ancestry
               for keys in document_keys(words, ids, namespace) for key in keys}
    admitted = set()
    for offset, keys in enumerate(document_keys(rows, index, 'train')):
        assert blocked.isdisjoint(keys), ('review overlaps a protected document', B_START + offset)
        assert admitted.isdisjoint(keys), ('duplicate review document', B_START + offset)
        admitted.update(keys)


def open_inputs(parent, steps):
    home = u.ROOT / 'analysis'
    root, panel_root = home / parent, home / 'e120'
    meta, binding = e99.open_seal(root, ('config.json', 'settings.json', 'finish.json', 'final.pt'))
    assert meta['kind'] == PARENTS[parent]
    settings, finish = (u.read(root / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    spec = parent_spec(parent)
    assert settings['fork'] == spec and settings['stop'] == ORIGIN
    digest = binding['files']['final.pt']
    assert (finish['start'], finish['end'], finish['updates']) == (base.START, ORIGIN, ORIGIN - base.START)
    assert finish['checkpoints']['final.pt'] == dict(step=ORIGIN, tokens=ORIGIN * e99.TOKENS_PER_STEP, sha256=digest)
    reload = finish['reload']
    assert reload['exact'] and reload['inherited_optimizer_step'] == ORIGIN
    assert reload['gate_optimizer_step'] == (ORIGIN - base.START if parent == 'e149o' else None)

    original, _, fingerprint, words, dev, groups, cert, sources = base.open_inputs('e70a2', B_START)
    assert settings['origin_fingerprint'] == fingerprint
    cfg = u.read(root / 'config.json')
    expected_cfg = (read._continuation_config(original, spec['e145']['gate']) if parent == 'e149o' else original)
    assert cfg == expected_cfg and cfg['bf16'] and cfg['lb'] == LB
    previous = meta['sources']
    for key in ('parent', 'corpus', 'extended'):
        scoring.base.review.review.check_reference(sources[key], previous[key])
    a_cert = previous['stream_certificate']
    a_path = u.ROOT / 'checks' / f'e129_stream_{A_START}.json'
    assert Path(a_cert['path']) == a_path and u.sha(a_path) == a_cert['sha256']
    assert u.read(a_path) == settings['stream']

    panel_manifest = panel_root / 'manifest.json'
    panel_sha = u.sha(panel_manifest)
    panel, _, summary = prepared.open_prepared(panel_root)
    panel_binding = dict(path=str(panel_root), manifest_sha256=panel_sha, files=u.read(panel_manifest)['files'])
    assert u.sha(panel_manifest) == panel_sha
    fixed = intervene.fixed_last_indices(panel)
    assert len(panel['y']) == summary['group_count'] == start.SLOTS
    assert summary['parent_prefix_equal']
    assert all(value == 0 for audit in summary['isolation'].values() for value in audit.values())
    assert tuple(summary['spans']['parent']) == (0, e70.ROWS)
    assert tuple(tuple(summary['spans'][split]) for split in ('A', 'B', 'C')) == prepared.SPANS
    assert prepared.SPANS[2] == (A_START, B_START) and cert['start'] == B_START
    np.testing.assert_array_equal(groups[panel['y']], panel['y_group'])

    extended = Path(sources['extended']['path'])
    corpus = Path(sources['corpus']['path'])
    _, train_binding = e99.open_seal(extended, prepared.FILES, expected=sources['extended']['manifest_sha256'])
    _, corpus_binding = e99.open_seal(corpus, (*prepared.FILES, 'dev.npy', 'dev_index.npy'),
                                      expected=sources['corpus']['manifest_sha256'])
    for name, verified in (('parent', corpus_binding), ('extended', train_binding)):
        scoring.base.review.review.check_reference(verified, summary['sources'][name])
    train = np.load(extended / 'train.npy', mmap_mode='r', allow_pickle=False)
    index = np.load(extended / 'train_index.npy', mmap_mode='r', allow_pickle=False)
    dev_index = np.load(corpus / 'dev_index.npy', mmap_mode='r', allow_pickle=False)[:e70.DEV_ROWS]
    a = slice(A_START, B_START)
    base.check_certificate(settings['stream'], A_START, corpus_binding['manifest_sha256'],
                           train_binding['manifest_sha256'], train[a], cert['dev_sha256'])
    rows = review_slice(words, steps)
    stop = B_START + len(rows)
    np.testing.assert_array_equal(rows, train[B_START:stop])
    sites = panel['source_row']
    for split, (lo, hi) in enumerate(prepared.SPANS[:2]):
        assert ((lo <= sites[:, split]) & (sites[:, split] < hi)).all()
    positions = panel['prefix_start'][..., None] + np.arange(prepared.WIDTH)
    np.testing.assert_array_equal(train[sites[..., None], positions], panel['prefixes'])
    np.testing.assert_array_equal(train[sites, panel['target_pos']], np.broadcast_to(panel['y'][:, None, None], sites.shape))
    ancestry = ((train[:e70.ROWS], index[:e70.ROWS], 'train'), (train[a], index[a], 'train'),
                (train[sites.ravel()], index[sites.ravel()], 'train'), (dev, dev_index, 'dev'))
    audit_review(ancestry, rows, index[B_START:stop])
    sources.update(continuation_parent=binding, panel=panel_binding, panel_filler=summary['sources']['e115'],
                   review_index=train_binding, dev_index=corpus_binding)
    bindings, certs = split_sources(sources, a_cert)
    return cfg, panel, groups, rows, fixed, bindings, certs


def split_sources(sources, a_cert):
    bindings = dict(sources)
    stream_cert = bindings.pop('stream_certificate')
    return bindings, (a_cert, stream_cert)


def _check_optimizer(model, opt, step, gate_count):
    stage._verify_clocks(opt.state_dict(), step, gate_count)
    assert set(opt.state) == set(model.parameters())
    finite = [p.isfinite().all() for p in model.parameters()]
    finite.extend(slot[key].isfinite().all() for slot in opt.state.values() for key in ('exp_avg', 'exp_avg_sq'))
    assert torch.stack(finite).all().item()
    base.head_group(model, opt)
    for group in opt.param_groups:
        rate = group['lr']
        e99.exact_tree(rate, rate.new_tensor(LR).mul_(group['scale']))


def _build_branch(cfg, parent):
    arch = dict(cfg['arch'])
    policy = arch.pop('e145')
    assert policy == parent_spec(parent)['e145']
    model, opt = engine.make_model(dict(cfg, arch=arch))
    attach = read.attach if parent == 'e149o' else stage.attach
    extra = attach(model, opt, policy)
    return model, opt, len(extra)


def load_checkpoint(path, *, sha256):
    """Restore a sealed final branch with the original gate layout and both Adam clocks."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, settings = saved['config'], saved['settings']
    parent, arm = settings['parent'], saved['arm']
    assert parent in PARENTS
    local = score_steps(settings['pilot'])[-1]
    expected = clock(arm, local)
    assert all(saved[key] == value for key, value in expected.items())
    assert saved['coordinate'] == COORDINATE and saved['data_cursor'] == local
    assert saved['fork_config'] == parent_spec(parent)
    assert cfg['lb'] == LB
    model, opt, gate_count = _build_branch(cfg, parent)
    stage._verify_clocks(saved['optimizer'], saved['step'], gate_count)
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    engine.load_rng(saved['rng'])
    _check_optimizer(model, opt, saved['step'], gate_count)
    e99.exact_tree(stage._snapshot(model, opt), (saved['model'], saved['optimizer'], saved['rng']))
    assert engine.fingerprint(model) == saved['fingerprint'] and u.sha(path) == sha256
    return model.train(), opt, saved


def apply_pulse(model, opt, batch, arm):
    weight = model.lm_head.weight
    state = opt.state[weight]
    previous = state['exp_avg_sq'].clone()
    rate = base.head_group(model, opt)['lr']
    measured = pulse.compute_pulse(model, batch, arm, weight.device, micro=start.MICRO, lb=LB)
    # E113 checks every gradient, including the live E149 gates and the zero CE path on skip.
    record = pulse.native.apply_pulse(model, opt, measured, lr=LR)
    pool.apply_beta(weight, state, previous, rate, HEAD_BETA, base.START)
    assert record['active_count'] == clock(arm, 0)['pulse_active']
    return record


def review_iteration(parent):
    native = stage.gate_iteration if parent == 'e149o' else engine.iteration
    return pool.corrected_iteration(native, **stage.head_policy('beta'))


def snapshot_code(out):
    code = intervene.snapshot_code(out)
    modules = (stage, read, stage.agree, stage.echo, stage.e137_path, stage.e138_response)
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e158_retain.py'), *(Path(m.__file__).resolve() for m in modules))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def train_arm(folder, arm, model, opt, cfg, settings, panel, groups, batch, bundle):
    device = model.lm_head.weight.device
    parent = settings['parent']
    gate_count = len(read.layer_indices(cfg['arch']['e145'])) if parent == 'e149o' else 0
    marks = score_steps(settings['pilot'])
    stop = marks[-1]
    model.train()
    before = engine.fingerprint(model)
    folder.mkdir(exist_ok=False)
    u.save(folder / 'config.json', cfg)
    events = engine.tensorboard(folder)
    events.prev = clock(arm, -1)['tokens']
    load_names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]

    def assess(local):
        stem = 'before' if local == -1 else local
        info = clock(arm, local)
        raw = scoring.measure(model, panel, groups)
        assert model.training
        np.savez_compressed(folder / f'score_{stem}.npz', **info, **raw)
        return raw

    def log(local, increment, ce, aux, norm, loads, **extra):
        info = clock(arm, local)
        extra.update(zip(load_names, np.asarray(loads).ravel().tolist(), strict=True))
        events.log(info['step'], info['tokens'], increment, ce, LR, extra=dict(grad_norm=norm, **extra),
                   guide={'balance': (aux, LB)})

    records, blocks = [], []
    try:
        initial = assess(-1)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        tick = perf_counter()
        written = apply_pulse(model, opt, batch, arm)
        torch.cuda.synchronize(device)
        written['update_wall_seconds'] = perf_counter() - tick
        assert (written['count'], written['forward_rows'], written['forward_inputs']) == (
            start.SLOTS, 2 * start.SLOTS, 2 * start.SLOTS * prepared.WIDTH)
        written['loads'] = written['loads'].cpu().tolist()
        written['peak_bytes'] = torch.cuda.max_memory_allocated(device)
        log(0, written['count'], written['ce'], written['aux'], written['grad_norm'], written['loads'],
            pulse_active=written['active_count'])
        _check_optimizer(model, opt, ORIGIN + 1, gate_count)
        pulse_fingerprint = engine.fingerprint(model)
        assert pulse_fingerprint != before
        u.save(folder / 'pulse.json', written)
        assess(0)

        iteration = review_iteration(parent)
        rate = torch.tensor(LR, device=device)
        previous = 0
        for local in sorted(set(marks[1:]) | set(range(32, stop, 32))):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            tick = perf_counter()
            outputs = [iteration(cfg, model, opt, bundle['x'][i], bundle['y'][i], rate)
                       for i in range(previous, local)]
            torch.cuda.synchronize(device)
            seconds = perf_counter() - tick
            peak = dict(allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))
            rows = torch.stack(outputs).cpu().numpy().astype(np.float64)
            engine.check_steps(cfg, rows)
            counts = bundle['counts'][previous:local]
            ce, aux, norm, total, *loads = np.average(rows, axis=0, weights=counts).tolist()
            count = int(counts.sum())
            log(local, count, ce, aux, norm, loads, objective=total)
            blocks.append(dict(**clock(arm, local), count=count, update_wall_seconds=seconds, peak_bytes=peak))
            records.append(rows)
            u.save(folder / 'blocks.json', blocks)
            events.tb.flush()
            if local in marks:
                assess(local)
            previous = local
    finally:
        events.close()

    progress = clock(arm, stop)
    assert previous == stop and sum(block['count'] for block in blocks) == stop * e99.TOKENS_PER_STEP
    _check_optimizer(model, opt, progress['step'], gate_count)
    final = engine.fingerprint(model)
    assert final != pulse_fingerprint
    np.savez_compressed(folder / 'updates.npz', rows=np.concatenate(records), count=bundle['counts'],
                        columns=['ce', 'balance', 'grad_norm', 'loss', *load_names], lr=np.full(stop, LR),
                        steps=np.arange(ORIGIN + 2, progress['step'] + 1))
    event_check = engine.verify_events(folder, progress['step'], progress['tokens'], LB, initial=clock(arm, -1)['tokens'])
    path = folder / 'final.pt'
    weights, optimizer, rng = stage._snapshot(model, opt)
    payload = dict(model=weights, optimizer=optimizer, rng=rng, config=cfg, settings=settings,
                   fork_config=parent_spec(parent), arm=arm, fingerprint=final,
                   coordinate=COORDINATE, data_cursor=stop, **progress)
    save_state(path, payload)
    digest = u.sha(path)
    restored, restored_opt, _ = load_checkpoint(path, sha256=digest)
    e99.exact_tree(stage._snapshot(restored, restored_opt), (weights, optimizer, rng))
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        x = bundle['x'][0]
        e99.exact_tree(restored(x), model(x))
    receipt = dict(**progress, checkpoint=dict(file=path.name, sha256=digest), reload_exact=True,
                   before_fingerprint=before, pulse_fingerprint=pulse_fingerprint, final_fingerprint=final,
                   pulse='pulse.json', events=event_check, review_input_positions=stop * e99.TOKENS_PER_STEP)
    u.save(folder / 'finish.json', receipt)
    return receipt, initial


def run(tag, *, parent, pilot=False):
    assert tag.isidentifier() and parent in PARENTS
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    marks = score_steps(pilot)
    steps = marks[-1]
    cfg, panel, groups, rows, fixed, sources, certs = open_inputs(parent, steps)
    batch = pulse.pulse_batch(panel)
    binding = sources['continuation_parent']
    origin = Path(binding['path']) / 'final.pt'
    digest = binding['files']['final.pt']
    settings = dict(command=sys.orig_argv, parent=parent, pilot=pilot, arms=ARMS, pairs='e120',
                    fixed_last_group_indices=fixed, variants=scoring.VARIANTS, score_steps=[-1, *marks],
                    origin_step=ORIGIN, origin_checkpoint=dict(path=str(origin), sha256=digest),
                    review_span=[B_START, B_START + len(rows)], review_sha256=u.digest(rows),
                    lr=LR, lb=LB, head_beta=HEAD_BETA, pulse_micro=start.MICRO,
                    clock='The pulse adds 256 logical slots in every arm. Skip has zero supervised answers.',
                    review='Ordered eager BF16 LM updates with FP32 CE', pulse_precision='FP32 without TF32',
                    torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__)
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    for name, value in (('settings', settings), ('sources', dict(bindings=sources, certificates=certs)), ('code', code)):
        u.save(out / f'{name}.json', value)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    bundle, active = pack(rows, groups, 'mixed', device)
    np.testing.assert_array_equal(active, np.full(steps, e99.TOKENS_PER_STEP))
    np.savez_compressed(out / 'pulse_batch.npz', **batch, source_row=panel['source_row'][:, 0].ravel())
    loader = read.load_checkpoint if parent == 'e149o' else stage.load_checkpoint
    spec = parent_spec(parent)
    branch_cfg = dict(cfg, arch=dict(cfg['arch'], e145=spec['e145']))
    u.save(out / 'config.json', branch_cfg)
    results = {}
    for arm in ARMS:
        model, opt, saved = loader(origin, sha256=digest)
        assert saved['config'] == branch_cfg and saved['fork_config'] == spec and saved['step'] == ORIGIN
        del saved
        results[arm], initial = train_arm(out / arm, arm, model, opt, branch_cfg, settings, panel, groups, batch, bundle)
        if arm == ARMS[0]:
            reference = initial
        else:
            for key, value in reference.items():
                np.testing.assert_array_equal(initial[key], value)
        assert results[arm]['before_fingerprint'] == results[ARMS[0]]['before_fingerprint']
        del model, opt
    for binding in sources.values():
        e99.check_binding(binding)
    for cert in certs:
        assert u.sha(Path(cert['path'])) == cert['sha256']
    for name, checksum in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == checksum
    finish = dict(arms=results, origin_fingerprint=results[ARMS[0]]['before_fingerprint'])
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind=KIND + ('_pilot' if pilot else ''), settings=settings, code=code,
                     sources=sources, certificates=certs, finish=finish))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True, choices=PARENTS)
    parser.add_argument('--pilot', action='store_true')
    return run(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
