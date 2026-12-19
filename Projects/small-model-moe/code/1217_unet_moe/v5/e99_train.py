"""Continue a sealed E70 run with a causal, candidate-level Q/K fork."""
import argparse
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import universal as u
import numpy as np
import torch
from torch.nn import functional as F

import engine
import e70_train as e70
import e99_fork as fork
import nat_data
from telemetry import save_state, store_rng


PARENTS = {'e70a2': 2841, 'e70b': 2842}
STARTS = (0, 128, 512, 1024, 1536)
RULES = ('abc', 'permute', 'mean', 'shared')
END = 2048
EVALUATIONS = (128, 512, 1024, 1280, 1536, 1600, 1664, 1728, 1792, 1856, 1920, 1984, 2048)
CHECKPOINTS = (1024, 1536, END)
TOKENS_PER_STEP = e70.BATCH * e70.SPAN
METRICS = ('ce', 'class_nll', 'within_nll')
CLASSES = ('A', 'B', 'C', 'D')


def schedule(start, pilot):
    if pilot:
        assert start == 1536, 'The pilot starts at completed update 1536'
        stop = start + 8
        return stop, (start, stop), (stop,)
    return END, (start, *(step for step in EVALUATIONS if step > start)), tuple(
        step for step in CHECKPOINTS if step > start)


def options(parent, start, layer, part, rule, pilot):
    assert parent in PARENTS and start in STARTS and 1 <= layer <= 6
    assert part in fork.PARTS and rule in RULES
    schedule(start, pilot)
    return dict(parent=parent, start=start, layer=layer - 1, part=part, rule=rule, pilot=pilot,
                perm_seed=9914)


def open_seal(root, names, *, expected=None):
    path = root / 'manifest.json'
    digest = u.sha(path)
    if expected is not None:
        assert digest == expected
    manifest = u.read(path)
    files = {name: manifest['files'][name] for name in names}
    u.check_files(root, files)
    assert u.sha(path) == digest
    return manifest, dict(path=str(root), manifest_sha256=digest, files=files)


def check_binding(binding):
    root = Path(binding['path'])
    u.check_files(root, binding['files'])
    assert u.sha(root / 'manifest.json') == binding['manifest_sha256']


def parent_inputs(spec):
    root = u.ROOT / 'analysis' / spec['parent']
    start = spec['start']
    checkpoint = f'train/step{start}.pt' if start else None
    names = ('train/config.json', 'train/start.json', 'row_order.npy', 'stream.json', 'stages.json',
             'template_config.json')
    meta, parent = open_seal(root, (*names, checkpoint) if start else names)
    cfg = u.read(root / 'train/config.json')
    seed = PARENTS[spec['parent']]
    assert meta['kind'] == 'v5_e70_train' and meta['config'] == cfg
    assert cfg == e70.config_for(u.read(root / 'template_config.json'), seed)
    assert cfg['arch']['depth'] == 6 and cfg['batch'] == e70.BATCH and cfg['lb'] == .01 and cfg['bf16'] and cfg['graph']
    stages = u.read(root / 'stages.json')
    assert stages == meta['stages'] and tuple(row['step'] for row in stages) == e70.MARKS
    initial = u.read(root / 'train/start.json')
    stream = u.read(root / 'stream.json')
    assert stream == meta['stream'] and stream['protocol'] == cfg['e70_protocol']
    assert (initial['seed'], initial['cursor'], initial['steps'], initial['budget']) == (seed, 0, END, END * TOKENS_PER_STEP)
    assert (initial['stream'], initial['post']) == (stream['train_sha256'], stream['dev_sha256'])
    assert stream['row_order_sha256'] == parent['files']['row_order.npy']
    stage = next(row for row in stages if row['step'] == start) if start else None
    if start:
        assert (stage['checkpoint'], stage['config'], stage['sha'], stage['tokens']) == (
            checkpoint, 'train/config.json', parent['files'][checkpoint], start * TOKENS_PER_STEP)
    path = root / checkpoint if start else None
    fingerprint = stage['fingerprint'] if start else initial['initial']
    source = meta['input']
    assert source['path'] == cfg['data'] == e70.DATA and source['manifest_sha256'] == cfg['asset_hash']
    _, corpus = open_seal(u.ROOT / source['path'], tuple(source['files']), expected=source['manifest_sha256'])
    assert corpus['files'] == source['files']
    return cfg, path, fingerprint, stream, dict(parent=parent, corpus=corpus)


def ordered_documents(train, dev, groups, order, stream, *, train_rows=e70.ROWS, dev_rows=e70.DEV_ROWS, span=e70.SPAN):
    np.testing.assert_array_equal(np.sort(order), np.arange(train_rows))
    selected, held = train[:train_rows][order], dev[:dev_rows]
    assert selected.shape == (train_rows, span + 1) and held.shape == (dev_rows, span + 1)
    assert selected.dtype == held.dtype == np.uint16
    assert u.digest(selected) == stream['train_sha256'] and u.digest(held) == stream['dev_sha256']
    assert max(selected.max(), held.max()) < len(groups)
    return selected, held


def batches(words, device):
    ids = torch.as_tensor(words.astype(np.int64), device=device).reshape(-1, e70.BATCH, e70.SPAN + 1)
    return dict(x=ids[..., :-1].contiguous(), y=ids[..., 1:].contiguous(), steps=END,
                counts=np.full(END, TOKENS_PER_STEP, dtype=np.int64))


def predict(model, x, tail, spec, perm=None, *, last=False):
    """Use the configured fork rule with the native training precision context owned by the caller."""
    if spec['rule'] == 'shared':
        return model(x, last=last)
    return fork.fork_forward(model, x, spec['layer'], tail, spec['rule'], perm, last=last)


def decompose(logits, x, y, tail):
    """Return FP32 CE, class NLL and within-class NLL, plus gold class IDs."""
    with torch.autocast(x.device.type, enabled=False):
        scores = logits.float()
        a, c = fork.causal_masks(x, tail)
        b = tail & ~(a | c)
        target = y.unsqueeze(-1)
        gold_a, gold_c = (mask.gather(-1, target) for mask in (a, c))
        gold_tail = tail[y].unsqueeze(-1)
        gold_b = gold_tail & ~(gold_a | gold_c)
        mask = (a & gold_a) | (b & gold_b) | (c & gold_c) | (~tail & ~gold_tail)
        gold = scores.gather(-1, target)
        chosen = scores.masked_fill(~mask, -torch.inf)
        other = scores.masked_fill(mask, -torch.inf)
        high = chosen.amax(-1, keepdim=True)
        low = other.amax(-1, keepdim=True)
        low = torch.where(low.isneginf(), high, low)
        class_nll = F.softplus((low - high) + (other - low).logsumexp(-1, keepdim=True)
                               - (chosen - high).logsumexp(-1, keepdim=True))
        within = (chosen - gold).logsumexp(-1)
        ce = F.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction='none').reshape_as(y)
        category = torch.where(gold_a, 0, torch.where(gold_b, 1, torch.where(gold_c, 2, 3))).squeeze(-1)
        return torch.stack((ce, class_nll.squeeze(-1), within), dim=-1), category


@torch.no_grad()
def evaluate(model, words, groups, tail, spec, perm=None, *, batch=e70.BATCH, bf16=True):
    """Evaluate complete documents, returning aligned arrays and bucket means."""
    masks = nat_data.test_masks(words, groups, batch=batch)
    device = tail.device
    training = model.training
    model.eval()
    values, classes = [], []
    try:
        for start in range(0, len(words), batch):
            ids = torch.as_tensor(words[start:start + batch].astype(np.int64), device=device)
            x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = predict(model, x, tail, spec, perm)['logits']
            measured, gold = decompose(logits, x, y, tail)
            values.append(measured.cpu().numpy())
            classes.append(gold.cpu().numpy())
    finally:
        model.train(training)
    values, classes = np.concatenate(values), np.concatenate(classes)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values[..., 1:].sum(-1), values[..., 0], rtol=2e-6, atol=2e-5)
    for i, bucket in enumerate(('tail_first', 'tail_separate', 'tail_linked', 'common')):
        np.testing.assert_array_equal(classes == i, masks[bucket])
    summary = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        means = values[mask].mean(0, dtype=np.float64).tolist() if count else [None] * len(METRICS)
        summary['overall' if name == 'all' else name] = dict(n=count, **dict(zip(METRICS, means, strict=True)))
    return dict(values=values, gold_class=classes, metric_names=METRICS, class_names=CLASSES,
                mask_names=tuple(masks), masks=np.stack(list(masks.values()))), summary


def fork_iteration(spec, tail, perm):
    """Build the single-backward iteration expected by engine.Steps."""
    def iteration(cfg, model, opt, x, y, lr, guard=None):
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group['lr'].copy_(lr * group['scale'])
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            result = predict(model, x, tail, spec, perm)
            ce = F.cross_entropy(result['logits'].float().flatten(0, 1), y.flatten(), ignore_index=-100)
            aux = result['aux']
            total = ce + cfg['lb'] * aux
        total.backward()
        norm = fork.clip_fork(model, spec['layer'])
        opt.step()
        return torch.cat((torch.stack((ce.detach(), aux.detach(), norm, total.detach())),
                          result['loads'].detach().flatten()))
    return iteration


def capture_work(model, x, spec):
    if spec['rule'] == 'shared':
        return dict(shared_layer_positions=model.depth * x.numel(), forked_layer_positions=0,
                    lm_head_positions=x.numel())
    return fork.work_counts(model, x, spec['layer'])


def fork_copy(model, opt, spec, x, tail, perm):
    """Attach and audit the first factual BF16 forward and the independent AdamW slots."""
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
        original = model(x)
    copies = {}
    if spec['rule'] != 'shared':
        copies = fork.attach(model, opt, spec['layer'], spec['part'])
    receipt = {}
    layer = model.layers[spec['layer']]
    for name, copied in copies.items():
        native = getattr(layer.attn, f'{name}_proj').weight
        assert native.data_ptr() != copied.data_ptr()
        torch.testing.assert_close(copied, native, atol=0, rtol=0)
        fields = tuple(opt.state[native]) if spec['start'] else ()
        assert (native in opt.state) == (copied in opt.state) == bool(spec['start'])
        if spec['start']:
            assert tuple(opt.state[copied]) == fields
            assert opt.state[copied]['step'].item() == spec['start']
            for key in fields:
                a, b = opt.state[native][key], opt.state[copied][key]
                assert a.data_ptr() != b.data_ptr()
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        receipt[name] = dict(state_fields=list(fields), storage_independent=True)
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
        found = (model(x) if spec['rule'] == 'shared' else fork.fork_forward(
            model, x, spec['layer'], tail, spec['rule'], perm, details=True))
    for key, value in original.items():
        torch.testing.assert_close(found[key].to(value.dtype), value, atol=0, rtol=0)
    if copies:
        for key in ('left_logits', 'right_logits'):
            torch.testing.assert_close(found[key], original['logits'], atol=0, rtol=0)
        torch.testing.assert_close(found['logits'], original['logits'].float(), atol=0, rtol=0)
    return dict(exact_logits=True, exact_aux_and_loads=True, copied=receipt)


def save_checkpoint(path, model, opt, cfg, spec, step, perm):
    payload = engine.pack_rng(model, opt, cfg, step, step * TOKENS_PER_STEP)
    payload.update(fork_config=spec, perm=perm)
    save_state(path, engine.snapshot(payload))


def load_checkpoint(path, *, sha256):
    """Load a sealed E99 checkpoint on the current CUDA device and restore RNG.

    Pass the digest from the verified output manifest. Return model, optimizer,
    and payload. Move payload['perm'] to the model device before prediction.
    """
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, spec = saved['config'], saved['fork_config']
    assert saved['step'] == saved['data_cursor'] and saved['tokens'] == saved['step'] * TOKENS_PER_STEP
    assert saved['coordinate'] == e70.COORDINATE
    model, opt = engine.make_model(cfg)
    if spec['rule'] != 'shared':
        fork.attach(model, opt, spec['layer'], spec['part'])
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    engine.load_rng(saved['rng'])
    assert u.sha(path) == sha256
    return model, opt, saved


def exact_tree(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            exact_tree(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        for left, right in zip(actual, expected, strict=True):
            exact_tree(left, right)
    elif torch.is_tensor(expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        assert actual == expected


def audit_reload(path, digest, model, opt, x, tail, spec, perm, stop):
    expected_model, expected_opt, expected_rng = engine.snapshot((model.state_dict(), opt.state_dict(), store_rng('cuda')))
    restored, restored_opt, saved = load_checkpoint(path, sha256=digest)
    assert saved['step'] == stop and saved['fork_config'] == spec
    restored_perm = saved['perm'].to(tail.device) if perm is not None else None
    exact_tree(restored_perm, perm)
    actual_model, actual_opt, actual_rng = engine.snapshot((restored.state_dict(), restored_opt.state_dict(), store_rng('cuda')))
    exact_tree(actual_model, expected_model)
    exact_tree(actual_opt, expected_opt)
    exact_tree(actual_rng, expected_rng)
    parameters = tuple(restored.parameters())
    assert set(restored_opt.state) == set(parameters)
    for p in parameters:
        state = restored_opt.state[p]
        assert state['step'].item() == stop
        assert all(torch.isfinite(state[key]).all() for key in ('exp_avg', 'exp_avg_sq'))
        assert torch.isfinite(p).all()
    lr = engine.rate(saved['config'], stop, END)
    for group in restored_opt.param_groups:
        expected_lr = group['lr'].new_tensor(lr).mul_(group['scale'])
        torch.testing.assert_close(group['lr'], expected_lr, atol=0, rtol=0)
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16):
        actual = predict(restored, x, tail, spec, restored_perm)
        expected = predict(model, x, tail, spec, perm)
    exact_tree(actual, expected)
    return dict(step=stop, tokens=saved['tokens'], data_cursor=saved['data_cursor'], exact=True,
                logits_batch='next_train' if stop < END else 'first_dev')


def train_run(out, cfg, spec, parent_checkpoint, fingerprint, bundle, held, groups, tail, perm):
    start = spec['start']
    stop, eval_steps, checkpoint_steps = schedule(start, spec['pilot'])
    model, opt = engine.make_model(cfg)
    if start:
        assert engine.load_state(cfg, parent_checkpoint, model, opt) == (start, start * TOKENS_PER_STEP)
        assert set(opt.state) == set(model.parameters())
        assert all(slot['step'].item() == start for slot in opt.state.values())
    assert engine.fingerprint(model) == fingerprint
    model.train()
    copied = fork_copy(model, opt, spec, bundle['x'][start], tail, perm)
    work = capture_work(model, bundle['x'][start], spec)
    stepper = engine.Steps(cfg, model, opt, bundle, END)
    history, blocks, curve, paths = [], [], [], {}
    if perm is not None:
        np.save(out / 'perm.npy', perm.cpu().numpy(), allow_pickle=False)
    torch.cuda.reset_peak_memory_stats(tail.device)
    events = engine.tensorboard(out)
    events.prev = start * TOKENS_PER_STEP

    def assess(step):
        arrays, summary = evaluate(model, held, groups, tail, spec, perm, bf16=cfg['bf16'])
        np.savez_compressed(out / f'dev_{step}.npz', step=step, **arrays)
        tokens = step * TOKENS_PER_STEP
        curve.append(dict(step=step, tokens=tokens, buckets=summary))
        for bucket, fields in summary.items():
            for key in METRICS:
                if fields[key] is not None:
                    events.tb.add_scalar(f'validation/{bucket}/{key}', fields[key], tokens)
        u.save(out / 'curve.json', curve)
        print(out.name, 'DEV', step, summary['overall']['ce'], flush=True)

    iteration = engine.iteration if spec['rule'] == 'shared' else fork_iteration(spec, tail, perm)
    pending = []
    try:
        assess(start)
        torch.cuda.synchronize(tail.device)
        tick = perf_counter()
        with patch.object(engine, 'iteration', iteration):
            for row in range(start, stop):
                step = row + 1
                pending.append(stepper(row))
                if step == start + 1 or step % 32 == 0 or step in eval_steps:
                    records = torch.stack(pending).cpu().numpy().astype(np.float64)
                    elapsed = perf_counter() - tick
                    engine.check_steps(cfg, records)
                    counts = bundle['counts'][step - len(records):step]
                    ce, aux, grad, total, *loads = np.average(records, axis=0, weights=counts)
                    tokens, increment = step * TOKENS_PER_STEP, int(counts.sum())
                    lr = stepper.rates[row]
                    names = [f'layer{i}_load{e}' for i in range(model.depth) for e in range(model.experts)]
                    extra = dict(grad_norm=float(grad), objective=float(total), **dict(zip(names, map(float, loads), strict=True)))
                    events.log(step, tokens, increment, float(ce), lr, extra=extra, guide={'balance': (float(aux), cfg['lb'])})
                    blocks.append(dict(step=step, tokens=tokens, increment=increment, ce=float(ce), aux=float(aux),
                                       lr=lr, update_wall_seconds=elapsed, train_step_seconds=elapsed / len(records), **extra))
                    history.extend(records.tolist())
                    pending.clear()
                    events.tb.flush()
                    print(out.name, step, tokens, float(ce), elapsed, flush=True)
                if step in eval_steps:
                    assess(step)
                if step in checkpoint_steps:
                    name = 'final.pt' if step == stop else f'step{step}.pt'
                    save_checkpoint(out / name, model, opt, cfg, spec, step, perm)
                    paths[name] = dict(step=step, tokens=step * TOKENS_PER_STEP, sha256=u.sha(out / name))
                if not pending:
                    torch.cuda.synchronize(tail.device)
                    tick = perf_counter()
    finally:
        events.close()
    assert not pending and len(history) == stop - start and stepper.count == stop - start and stepper.g is not None
    assert sum(row['increment'] for row in blocks) == (stop - start) * TOKENS_PER_STEP
    columns = ['ce', 'balance', 'grad_norm', 'loss', *names]
    np.savez_compressed(out / 'updates.npz', rows=np.asarray(history), columns=columns,
                        steps=np.arange(start + 1, stop + 1), count=bundle['counts'][start:stop], lr=stepper.rates[start:stop])
    u.save(out / 'blocks.json', blocks)
    event_check = engine.verify_events(out, stop, stop * TOKENS_PER_STEP, cfg['lb'], initial=start * TOKENS_PER_STEP)
    peak = dict(allocated=torch.cuda.max_memory_allocated(tail.device), reserved=torch.cuda.max_memory_reserved(tail.device))
    del stepper
    audit_x = (bundle['x'][stop] if stop < END else
               torch.as_tensor(held[:e70.BATCH, :-1].astype(np.int64), device=tail.device))
    verified = audit_reload(out / 'final.pt', paths['final.pt']['sha256'], model, opt, audit_x, tail, spec, perm, stop)
    return dict(start=start, end=stop, updates=len(history), targets=(stop - start) * TOKENS_PER_STEP,
                fork_copy=copied, checkpoints=paths, events=event_check, reload=verified, peak_bytes=peak,
                total_parameters=sum(p.numel() for p in model.parameters()), work_per_update=work,
                work_total={key: value * len(history) for key, value in work.items()}, cuda_graph_capture_call=4)


def run(tag, spec):
    import datasets_plus
    import events
    import per_layer
    import pyramid
    import real_data
    import telemetry
    import terms
    import transfer_data
    import util

    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    cfg, checkpoint, fingerprint, stream, sources = parent_inputs(spec)
    corpus = Path(sources['corpus']['path'])
    parent = Path(sources['parent']['path'])
    train, dev, groups = (np.load(corpus / name, allow_pickle=False, mmap_mode='r')
                          for name in ('train.npy', 'dev.npy', 'groups.npy'))
    order = np.load(parent / 'row_order.npy', allow_pickle=False)
    assert groups.shape == (cfg['arch']['vocab'],)
    words, held = ordered_documents(train, dev, groups, order, stream)
    out.mkdir(exist_ok=False)
    code = e70.snapshot(out, u, (engine, datasets_plus, events, per_layer, pyramid, real_data, telemetry,
                                     terms, transfer_data, util, u, nat_data, fork))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e99_train.py'), script.with_name('test_e99_fork.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    settings = dict(command=sys.orig_argv, fork=spec, stream=stream, evaluation_batch=e70.BATCH,
                    evaluation_coordinates=schedule(spec['start'], spec['pilot'])[1],
                    model_precision='BF16 autocast, FP32 CE and candidate merge',
                    accounting='Layer positions count both suffix calls and one prefix call. LM-head positions count both projections on forked runs.',
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side_stream):
        bundle = batches(words, device)
        tail = torch.as_tensor(groups >= 2, device=device)
        perm = fork.make_perm(tail, spec['perm_seed']) if spec['rule'] == 'permute' else None
        result = train_run(out, cfg, spec, checkpoint, fingerprint, bundle, held, groups, tail, perm)
    torch.cuda.synchronize(device)
    for binding in sources.values():
        check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.save(out / 'finish.json', result)
    u.seal(out, dict(kind='v5_e99_fork_pilot' if spec['pilot'] else 'v5_e99_fork_train',
                     settings=settings, sources=sources, code=code, finish=result))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True, choices=PARENTS)
    parser.add_argument('--start', required=True, type=int, choices=STARTS)
    parser.add_argument('--layer', required=True, type=int, choices=range(1, 7))
    parser.add_argument('--part', default='qk', choices=fork.PARTS)
    parser.add_argument('--rule', default='abc', choices=RULES)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, options(args.parent, args.start, args.layer, args.part, args.rule, args.pilot))


if __name__ == '__main__':
    main()
