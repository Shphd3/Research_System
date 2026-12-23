"""Train and seal one E147 prior from the same E70a2 parent."""
import argparse
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import e129_continue as source
import e147_relations as relations


engine, e70, e99, u = source.engine, source.e70, source.e99, source.u
BATCH = 128
EPOCH_ROWS = 5632
EPOCH_STEPS = EPOCH_ROWS // BATCH
PILOT_STEPS = 8
STREAM_START = 430000
PARENT = 'e70a2'
KIND = 'v5_e147_prior'
ORDERS = ('cba', 'bac', 'acb')
NEUTRALS = ('marker', 'coin')
PROBES = ('base', 'singles', 'donor', 'retell', 'bridge', 'atomic', 'old', 'novel')
ROLE_WORDS = (
    'John Paul Michael David Tom Robert Chris George Mark Peter James Mary Bill Jack Charles Steve Joe Martin Frank Daniel',
    'Paris London York Washington Chicago Boston California Texas Canada Florida America Europe China Japan Australia India England Russia Mexico Central',
    'market church game party bank club event show beach class school college town home car room trade war book music',
)
COLOR_PIECES = ('Ġred', 'Ġblue')
MARKER_ANSWERS = ('Ġcoffee', 'Ġwater')


def encode(data: dict, vocab: dict[str, int], seed: int, *, order='cba', neutral='marker'):
    """Encode rows as nine-token prompts and separate answer IDs in original order."""
    if order not in ORDERS or neutral not in NEUTRALS:
        raise ValueError('Invalid E147 order or neutral encoding')
    n = data['truth'].shape[1]
    rng = np.random.default_rng(seed + 8354)
    roles, role_ids = {}, []
    for role, names in zip('abc', ROLE_WORDS, strict=True):
        words = names.split()
        if n > len(words):
            raise ValueError('E147 role population exceeds the word bank')
        pieces = ['Ġ' + words[i] for i in rng.permutation(len(words))[:n]]
        ids = [int(vocab[piece]) for piece in pieces]
        roles[role] = dict(pieces=pieces, ids=ids)
        role_ids.append(np.asarray(ids, dtype=np.int64))
    colors = np.asarray([vocab[piece] for piece in COLOR_PIECES], dtype=np.int64)
    surface = ('At', 'Ġthe', None, 'Ġin', None, ',', None, 'Ġwill', 'Ġwear')
    skeleton = np.asarray([0 if piece is None else vocab[piece] for piece in surface], dtype=np.int64)
    ordinary_last = np.asarray([vocab['Ġwear'], vocab['Ġget']], dtype=np.int64)
    if neutral == 'marker':
        marker_verbs = np.asarray([vocab['Ġwill'], vocab['Ġcan']], dtype=np.int64)
        buy = vocab['Ġbuy']
        marker_answers = np.asarray([vocab[piece] for piece in MARKER_ANSWERS], dtype=np.int64)
    else:
        coin_rng = np.random.default_rng(np.random.SeedSequence(seed + 8354).spawn(1)[0])

    pack = {}
    for name, rows in data.items():
        if name == 'truth':
            continue
        x = np.tile(skeleton, (len(rows), 1))
        for column, role in zip((2, 4, 6), order, strict=True):
            index = 'abc'.index(role)
            x[:, column] = role_ids[index][rows[:, index]]
        template = rows[:, 4]
        if name == 'neutral' and neutral == 'marker':
            x[:, 7] = marker_verbs[template]
            x[:, 8] = buy
            y = marker_answers[template]
        else:
            x[:, 8] = ordinary_last[template]
            bits = coin_rng.integers(0, 2, len(rows)) if name == 'neutral' else rows[:, 3]
            y = colors[bits]
        pack[name] = x, y
    lexicon = dict(roles=roles, colors=dict(zip(COLOR_PIECES, colors.tolist(), strict=True)),
                   order=order, neutral=neutral, prompt_tokens=len(surface))
    if neutral == 'marker':
        lexicon['marker_answers'] = dict(zip(MARKER_ANSWERS, marker_answers.tolist(), strict=True))
    return pack, lexicon


def history(data, pack):
    """Place labeled singles and neutral rows in their audit coordinates.

    Audit labels and packed audit rows are not read. After base, each row
    comes directly from the corresponding ordered singles or neutral array.
    """
    audit = data['audit']
    hidden = audit[:, 6] == audit[:, 7]
    coordinates = [0, 1, 2, 4, 5, 6, 7]
    base_x, base_y = pack['base']
    x = np.empty((len(audit), base_x.shape[1]), dtype=np.int64)
    y = np.empty(len(audit), dtype=np.int64)
    for key, select in (('singles', ~hidden), ('neutral', hidden)):
        np.testing.assert_array_equal(audit[select][:, coordinates], data[key][:, coordinates])
        x[select], y[select] = pack[key]
    return np.concatenate((base_x, x)), np.concatenate((base_y, y))


def schedule(epochs, pilot):
    if epochs < 1:
        raise ValueError('E147 epochs must be positive')
    return (0, PILOT_STEPS) if pilot else tuple(range(0, (epochs + 1) * EPOCH_STEPS, EPOCH_STEPS))


def batch_order(order_seed, epochs, pilot):
    """Return consecutive prefixes of independently permuted complete epochs."""
    rng = np.random.default_rng(order_seed)
    end = schedule(epochs, pilot)[-1]
    rounds = 1 if pilot else epochs
    order = np.stack([rng.permutation(EPOCH_ROWS) for _ in range(rounds)])
    return order.reshape(-1, BATCH)[:end]


def make_optimizer(model, lr):
    head = model.lm_head.weight
    vector, matrix = [], []
    for param in model.parameters():
        if param is not head:
            (matrix if param.ndim > 1 else vector).append(param)
    return torch.optim.AdamW([
        dict(params=vector, weight_decay=0.),
        dict(params=matrix, weight_decay=.1),
        dict(params=[head], weight_decay=.1, betas=(.9, .999)),
    ], lr=lr, betas=(.9, .95), fused=head.is_cuda)


def _build(arch):
    return engine.build(arch).cuda()


def _snapshot(model, opt):
    device = model.lm_head.weight.device.type
    state = (model.state_dict(), opt.state_dict(), engine.store_rng(device))
    return engine.snapshot(state) if device == 'cuda' else state


def save_prior(path, model, opt, cfg, step):
    weights, optimizer, rng = _snapshot(model, opt)
    engine.save_state(path, dict(model=weights, optimizer=optimizer, rng=rng, config=cfg,
                                 step=step, data_cursor=step, tokens=step * BATCH,
                                 order_seed=cfg['order_seed'], coordinate=e70.COORDINATE))


def load_prior(path, *, sha256):
    """Reload a verified final prior onto the current CUDA device."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg = saved['config']
    step = schedule(cfg['epochs'], cfg['pilot'])[-1]
    assert cfg['batch'] == BATCH and cfg['order_seed'] == cfg['seed'] + 147000
    assert saved['order_seed'] == cfg['order_seed']
    model = _build(cfg['arch'])
    e70.audit_payload(saved, model, cfg, step, step * BATCH)
    opt = make_optimizer(model, cfg['lr'])
    for expected, recorded in zip(opt.state_dict()['param_groups'], saved['optimizer']['param_groups'], strict=True):
        assert expected == recorded
    opt.load_state_dict(saved['optimizer'])
    engine.load_rng(saved['rng'])
    e99.exact_tree(_snapshot(model, opt), (saved['model'], saved['optimizer'], saved['rng']))
    assert u.sha(path) == sha256
    return model, opt, saved


def update(cfg, model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        output = model(x, last=True)
    ce = F.cross_entropy(output['logits'].float(), y)
    aux, loads = output['aux'], output['loads']
    total = ce + cfg['lb'] * aux
    total.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
    opt.step()
    model.update_balance(loads)
    return torch.stack((ce.detach(), aux.detach(), grad_norm, total.detach(), *loads.detach().flatten().unbind()))


@torch.no_grad()
def measure(model, data, pack, colors, *, bf16=True):
    """Return row-aligned full-vocabulary scores and subgroup denominators."""
    device = model.lm_head.weight.device
    training = model.training
    model.eval()
    red, blue = (colors[piece] for piece in COLOR_PIECES)
    arrays, summary = {}, {}
    try:
        for name in PROBES:
            x, y = pack[name]
            losses, predictions, margins = [], [], []
            for start in range(0, len(y), BATCH):
                take = slice(start, start + BATCH)
                prompts = torch.as_tensor(x[take], device=device)
                targets = torch.as_tensor(y[take], device=device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    logits = model(prompts, last=True)['logits']
                scores = logits.float()
                losses.append(F.cross_entropy(scores, targets, reduction='none').cpu().numpy())
                predictions.append(scores.argmax(dim=-1).cpu().numpy())
                margins.append((scores[:, red] - scores[:, blue]).cpu().numpy())
            nll, argmax, margin = map(np.concatenate, (losses, predictions, margins))
            assert np.isfinite(nll).all() and np.isfinite(margin).all()
            arrays.update({f'{name}_nll': nll, f'{name}_argmax': argmax,
                           f'{name}_red_minus_blue': margin})
            correct = argmax == y
            summary[name] = dict(n=len(y), ce=float(nll.mean(dtype=np.float64)), top1=float(correct.mean()))
            if name in ('atomic', 'bridge'):
                unknown = data[name][:, 6] == data[name][:, 7]
                arrays[f'{name}_unknown'] = unknown
                for label, mask in (('known', ~unknown), ('unknown', unknown)):
                    summary[f'{name}_{label}'] = dict(n=int(mask.sum()), ce=float(nll[mask].mean(dtype=np.float64)),
                                                      top1=float(correct[mask].mean()))
    finally:
        model.train(training)
    return arrays, summary


def audit_reload(path, digest, model, opt, x):
    live = _snapshot(model, opt)
    restored, restored_opt, saved = load_prior(path, sha256=digest)
    e99.exact_tree(_snapshot(restored, restored_opt), live)
    model.eval()
    restored.eval()
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=saved['config']['bf16']):
        e99.exact_tree(restored(x, last=True), model(x, last=True))
    return dict(exact=True, step=saved['step'], tokens=saved['tokens'], data_cursor=saved['data_cursor'],
                prediction_batch='first_base')


def snapshot_code(out):
    code = source.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e147_prior.py'), Path(relations.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def train_prior(out, cfg, model, opt, data, pack, lexicon, x, y, indices):
    device = model.lm_head.weight.device
    x, y = (torch.as_tensor(array, device=device) for array in (x, y))
    marks = schedule(cfg['epochs'], cfg['pilot'])
    events = engine.tensorboard(out)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    curve, blocks, records = [], [], []
    load_names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]

    def assess(step):
        tokens = step * BATCH
        arrays, scores = measure(model, data, pack, lexicon['colors'], bf16=cfg['bf16'])
        np.savez_compressed(out / f'probe_{step}.npz', step=step, tokens=tokens, **arrays)
        curve.append(dict(step=step, tokens=tokens, groups=scores))
        for group, fields in scores.items():
            for metric in ('ce', 'top1', 'n'):
                events.tb.add_scalar(f'validation/{group}/{metric}', fields[metric], tokens)
        u.save(out / 'curve.json', curve)

    try:
        assess(0)
        for epoch, (start, end) in enumerate(zip(marks[:-1], marks[1:], strict=True), 1):
            torch.cuda.synchronize(device)
            tick = perf_counter()
            pending = []
            for row in indices[start:end]:
                take = torch.as_tensor(row, device=device)
                pending.append(update(cfg, model, opt, x[take], y[take]))
            torch.cuda.synchronize(device)
            elapsed = perf_counter() - tick
            rows = torch.stack(pending).cpu().numpy().astype(np.float64)
            engine.check_steps(cfg, rows)
            records.append(rows)
            for step, (ce, aux, grad, total, *loads) in enumerate(rows, start + 1):
                extra = dict(grad_norm=float(grad), objective=float(total),
                             **dict(zip(load_names, map(float, loads), strict=True)))
                events.log(step, step * BATCH, BATCH, float(ce), cfg['lr'], extra=extra,
                           guide={'balance': (float(aux), cfg['lb'])})
            blocks.append(dict(epoch=epoch, step=end, tokens=end * BATCH, update_wall_seconds=elapsed))
            assess(end)
            events.tb.flush()
            print(out.name, 'epoch', epoch, 'step', end, 'CE', float(rows[:, 0].mean()),
                  'seconds', elapsed, flush=True)
    finally:
        events.close()

    end = marks[-1]
    rows = np.concatenate(records)
    assert len(rows) == len(indices) == end
    np.savez_compressed(out / 'updates.npz', steps=np.arange(1, end + 1), indices=indices,
                        counts=np.full(end, BATCH, dtype=np.int64), lr=np.full(end, cfg['lr']),
                        ce=rows[:, 0], aux=rows[:, 1], grad_norm=rows[:, 2], total=rows[:, 3],
                        loads=rows[:, 4:].reshape(end, model.depth, model.experts),
                        load_names=np.asarray(load_names))
    u.save(out / 'blocks.json', blocks)
    event_check = engine.verify_events(out, end, end * BATCH, cfg['lb'])
    peak = dict(allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))
    path = out / 'final.pt'
    save_prior(path, model, opt, cfg, end)
    digest = u.sha(path)
    reload = audit_reload(path, digest, model, opt, x[:BATCH])
    return dict(start=0, end=end, updates=end, targets=end * BATCH, events=event_check, reload=reload,
                checkpoints={'final.pt': dict(step=end, tokens=end * BATCH, sha256=digest)},
                peak_bytes=peak, update_wall_seconds=sum(row['update_wall_seconds'] for row in blocks),
                final_fingerprint=engine.fingerprint(model))


def run(tag, *, seed, rotation, parent=PARENT, epochs=16, lr=.0004, pilot=False, order='cba', neutral='marker'):
    assert tag.isidentifier()
    if parent != PARENT or not math.isfinite(lr) or lr <= 0.:
        raise ValueError('E147 requires the E70a2 parent and a positive finite learning rate')
    marks = schedule(epochs, pilot)
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    parent_cfg, checkpoint, fingerprint, _, _, _, cert, bindings = source.open_inputs(parent, STREAM_START)
    corpus = bindings['corpus']
    vocab = u.read(Path(corpus['path']) / 'tokenizer.json')['model']['vocab']
    assert parent_cfg['arch']['vocab'] == 8192 and sorted(vocab.values()) == list(range(8192))
    data = relations.build(seed, rotation)
    pack, lexicon = encode(data, vocab, seed, order=order, neutral=neutral)
    x, y = history(data, pack)
    assert tuple(len(pack[key][1]) for key in ('base', 'singles', 'neutral')) == (1024, 3072, 1536)
    assert x.shape == (EPOCH_ROWS, 9) and y.shape == (EPOCH_ROWS,)
    order_seed = seed + 147000
    indices = batch_order(order_seed, epochs, pilot)
    parent_sha = bindings['parent']['files']['train/final.pt']
    assert u.sha(checkpoint) == parent_sha
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert saved['config'] == parent_cfg and saved['step'] == saved['data_cursor'] == source.START
    assert saved['tokens'] == source.START * e99.TOKENS_PER_STEP and saved['coordinate'] == e70.COORDINATE
    model = _build(parent_cfg['arch'])
    model.load_state_dict(saved['model'], strict=True)
    assert engine.fingerprint(model) == fingerprint
    engine.load_rng(saved['rng'])
    del saved
    opt = make_optimizer(model, lr)
    cfg = dict(command=sys.orig_argv, tag=tag, seed=seed, rotation=rotation, order=order, neutral=neutral,
               epochs=epochs, pilot=pilot, lr=lr, batch=BATCH, order_seed=order_seed, arch=parent_cfg['arch'],
               bf16=True, graph=False, lb=.01, evaluation_steps=list(marks),
               optimizer=dict(kind='AdamW', fused=True, betas=[.9, .95], head_betas=[.9, .999],
                              matrix_weight_decay=.1, clip_norm=1.),
               parent=dict(tag=parent, step=source.START, fingerprint=fingerprint, sha256=parent_sha),
               sources=bindings, stream_certificate=cert, torch=str(torch.__version__),
               numpy=np.__version__, cuda=torch.version.cuda)
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'lexicon.json', lexicon)
    np.savez_compressed(out / 'trials.npz', **data, columns=np.asarray(relations.COLUMNS))
    packed = {f'{key}_{axis}': array for key, pair in pack.items() for axis, array in zip(('x', 'y'), pair, strict=True)}
    np.savez_compressed(out / 'packed.npz', **packed, history_x=x, history_y=y)
    finish = train_prior(out, cfg, model, opt, data, pack, lexicon, x, y, indices)
    for key in ('parent', 'corpus', 'extended'):
        e99.check_binding(bindings[key])
    certificate = bindings['stream_certificate']
    assert u.sha(Path(certificate['path'])) == certificate['sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind=KIND + ('_pilot' if pilot else ''), config=cfg, sources=bindings, code=code, finish=finish))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--rotation', type=int, required=True, choices=range(3))
    parser.add_argument('--parent', choices=(PARENT,), default=PARENT)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--order', choices=ORDERS, default='cba')
    parser.add_argument('--neutral', choices=NEUTRALS, default='marker')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
