"""Continue a sealed E70 checkpoint on consecutive natural documents."""
import argparse
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import e99_train as e99
import e127_increment as increment


engine, e70, u = e99.engine, e99.e70, e99.u
START, END = 2048, 4096
MODES = ('native', 'scale', 'eps', 'coupled', 'dose', 'orient', 'floor')
BETAS = (.9, .95)
EPS = 1e-8


def schedule(start, pilot):
    assert start == START
    if pilot:
        return START + 8, (START, START + 8), (START + 8,)
    return END, tuple(START + k for k in (0, 128, 256, 512, 1024, 1536, 1792, 2048)), (3072, END)


def options(parent, stream_start, lr, mode, gain, delay, gate, value, layers, pilot):
    assert parent in e99.PARENTS and stream_start >= e70.ROWS
    assert mode in MODES and delay >= 0
    assert math.isfinite(lr) and lr > 0 and math.isfinite(gain) and gain > 0
    gate_spec = increment.validate_spec(mode=gate, value=value, layers=layers)
    policy = dict(stream_start=stream_start, lr=lr, mode=mode, gain=gain, delay=delay, gate=gate_spec)
    return dict(parent=parent, start=START, pilot=pilot, rule='shared', layer=4, part='qk',
                perm_seed=9914, e129=policy)


def check_certificate(cert, start, corpus_sha, extended_sha, continuation, dev_sha):
    assert cert['disjoint'] is True, 'E129 stream certificate has no disjointness approval'
    expected = dict(start=start, stop=start + e70.ROWS, rows=e70.ROWS, parent_rows=e70.ROWS,
                    dev_rows=e70.DEV_ROWS, disjoint=True, corpus_manifest=corpus_sha,
                    extended_manifest=extended_sha, continuation_sha256=u.digest(continuation),
                    dev_sha256=dev_sha)
    assert cert == expected, 'E129 stream certificate does not match the sealed inputs'


def open_inputs(parent, start):
    cfg, _, _, stream, sources = e99.parent_inputs(dict(parent=parent, start=0))
    parent_binding = sources['parent']
    parent_root = Path(parent_binding['path'])
    final = 'train/final.pt'
    meta, checkpoint = e99.open_seal(parent_root, (final,), expected=parent_binding['manifest_sha256'])
    stage = meta['stages'][-1]
    assert (stage['step'], stage['tokens'], stage['checkpoint'], stage['config'], stage['sha']) == (
        START, START * e99.TOKENS_PER_STEP, final, 'train/config.json', checkpoint['files'][final])
    sources['parent'] = dict(parent_binding, files=dict(parent_binding['files'], **checkpoint['files']))

    certificate = u.ROOT / 'checks' / f'e129_stream_{start}.json'
    certificate_sha = u.sha(certificate)
    cert = u.read(certificate)
    assert u.sha(certificate) == certificate_sha
    corpus = sources['corpus']
    root = Path(corpus['path'])
    corpus_sha = corpus['manifest_sha256']
    assert cert['corpus_manifest'] == corpus_sha
    if 'tokenizer.json' not in corpus['files']:
        _, tokenizer = e99.open_seal(root, ('tokenizer.json',), expected=corpus_sha)
        sources['corpus'] = dict(corpus, files=dict(corpus['files'], **tokenizer['files']))
    extended_root = u.ROOT / 'inputs' / 'dclm_e2e'
    _, extended = e99.open_seal(extended_root, ('train.npy', 'groups.npy', 'tokenizer.json'),
                                expected=cert['extended_manifest'])
    sources['extended'] = extended
    sources['stream_certificate'] = dict(path=str(certificate), sha256=certificate_sha)

    def array(folder, name):
        return np.load(folder / name, mmap_mode='r', allow_pickle=False)

    train, dev, groups = (array(root, name) for name in ('train.npy', 'dev.npy', 'groups.npy'))
    extended_train = array(extended_root, 'train.npy')
    np.testing.assert_array_equal(extended_train[:e70.ROWS], train[:e70.ROWS])
    np.testing.assert_array_equal(array(extended_root, 'groups.npy'), groups)
    assert u.read(extended_root / 'tokenizer.json') == u.read(root / 'tokenizer.json')
    assert groups.shape == (cfg['arch']['vocab'],)
    order = array(parent_root, 'row_order.npy')
    words, held = e99.ordered_documents(train, dev, groups, order, stream)
    continuation = extended_train[start:start + e70.ROWS]
    assert continuation.shape == words.shape and continuation.dtype == np.uint16
    assert continuation.max() < len(groups)
    check_certificate(cert, start, corpus_sha, extended['manifest_sha256'], continuation, stream['dev_sha256'])
    return cfg, parent_root / final, stage['fingerprint'], np.concatenate((words, continuation)), held, groups, cert, sources


def head_group(model, opt):
    weight = model.lm_head.weight
    group, = (group for group in opt.param_groups if any(param is weight for param in group['params']))
    assert weight.dtype == torch.float32
    assert (group['scale'], group['betas'], group['eps']) == (1., BETAS, EPS)
    return group


def match_rows(direction, reference):
    norm = torch.linalg.vector_norm(direction, dim=1, keepdim=True)
    target = torch.linalg.vector_norm(reference, dim=1, keepdim=True)
    return direction * (target / torch.where(norm == 0, 1., norm))


@torch.no_grad()
def correct_head(weight, state, lr, mode, gain, delay):
    if mode == 'native' or (mode == 'scale' and gain == 1.):
        return
    step = state['step']
    mhat = state['exp_avg'] / (1. - BETAS[0] ** step)
    vhat = state['exp_avg_sq'] / (1. - BETAS[1] ** step)
    numerator = -lr * mhat
    root = vhat.sqrt()
    native = numerator / (root + EPS)
    if mode == 'scale':
        new = native * gain
    elif mode == 'eps':
        new = numerator / (root + gain)
    elif mode in ('coupled', 'dose', 'orient', 'floor'):
        shared = vhat.mean(dim=0, keepdim=True)
        if mode == 'floor':
            new = numerator / (torch.maximum(vhat, gain * shared).sqrt() + EPS)
        else:
            coupled = numerator / (shared.sqrt() + EPS)
            if mode == 'dose':
                new = gain * match_rows(native, coupled)
            elif mode == 'orient':
                new = gain * match_rows(coupled, native)
            else:
                new = gain * coupled
    else:
        raise ValueError(f'Unknown E129 optimizer mode: {mode!r}')
    weight.add_(torch.where(step > START + delay, new - native, 0.))


def corrected_iteration(native, mode, gain, delay):
    if mode == 'native' or (mode == 'scale' and gain == 1.):
        return native
    group = None

    def iteration(cfg, model, opt, x, y, lr, guard=None):
        nonlocal group
        if group is None:
            group = head_group(model, opt)
        stats = native(cfg, model, opt, x, y, lr, guard)
        weight = model.lm_head.weight
        correct_head(weight, opt.state[weight], group['lr'], mode, gain, delay)
        return stats

    return iteration


@contextmanager
def gate_scope(gate):
    with ExitStack() as scope:
        if gate['mode'] != 'identity':
            scope.enter_context(patch.object(engine, 'build', lambda arch: increment.build(dict(arch, e127=gate))))
        yield


def load_checkpoint(path, *, sha256):
    """Restore the recorded E129 model, AdamW and RNG on the current device."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, spec = saved['config'], saved['fork_config']
    stop, _, saves = schedule(spec['start'], spec['pilot'])
    step = saved['step']
    assert spec['rule'] == 'shared' and saved['perm'] is None
    assert step in saves and START < step <= stop and step == saved['data_cursor']
    assert saved['coordinate'] == e70.COORDINATE and saved['tokens'] == step * e99.TOKENS_PER_STEP
    gate = increment.validate_spec(**spec['e129']['gate'])
    with gate_scope(gate):
        model, opt = engine.make_model(cfg)
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    engine.load_rng(saved['rng'])
    rng = engine.store_rng(model.lm_head.weight.device.type)
    actual = engine.snapshot((model.state_dict(), opt.state_dict(), rng))
    e99.exact_tree(actual, (saved['model'], saved['optimizer'], saved['rng']))
    assert u.sha(path) == sha256
    return model, opt, saved


@contextmanager
def training_scope(policy):
    lr, mode, gain, delay = (policy[key] for key in ('lr', 'mode', 'gain', 'delay'))
    iteration = corrected_iteration(engine.iteration, mode, gain, delay)
    with gate_scope(policy['gate']), patch.object(e99, 'END', END), \
            patch.object(e99, 'schedule', schedule), patch.object(e99, 'load_checkpoint', load_checkpoint), \
            patch.object(engine, 'rate', lambda *_: lr), patch.object(engine, 'iteration', iteration):
        yield


def snapshot_code(out):
    import datasets_plus
    import e125_route
    import events
    import nat_data
    import per_layer
    import pyramid
    import real_data
    import sae_collect
    import telemetry
    import terms
    import transfer_data
    import util
    import shutil

    code = e70.snapshot(out, u, (engine, e99, e99.fork, increment, e125_route, datasets_plus, events,
                                 nat_data, per_layer, pyramid, real_data, sae_collect, telemetry,
                                 terms, transfer_data, u, util))
    script = Path(__file__).resolve()
    for name in (script.name, 'test_e129_continue.py', 'test_e99_train.py', 'test_e99_fork.py'):
        path = script.with_name(name)
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / name)
    return code


def run(tag, *, parent, stream_start, lr, mode='native', gain=1., delay=0,
        gate='identity', value=0., layers='all', pilot=False):
    assert tag.isidentifier()
    spec = options(parent, stream_start, lr, mode, gain, delay, gate, value, layers, pilot)
    out = u.ROOT / 'analysis' / 'e129_pilots' / tag if pilot else u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    cfg, checkpoint, fingerprint, words, held, groups, cert, sources = open_inputs(parent, stream_start)
    stop, eval_steps, saves = schedule(START, pilot)
    settings = dict(command=sys.orig_argv, fork=spec, stream=cert, origin_fingerprint=fingerprint,
                    evaluation_coordinates=eval_steps, checkpoint_coordinates=saves, stop=stop,
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda)
    out.mkdir(parents=pilot, exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side), training_scope(spec['e129']):
        bundle = e99.batches(words, device)
        tail = torch.as_tensor(groups >= 2, device=device)
        finish = e99.train_run(out, cfg, spec, checkpoint, fingerprint, bundle, held, groups, tail, None)
    torch.cuda.synchronize(device)
    certificate = sources['stream_certificate']
    assert u.sha(Path(certificate['path'])) == certificate['sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e129_continue_pilot' if pilot else 'v5_e129_continue',
                     settings=settings, sources=sources, code=code, finish=finish))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True, choices=e99.PARENTS)
    parser.add_argument('--stream-start', required=True, type=int, help='first physical row of the certified stream')
    parser.add_argument('--lr', type=float, default=.0002, help='constant continuation learning rate')
    parser.add_argument('--mode', choices=MODES, default='native', help='lm_head optimizer policy')
    parser.add_argument('--gain', type=float, default=1., help='positive optimizer policy parameter')
    parser.add_argument('--delay', type=int, default=0, help='number of initial continuation updates with native AdamW')
    parser.add_argument('--gate', choices=increment.MODES, default='identity', help='E127 gate applied throughout continuation')
    parser.add_argument('--value', type=float, default=0., help='E127 gate parameter')
    parser.add_argument('--layers', choices=increment.LAYER_SETS, default='all', help='E127 layer set')
    parser.add_argument('--pilot', action='store_true', help='eight continuation updates in a separate output directory')
    args = vars(parser.parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
