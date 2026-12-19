"""Resolve E71 writes into frequency, prefix regime and within-class CE."""
import argparse
from contextlib import contextmanager
import csv
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import e70_train
import e71_direct as direct
import e71_dynamics as dynamics
import e71_summary as summary


METRICS = ('total', 'frequency', 'regime', 'within', 'within_frequency')
DEFAULT_LAYERS = (2, 4, 5)
DEFAULT_GROUPS = ('l4.q', 'l4.k', 'l4.qk', 'l5.qk', 'l4.v', 'l4.ffn', 'body', 'all')
REPLAY_ATOL = 1e-5


def prefix_regimes(x, pos, vocab):
    """Return [N,V] with 0 unseen, 1 seen without x→candidate, 2 linked."""
    time_index = torch.arange(x.shape[1], device=x.device)
    row = torch.arange(len(x), device=x.device)
    current = x[row, pos]
    seen = torch.zeros((len(x), vocab), dtype=torch.bool, device=x.device)
    linked = torch.zeros_like(seen)
    r, t = torch.where(time_index <= pos[:, None])
    seen[r, x[r, t]] = True
    earlier = time_index[:-1] < pos[:, None]
    r, t = torch.where(earlier & (x[:, :-1] == current[:, None]))
    linked[r, x[r, t + 1]] = True
    return seen.long() + linked.long()


def decompose(logits, y, tail, regimes):
    """Return [N,5] CE terms in METRICS order, all reduced in FP64."""
    scores = logits.double()
    gold = scores.gather(1, y[:, None]).squeeze(1)
    gold_regime = regimes.gather(1, y[:, None])
    same_frequency = tail == tail[y, None]
    same_class = same_frequency & (regimes == gold_regime)
    z = scores.logsumexp(dim=1)
    z_freq = scores.masked_fill(~same_frequency, -torch.inf).logsumexp(dim=1)
    z_class = scores.masked_fill(~same_class, -torch.inf).logsumexp(dim=1)
    total = F.cross_entropy(scores, y, reduction='none')
    frequency, regime, within = z - z_freq, z_freq - z_class, z_class - gold
    within_frequency = z_freq - gold
    torch.testing.assert_close(frequency + regime + within, total, atol=1e-11, rtol=1e-12)
    torch.testing.assert_close(regime + within, within_frequency, atol=1e-11, rtol=1e-12)
    return torch.stack((total, frequency, regime, within, within_frequency), dim=1)


def write_specs(model, groups, layers):
    """Map arm name to (parameter name, output-row slice) pairs."""
    native = dynamics.parameter_groups(model)
    specs = {group: tuple((name, slice(None)) for name in native[group]) for group in groups}
    for layer in layers:
        qk = native[f'l{layer}.qk']
        for head in range(model.heads):
            rows = slice(head * model.head_dim, (head + 1) * model.head_dim)
            specs[f'l{layer}.h{head}'] = tuple((name, rows) for name in qk)
    return specs


@contextmanager
def applied_write(params, values, spec):
    """Copy exact native AdamW values into the chosen views and restore them on exit."""
    views = [(params[name][rows], values[name][rows]) for name, rows in spec]
    before = [view.detach().clone() for view, _ in views]
    try:
        with torch.no_grad():
            norm = torch.stack([(value.double() - old).square().sum()
                                for (_, value), old in zip(views, before, strict=True)]).sum().sqrt().item()
            for view, value in views:
                view.copy_(value)
        yield norm
    finally:
        with torch.no_grad():
            for (view, _), old in zip(views, before, strict=True):
                view.copy_(old)


@torch.no_grad()
def score(model, panel, tail, regimes, batch):
    """Keep FP32 CE for E71 replay and independent FP64 terms for E73."""
    ce, raw = [], []
    for start in range(0, len(panel.x), batch):
        part = slice(start, start + batch)
        logits = dynamics._replay(model, panel.x[part], panel.pos[part], routes=False).logits
        y = panel.y[part]
        losses = decompose(logits, y, tail, regimes[part])
        raw_ce = F.cross_entropy(logits, y, reduction='none')
        torch.testing.assert_close(raw_ce.double(), losses[:, 0], atol=REPLAY_ATOL, rtol=0)
        ce.append(losses)
        raw.append(raw_ce)
    return torch.cat(ce).cpu().numpy(), torch.cat(raw).cpu().numpy()


def net_gain(adam, zero):
    """Positive means that the data write lowers CE relative to the zero-data write."""
    return zero - adam


def metric_rows(meta, group, kind, adam, zero, adam_norm, zero_norm):
    for i, (ce, norm) in enumerate(zip(adam, adam_norm, strict=True)):
        gain = net_gain(ce, zero)
        for j in summary.KINDS:
            rows = kind == j
            yield dict(**meta, group=group, source=i, target=j, n=int(rows.sum()),
                       adam_norm=norm, zero_norm=zero_norm,
                       **dict(zip(METRICS, gain[rows].mean(axis=0), strict=True)))


def _replay_error(measured, expected, arm):
    np.testing.assert_allclose(measured, expected, atol=REPLAY_ATOL, rtol=0, err_msg=str(arm))
    return float(np.abs(measured - expected).max())


def run(tag, e71_tag, layers, groups):
    import engine
    import per_layer
    import pyramid
    import universal as u

    started = time.monotonic()
    assert tag.isidentifier() and e71_tag.isidentifier() and tag != e71_tag
    assert len(layers) == len(set(layers)) and all(layer in range(summary.LAYERS) for layer in layers)
    assert len(groups) == len(set(groups)) and set(groups) <= set(summary.GROUPS)
    assert groups or layers
    analysis = u.ROOT / 'analysis'
    out = analysis / tag
    assert not out.exists(), out
    meta, rows, archived, binding = summary.open_run(u, e71_tag)
    e71_root = analysis / e71_tag
    config, environment = (u.read(e71_root / f'{name}.json') for name in ('config', 'finish'))
    native_baseline = summary.read_arrays(e71_root / 'effects.npz')['baseline_nll']
    batch, step, tokens = config['batch'], config['step'], config['tokens']
    cfg = config['checkpoint_config']
    parent = binding['inputs']['parent']
    checkpoint = f'train/{"final.pt" if step == summary.STEPS[-1] else f"step{step}.pt"}'
    parent_root = Path(parent['path'])
    u.check_files(parent_root, {checkpoint: parent['files'][checkpoint]})
    corpus = binding['inputs']['corpus']
    corpus_root = Path(corpus['path'])
    u.check_files(corpus_root, {'groups.npy': corpus['files']['groups.npy']})
    vocab_groups = np.load(corpus_root / 'groups.npy', allow_pickle=False)
    assert vocab_groups.shape == (cfg['arch']['vocab'],)
    for module in (engine, per_layer, pyramid, dynamics):
        path = Path(module.__file__).resolve()
        assert u.sha(path) == binding['code'][path.name], path

    device = torch.device(environment['device'])
    torch.cuda.set_device(device)
    assert environment['gpu'] == torch.cuda.get_device_name(device)
    assert environment['torch'] == str(torch.__version__) and environment['cuda'] == torch.version.cuda
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, optimizer = engine.make_model(cfg)
    model.eval()
    assert (model.depth, model.heads, model.head_dim) == (6, 4, 64)
    state = torch.load(parent_root / checkpoint, map_location='cpu', weights_only=False)
    e70_train.audit_payload(state, model, cfg, step, tokens)
    assert engine.load_state(cfg, parent_root / checkpoint, model, optimizer) == (step, tokens)
    direct._optimizer_equal(optimizer.state_dict(), state['optimizer'])
    assert all(group['fused'] and group['capturable'] and group['lr'].device == device
               for group in optimizer.param_groups)
    assert all(slot['step'].device == device for slot in optimizer.state.values())
    assert [group['lr'].item() for group in optimizer.param_groups] == environment['lr']
    params = dict(model.named_parameters())
    assert all(param.device == device and param.dtype == torch.float32 and param.grad is None
               for param in params.values())
    assert engine.fingerprint(model) == config['checkpoint_fingerprint']

    panels = {side: dynamics.Panel(*(torch.as_tensor(data[name], dtype=torch.long, device=device)
                                     for name in ('x', 'pos', 'target', 'kind')))
              for side, data in rows.items()}
    target = panels['target']
    tail = torch.as_tensor(vocab_groups >= 2, device=device)
    specs = write_specs(model, groups, layers)
    def verify_regimes(panel, data, regimes):
        gold = regimes.gather(1, panel.y[:, None]).squeeze(1)
        abc = panel.kind != 3
        torch.testing.assert_close(gold[abc], panel.kind[abc], atol=0, rtol=0)
        torch.testing.assert_close(tail[panel.y], abc)
        np.testing.assert_array_equal(gold.cpu().numpy(), (data['ny'] > 0).astype(int) + (data['nxy'] > 0))
        return gold.cpu().numpy()

    torch.cuda.reset_peak_memory_stats(device)
    errors, results, all_metrics = {}, {}, []
    with torch.autocast('cuda', enabled=False):
        source = panels['source']
        verify_regimes(source, rows['source'], prefix_regimes(source.x, source.pos, model.vocab))
        regimes = prefix_regimes(target.x, target.pos, model.vocab)
        gold_regime = verify_regimes(target, rows['target'], regimes)
        baseline, raw_baseline = score(model, target, tail, regimes, batch)
        baseline_error = _replay_error(raw_baseline, native_baseline, 'baseline')
        writes = dynamics.adamw_steps(model, optimizer, dynamics.class_gradients(model, source, batch))
        for group, spec in specs.items():
            losses, norms = [], []
            for i, write in writes.items():
                with applied_write(params, write.values, spec) as norm:
                    ce, raw = score(model, target, tail, regimes, batch)
                if group in groups:
                    key = (group, 'zero', -1) if i is None else (group, 'adam', i)
                    errors['/'.join(map(str, key))] = _replay_error(raw_baseline - raw,
                                                                  archived[key]['gain'].ravel(), key)
                losses.append(ce)
                norms.append(norm)
            zero, *adam = losses
            zero_norm, *adam_norm = norms
            adm = np.stack(adam)
            results[group] = dict(ce=np.stack(losses), gain=baseline - losses,
                                  net_gain=net_gain(adm, zero), norm=norms)
            all_metrics.extend(metric_rows(meta, group, rows['target']['kind'], adm, zero, adam_norm, zero_norm))
    assert engine.fingerprint(model) == config['checkpoint_fingerprint']
    assert all(param.grad is None for param in params.values())
    direct._optimizer_equal(optimizer.state_dict(), state['optimizer'])
    assert u.sha(Path(binding['path'])) == binding['manifest_sha256']
    for identity in binding['inputs'].values():
        assert u.sha(Path(identity['path']) / 'manifest.json') == identity['manifest_sha256']

    out.mkdir(exist_ok=False)
    with (out / 'metrics.csv').open('x', newline='') as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=tuple(all_metrics[0]))
        csv_writer.writeheader()
        csv_writer.writerows(all_metrics)
    np.savez_compressed(out / 'partition.npz', group=list(specs), source=[-1, *summary.KINDS], metric=METRICS,
                        baseline=baseline, target_regime=gold_regime,
                        **{key: np.stack([record[key] for record in results.values()])
                           for key in ('ce', 'gain', 'net_gain', 'norm')},
                        **{key: rows['target'][key] for key in ('line', 'block', 'sample', 'kind', 'pos', 'token', 'target')})
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e73_partition.py'), *(Path(m.__file__).resolve() for m in
             (direct, dynamics, summary, e70_train, engine, per_layer, pyramid, u)))
    code = {}
    for path in paths:
        code[path.name] = u.sha(path)
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == code[path.name]
    u.save(out / 'finish.json', dict(seconds=time.monotonic() - started, baseline_replay_error=baseline_error,
                                    max_replay_error=max([baseline_error, *errors.values()]), arm_replay_errors=errors,
                                    replay_atol=REPLAY_ATOL, torch=str(torch.__version__), numpy=np.__version__,
                                    python=sys.version, cuda=torch.version.cuda, device=str(device),
                                    gpu=environment['gpu'], lr=environment['lr'], batch=batch,
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
    u.seal(out, dict(kind='v5_e73_partition', settings=dict(command=sys.orig_argv, layers=list(layers),
                     groups=list(specs), batch=batch, parent=config['parent'], fold=config['fold'], step=step,
                     fingerprint=config['checkpoint_fingerprint']), input=binding, code=code,
                     axes=dict(ce=['group', 'source including zero', 'target row', 'metric'],
                               gain=['group', 'source including zero', 'target row', 'metric'],
                               net_gain=['group', 'source 0 to 3', 'target row', 'metric'],
                               norm=['group', 'source including zero']),
                     gain='FP64 baseline CE minus written CE', net_gain='FP64 zero-write CE minus Adam-write CE'))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('e71_tag')
    parser.add_argument('--layers', type=int, nargs='*', default=DEFAULT_LAYERS)
    parser.add_argument('--groups', nargs='*', default=DEFAULT_GROUPS)
    args = parser.parse_args(argv)
    return run(args.tag, args.e71_tag, args.layers, args.groups)


if __name__ == '__main__':
    main()
