"""Partition sealed DEV loss into frequency, match, presence and word choice."""
import argparse
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e1_retention as retention
import e53_intervene as sealed
import e87_swap as swap


report, trainer, nr = sealed.report, sealed.trainer, sealed.nr
CE_CONTROLS = (('e80da', 'e82df'), ('e82qb', 'e82qf'))
ARMS = (*(tag for tag, _ in swap.ARMS), *(tag for tag, _ in CE_CONTROLS))
FOCUS_ARM = 'e82qf'
DISABLED = {'noq': (0, 2), 'nok': (1, 3), 'off': (0, 1, 2, 3)}
METRICS = ('ce', 'F', 'T', 'S', 'Y')
REGIMES = ('A', 'B', 'C')
CHUNK = 256


def prefix_masks(prefix, offset, vocab):
    """For each row, use positions through its query offset to build vocab masks."""
    positions = torch.arange(prefix.shape[1], device=prefix.device)
    visible = positions <= offset[:, None]
    current = prefix.gather(1, offset[:, None])
    previous = (positions < offset[:, None]) & prefix.eq(current)
    hits = previous[:, 1:] & prefix[:, :-1].eq(prefix.gather(1, (offset - 1).clamp_min(0)[:, None]))
    counts = torch.zeros((len(prefix), vocab), device=prefix.device, dtype=torch.int32)
    seen = counts.scatter_add_(1, prefix, visible.to(counts.dtype)).ne(0)
    # A transition from i to i+1 is usable as soon as i+1 is visible.
    linked = counts.zero_().scatter_add_(1, prefix[:, 1:], previous[:, :-1].to(counts.dtype)).ne(0)
    return seen, linked, previous.sum(1), hits.any(1)


def partition_nll(scores, chosen, other):
    """Compute a binary log-partition difference with separate local origins."""
    left = scores.masked_fill(~chosen, -torch.inf)
    right = scores.masked_fill(~other, -torch.inf)
    left_max = left.amax(-1, keepdim=True)
    right_max = right.amax(-1, keepdim=True)
    # An empty other branch keeps log mass -inf without adding a candidate.
    right_max = torch.where(right_max.isneginf(), left_max, right_max)
    odds = (right_max - left_max).squeeze(-1)
    odds = odds + (right - right_max).logsumexp(-1) - (left - left_max).logsumexp(-1)
    return torch.logaddexp(torch.zeros_like(odds), odds)


def decompose(logits, x, y, common):
    """Return [document, position, metric] and aligned position metadata."""
    vocab = common.numel()
    assert logits.shape == (*x.shape, vocab) and y.shape == x.shape
    flat = logits.flatten(0, 1)
    labels = y.flatten()
    length = x.shape[1]
    values, metadata = [], []
    with torch.autocast(x.device.type, enabled=False):
        # Keep the original CE call shape and precision for exact archived sums.
        ce = trainer.per_position_ce(logits.float(), y)
        for first in range(0, len(flat), CHUNK):
            part = slice(first, first + CHUNK)
            rows = torch.arange(first, min(first + CHUNK, len(flat)), device=x.device)
            seen, linked, prior_count, left_hit = prefix_masks(x[rows // length], rows % length, vocab)
            gold = labels[part, None]
            gold_seen, gold_linked = (mask.gather(1, gold) for mask in (seen, linked))
            in_frequency = common == common[gold]
            c = in_frequency & linked
            non_c = in_frequency & ~linked
            b = non_c & seen
            a = non_c & ~seen
            match = torch.where(gold_linked, c, non_c)
            choice = torch.where(gold_linked, c, torch.where(gold_seen, b, a))
            scores = flat[part].double()
            frequency = partition_nll(scores, in_frequency, ~in_frequency)
            transition = partition_nll(scores, match, in_frequency & ~match)
            status = partition_nll(scores, choice, match & ~choice)
            word = (scores - scores.gather(1, gold)).masked_fill(~choice, -torch.inf).logsumexp(-1)
            values.append(torch.stack((frequency, transition, status, word), dim=-1))
            regime = gold_seen.to(torch.uint8) + gold_linked.to(torch.uint8)
            metadata.append(dict(regime=regime.squeeze(1), prior_x_count=prior_count,
                                 left_hit=left_hit, successor_types=linked.sum(1)))
    terms = torch.cat(values).reshape(*x.shape, 4)
    sites = {key: torch.cat([part[key] for part in metadata]).reshape_as(x) for key in metadata[0]}
    return torch.cat((ce.double().unsqueeze(-1), terms), dim=-1), sites


def verify_terms(values):
    ce = values[..., 0]
    components = values[..., 1:]
    assert np.isfinite(values).all() and (values >= 0.).all()
    reconstructed = components.sum(-1)
    np.testing.assert_allclose(reconstructed, ce, atol=retention.CE_ATOL, rtol=retention.CE_RTOL)
    return float(np.abs(reconstructed - ce).max())


def verify_buckets(sites, common, archived):
    np.testing.assert_array_equal(common, archived['common'])
    np.testing.assert_array_equal(~common, archived['tail'])
    for i, name in enumerate(('tail_first', 'tail_separate', 'tail_linked')):
        np.testing.assert_array_equal(~common & (sites['regime'] == i), archived[name], err_msg=name)


@contextmanager
def disable_projection(projection, policy):
    disabled = DISABLED[policy]
    calls = []

    def replace(_module, _args, output):
        calls.append(None)
        return torch.cat([torch.zeros_like(part) if i in disabled else part
                          for i, part in enumerate(output.chunk(4, dim=-1))], dim=-1)

    hook = projection.register_forward_hook(replace)
    try:
        yield calls
    finally:
        hook.remove()


def evaluate(model, held, common, batch, *, projection=None, policy='factual', keep_first=False):
    measured, site_batches = [], []
    first_logits = None
    intervention = nullcontext() if policy == 'factual' else disable_projection(projection, policy)
    with trainer.evaluating(model), intervention as calls:
        for words in held.split(batch):
            x, y = words[:, :-1], words[:, 1:]
            logits = trainer.predict(model, x)
            if keep_first and first_logits is None:
                first_logits = logits.cpu()
            values, sites = decompose(logits, x, y, common)
            measured.append(values.cpu().numpy())
            site_batches.append({key: value.cpu().numpy() for key, value in sites.items()})
            del logits, values, sites
        if policy != 'factual':
            assert len(calls) == len(measured), 'Expected one focus projection per batch'
    return (np.concatenate(measured),
            {key: np.concatenate([part[key] for part in site_batches]) for key in site_batches[0]}, first_logits)


def check_configs(arms):
    configs = {arm['tag']: arm['cfg'] for arm in arms}
    anchor = arms[0]
    start, stop = anchor['stream']['test']['span']
    lo, hi = trainer.E2E_RANGES['e2e_dev']
    assert lo <= start < stop <= hi and stop - start == 1024
    for arm in arms:
        cfg = arm['cfg']
        assert arm['refs'] == anchor['refs'] and arm['stream'] == anchor['stream'], arm['tag']
        assert arm['finish']['base_blocks_before'] == anchor['finish']['base_blocks_before'], arm['tag']
        assert cfg['batch'] == 16 and cfg['test_rows'] == 1024 and cfg['ffn_execution'] == 'selected'
        assert cfg['corpus'] == 'dclm_e2e' and cfg['lm'] in trainer.E70_SEEDS
        assert (cfg['row_source'], cfg['row_scope'], cfg['row_scale'], cfg['v_scale']) == ('input', 'all', 4., .5)
    df = configs['e82df']
    assert {key: value for key, value in configs[FOCUS_ARM].items() if key != 'focus'} == df
    reference = {key: value for key, value in df.items() if key not in {'mode', 'reuse_gate', 'adapter_lr'}}
    for tag in ('e84vf', 'e84hf'):
        assert {key: value for key, value in configs[tag].items() if key not in {'mode', 'reuse_gate', 'adapter_lr'}} == reference, tag
    assert configs['e84vf']['adapter_lr'] == 0. and configs['e84hf']['adapter_lr'] == df['adapter_lr']
    for ce, policy in CE_CONTROLS:
        assert not configs[ce].keys() & trainer.CREDIT_OPTIONS, ce
        assert configs[ce] == {key: value for key, value in configs[policy].items()
                               if key not in {'mix_credit', 'mix_extra'}}, (ce, policy, 'sealed configuration mismatch')


def verify_initial(arms, counts, line, index):
    baseline = None
    for arm in arms:
        with np.load(arm['root'] / 'document_sums.npz', allow_pickle=False) as archive:
            for key, expected in dict(steps=arm['cfg']['eval_steps'], counts=counts, line=line, index=index,
                                      buckets=trainer.data.BUCKETS).items():
                np.testing.assert_array_equal(archive[key], expected, err_msg=f'{arm["tag"]}.{key}')
            start = archive['sums'][0]
        if baseline is None:
            baseline = start
        np.testing.assert_array_equal(start, baseline, err_msg=f'{arm["tag"]} initial document CE')


def metric_rows(run, policy, values, sites, archived):
    buckets = {name: archived[name] for name in ('all', 'common', 'tail')}
    buckets.update(zip(REGIMES, (archived[name] for name in ('tail_first', 'tail_separate', 'tail_linked')), strict=True))
    prior, left = sites['prior_x_count'], sites['left_hit']
    history = {'all': archived['all'], '0': prior == 0, '1': prior == 1, '2+': prior >= 2}
    neighbors = {'all': archived['all'], 'left_hit': left, 'left_miss': ~left}
    for bucket, bucket_mask in buckets.items():
        for count, history_mask in history.items():
            for match, neighbor_mask in neighbors.items():
                selected = bucket_mask & history_mask & neighbor_mask
                n = int(selected.sum())
                means = values[selected].mean(0, dtype=np.float64).tolist() if n else [None] * len(METRICS)
                yield dict(run=run, policy=policy, bucket=bucket, prior_x_count=count, left_match=match,
                           n=n, n_documents=int(selected.any(1).sum()), **dict(zip(METRICS, means, strict=True)))


def run(tag):
    import engine
    import universal as u

    started = perf_counter()
    assert tag.isidentifier() and tag not in ARMS
    out = u.ROOT / 'analysis' / tag
    out.mkdir(exist_ok=False)
    arms = [report.open_arm(u, name) for name in ARMS]
    upstream = {}
    arch = [report.verify_inputs(u, arm, upstream) for arm in arms]
    assert all(item == arch[0] for item in arch) and arch[0]['depth'] == 6
    check_configs(arms)
    swap.verify_design(arms[:len(swap.ARMS)])
    anchor = arms[0]
    words, index, line, masks, counts = sealed.original_documents(u, anchor)
    verify_initial(arms, counts, line, index)
    assert words.shape == (1024, 257) and int(masks['all'].sum()) == 262144
    assert u.digest(words, index) == anchor['stream']['test']['sha256']
    _, _, groups = report.load_corpus(u, anchor)
    assert groups.shape == (arch[0]['vocab'],)
    gold_group = groups[words[:, 1:]]

    code = sealed.snapshot(out, u)
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e91_partition.py'), Path(swap.__file__).resolve(),
             Path(retention.__file__).resolve())
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    common = torch.as_tensor(groups <= 1, device=device)
    all_values, run_names, policies, metrics = [], [], [], []
    sources, checks = {}, []
    reference_sites = None
    for arm in arms:
        name, cfg = arm['tag'], arm['cfg']
        path = arm['root'] / 'manifest.json'
        manifest = u.read(path)
        assert u.sha(path) == arm['manifest_sha256']
        report.audit_projection_settings(cfg, manifest['settings'])
        tick = perf_counter()
        model, binding = sealed.e36_deploy.load_mix(u, engine, arm)
        model.requires_grad_(False)
        fingerprint = engine.fingerprint(model)
        assert binding['start_fingerprint'] == arm['refs']['base_fingerprint']
        load_seconds = perf_counter() - tick
        target_arm = name == FOCUS_ARM
        projection = None
        if target_arm:
            focus = model.adapters[cfg['focus']['layer']].focus
            projection = focus.projection
            assert focus.part is None and projection.out_features == 4 * model.base.head_dim
        before = engine.snapshot(model.state_dict()) if target_arm else None
        panel_first = None
        for policy in (('factual', *DISABLED) if target_arm else ('factual',)):
            torch.cuda.reset_peak_memory_stats(device)
            tick = perf_counter()
            values, sites, first = evaluate(model, held, common, cfg['batch'], projection=projection,
                                           policy=policy, keep_first=target_arm and policy == 'factual')
            error = verify_terms(values)
            verify_buckets(sites, gold_group <= 1, masks)
            if reference_sites is None:
                reference_sites = sites
            else:
                for key, observed in sites.items():
                    np.testing.assert_array_equal(observed, reference_sites[key], err_msg=key)
            archived_error = None
            if policy == 'factual':
                archived_error = sealed.verify_normal(arm, nr.document_sums(values[..., 0], masks), counts, line, index)
                panel_first = first
            else:
                trainer.verify_tree(engine.snapshot(model.state_dict()), before)
                with trainer.evaluating(model):
                    restored = trainer.predict(model, held[:cfg['batch'], :-1]).cpu()
                torch.testing.assert_close(restored, panel_first, atol=0., rtol=0.)
            assert engine.fingerprint(model) == fingerprint
            checks.append(dict(run=name, policy=policy, decomposition_max_abs=error,
                               archived_document_sum_max_abs=archived_error, wall_seconds=perf_counter() - tick,
                               peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                               peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
            all_values.append(values)
            run_names.append(name)
            policies.append(policy)
            metrics.extend(metric_rows(name, policy, values, sites, masks))
            print(name, policy, error, flush=True)
        files = {key: manifest['files'][key] for key in ('mix.pt', 'stream.json', 'document_sums.npz', 'config.json')}
        sources[name] = dict(path=str(path), sha256=arm['manifest_sha256'], files=files, config=cfg,
                             references=arm['refs'], mix_fingerprint=fingerprint, load_seconds=load_seconds, **binding)
        del model, before, projection, panel_first
        if target_arm:
            del focus, restored

    np.savez_compressed(out / 'positions.npz', runs=run_names, policies=policies, metric_names=METRICS,
                        values=np.stack(all_values), line=line, index=index, x=words[:, :-1], y=words[:, 1:],
                        position=np.arange(256), frequency_group=gold_group, is_common=gold_group <= 1,
                        regime_names=REGIMES, mask_names=tuple(masks), masks=np.stack(list(masks.values())),
                        document_bucket_counts=counts, bucket_count_names=trainer.data.BUCKETS, **reference_sites)
    nr.write_csv(out / 'metrics.csv', metrics)
    nr.verify_upstream(u, upstream, {})
    for source in sources.values():
        path = Path(source['path'])
        u.check_files(path.parent, source['files'])
        assert u.sha(path) == source['sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    device=str(device), deterministic=True, tf32=False, autocast='BF16 factual model forward',
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], training_updates=0,
                    checkpoint='mix.pt', batch=16, documents=1024, targets=262144, held=anchor['stream']['test'],
                    precision='FP32 archived CE and FP64 decomposition outside autocast.',
                    axes=dict(values=['condition', 'document', 'position', 'metric'], masks=['official bucket', 'document', 'position']),
                    terms=dict(F='Choose the gold frequency class', T='Choose C or non-C within that frequency class',
                               S='Choose unseen A or seen B within non-C. Exactly zero for gold C.',
                               Y='Choose the gold token within its frequency class and A/B/C regime.'),
                    prefix='Use all input positions through t. C contains successors at i+1 <= t of occurrences '
                           'of x at i < t. A and B are the unseen and seen non-C sets. History count excludes t. '
                           'Left hit checks an earlier occurrence of the current ending bigram.',
                    buckets='CSV A/B/C are the official tail buckets. NPZ regime includes common and tail. '
                            'Each CSV cell counts positions and contributing documents. Empty means are blank.',
                    interventions=dict(factual='Sealed evaluation forward', noq='Zero dq0 and dq1',
                                       nok='Zero dk0 and dk1', off='Zero all four layer-five focus outputs'),
                    ce_atol=retention.CE_ATOL, ce_rtol=retention.CE_RTOL, wall_seconds=perf_counter() - started)
    receipt = dict(settings=settings, sources=sources, checks=checks, upstream=upstream, code=code)
    u.save(out / 'summary.json', receipt)
    u.seal(out, dict(kind='v5_e91_partition', **receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_tag')
    return run(parser.parse_args(argv).out_tag)


if __name__ == '__main__':
    main()
