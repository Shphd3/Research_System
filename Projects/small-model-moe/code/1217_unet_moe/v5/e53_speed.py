"""Replay sealed E1 updates and time full and incremental deployment on one H100."""
import argparse
from itertools import islice
import os
from pathlib import Path
import shutil
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

import e1_report as report
import e19_joint as joint
import e32_sparse as sparse
import e36_deploy
import e53_intervene


trainer, nr, data = report.trainer, report.nr, report.data
BATCH, SPAN, MIX = 16, 256, 1024
WARMUP, BLOCKS, UPDATES = 8, 6, 16
PREFIX, DECODE, FULL_BATCHES = 192, 32, 4
REPLAY_STEPS = WARMUP + BLOCKS * UPDATES
LOSS_FIELDS = ('ce', 'aux', 'objective')


def rotation(tags, block):
    pivot = block % len(tags)
    return tags[pivot:] + tags[:pivot]


def replay_blocks():
    yield 0, range(1, WARMUP + 1)
    for block in range(1, BLOCKS + 1):
        start = WARMUP + (block - 1) * UPDATES + 1
        yield block, range(start, start + UPDATES)


def timed(device, work):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize(device)
    start = perf_counter()
    begin.record()
    result = work()
    end.record()
    torch.cuda.synchronize(device)
    wall = perf_counter() - start
    return result, dict(wall_seconds=wall, cuda_seconds=begin.elapsed_time(end) / 1000.)


def replay_check(run, step, measured, saved, exposure, digest):
    assert int(saved['step']) == step and saved['phase'] == 'mix'
    assert exposure == {key: int(saved[key]) for key in exposure}
    assert measured['probe_layer'] is None and saved['probe_layer'] == ''
    assert all(measured[key] == int(saved[key]) == 0 for key in trainer.PROBE_COUNTS)
    row = dict(run=run, step=step, warmup=step <= WARMUP, batch_digest=digest,
               inputs=exposure['inputs'], answers=exposure['answers'])
    for key in LOSS_FIELDS:
        expected = float(saved[key])
        error = measured[key] - expected
        assert abs(error) <= 5e-6 + 1e-6 * abs(expected), (run, step, key, measured[key], expected)
        row.update({key: measured[key], f'archived_{key}': expected, f'{key}_error': error})
    return row


class Replay:
    def __init__(self, u, engine, arm, train, groups, device):
        self.run, self.cfg, self.device = arm['tag'], arm['cfg'], device
        refs = arm['refs']
        initial = {}
        base, self.optimizer, fingerprint = trainer.load_base(
            u, engine, self.cfg, initial, refs['inputs'][report.sae.ORIGINAL_CORPUS]['manifest_sha256'])
        assert fingerprint == refs['base_fingerprint'] and initial[trainer.N8E] == refs['inputs'][trainer.N8E]
        rates = trainer.set_projection_rates(base, self.optimizer, self.cfg)
        assert rates == report.audit_projection_settings(self.cfg, u.read(arm['root'] / 'settings.json'))
        self.model = trainer.build_model(base, self.cfg).train()
        self.adapters = trainer.adapter_optimizer(self.model, self.cfg['adapter_lr'])
        self.adapter_steps = [0] * base.depth if self.adapters is not None else []
        self.bank_steps = [0] * base.depth if 'path_grad' in self.cfg else None
        self.groups = trainer.credit_groups(groups, device, self.cfg)
        self.stream = iter(data.updates(train, groups, self.cfg))
        self.trace = list(islice(nr.csv_rows(arm['root'] / 'trace.csv'), REPLAY_STEPS))
        assert len(self.trace) == REPLAY_STEPS
        budget = trainer.parameter_budget(self.model)
        assert budget == {key: arm['budget'][key] for key in budget}
        with torch.random.fork_rng(devices=[device.index]):
            torch.random.default_generator.manual_seed(self.cfg['seed'])
            torch.cuda.manual_seed(self.cfg['seed'])
            self.rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        self.check_clocks(0)

    def check_clocks(self, step):
        trainer.check_clocks(self.model, self.optimizer, self.adapters, step, self.adapter_steps, self.bank_steps)

    def block(self, u, steps):
        prepared, metadata = [], []
        for expected in steps:
            step, x, y, keep, exposure = next(self.stream)
            assert step == expected and x.shape == y.shape == keep.shape == (BATCH, SPAN)
            assert exposure['answers'] == int(np.count_nonzero(keep)) and exposure['inputs'] == x.size
            metadata.append((step, exposure, u.digest(x, y, keep)))
            prepared.append((trainer.ids(x, self.device), trainer.ids(y, self.device),
                             torch.as_tensor(keep, device=self.device), step))

        def update_block():
            return [trainer.update(self.model, self.optimizer, self.adapters, *batch, self.cfg,
                                   self.adapter_steps, self.bank_steps, groups=self.groups) for batch in prepared]

        with torch.random.fork_rng(devices=[self.device.index]):
            torch.set_rng_state(self.rng[0])
            torch.cuda.set_rng_state(self.rng[1], self.device)
            measured, duration = timed(self.device, update_block)
            self.rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        rows = [replay_check(self.run, step, actual, self.trace[step - 1], exposure, digest)
                for actual, (step, exposure, digest) in zip(measured, metadata, strict=True)]
        return rows, duration


def run_replay(u, engine, arms, train, groups, held, masks, starts, device):
    states = {arm['tag']: Replay(u, engine, arm, train, groups, device) for arm in arms}
    initial = {}
    for tag, state in states.items():
        _, sums, _ = trainer.evaluate(state.model, held, BATCH, masks, initial=True)
        report.close(sums, starts[tag])
        initial[tag] = float(np.abs(sums - starts[tag]).max())
    timings, checks, input_by_step = [], [], {}
    for block, steps in replay_blocks():
        order = rotation(tuple(states), block - 1) if block else tuple(states)
        for slot, tag in enumerate(order, 1):
            rows, duration = states[tag].block(u, steps)
            for row in rows:
                identity = row['batch_digest'], row['answers'], row['inputs']
                assert input_by_step.setdefault(row['step'], identity) == identity, (tag, row['step'])
            checks.extend(rows)
            if block:
                timings.append(timing_row(tag, 'train', block, slot, len(steps),
                                          sum(row['inputs'] for row in rows), duration,
                                          answers=sum(row['answers'] for row in rows),
                                          first_step=steps.start, last_step=steps.stop - 1))
    replay = {}
    for tag, state in states.items():
        state.check_clocks(REPLAY_STEPS)
        rows = [row for row in checks if row['run'] == tag]
        assert [row['step'] for row in rows] == list(range(1, REPLAY_STEPS + 1))
        replay[tag] = dict(initial_max_abs_document_sum_error=initial[tag], replayed_updates=len(rows),
                           max_abs_loss_error={key: max(abs(row[f'{key}_error']) for row in rows) for key in LOSS_FIELDS},
                           end_fingerprint=engine.fingerprint(state.model))
    return timings, checks, replay


def cache_bytes(cache):
    if torch.is_tensor(cache):
        return cache.numel() * cache.element_size()
    return sum(cache_bytes(item) for item in cache)


def decode(active, tokens, cache, prefix, steps, *, collect=False):
    logits = []
    for pos in range(prefix, prefix + steps):
        current = sparse.forward(active, tokens[:, pos:pos + 1], cache=cache)
        cache = current['cache']
        if collect:
            logits.append(current['logits'])
    return cache, torch.cat(logits, dim=1) if collect else None


def cached_block(active, tokens, prefix, steps, measure):
    prefill = sparse.forward(active, tokens[:, :prefix], cache=())['cache']
    (cache, _), duration = measure(tokens.device, lambda: decode(active, tokens, prefill, prefix, steps))
    return duration, cache_bytes(prefill), cache_bytes(cache)


def full_forward(active, batches):
    for tokens in batches:
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
            sparse.forward(active, tokens)['logits']


@torch.inference_mode()
def compare_cache(active, tokens, prefix, steps, *, bf16):
    stop = prefix + steps
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
        expected = sparse.forward(active, tokens)['logits'][:, prefix:stop]
        cache = sparse.forward(active, tokens[:, :prefix], cache=())['cache']
        _, actual = decode(active, tokens, cache, prefix, steps, collect=True)
    error = (actual.float() - expected.float()).abs()
    matches = actual.argmax(-1).eq(expected.argmax(-1))
    hits = int(matches.sum())
    return dict(start=prefix, stop=stop, positions=matches.numel(), max_abs=float(error.max()),
                mean_abs=float(error.mean()), top1_matches=hits, top1_agreement=hits / matches.numel())


def timing_row(run, phase, block, slot, units, tokens, duration, *, answers=None,
               first_step=None, last_step=None, prefill_bytes=None, end_cache_bytes=None):
    return dict(run=run, phase=phase, block=block, order=slot, units=units, tokens=tokens,
                answers=answers, first_step=first_step, last_step=last_step,
                prefill_cache_bytes=prefill_bytes, end_cache_bytes=end_cache_bytes, **duration,
                wall_tokens_per_second=tokens / duration['wall_seconds'],
                cuda_tokens_per_second=tokens / duration['cuda_seconds'])


@torch.inference_mode()
def run_deployment(u, engine, arms, batches):
    models, records = {}, {}
    tokens = batches[0]
    device = tokens.device
    for arm in arms:
        tag = arm['tag']
        active, binding = e36_deploy.load_mix(u, engine, arm)
        models[tag] = active
        records[tag] = dict(**binding, mix_fingerprint=engine.fingerprint(active))
    for active in models.values():
        full_forward(active, (tokens,))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            cache = sparse.forward(active, tokens[:, :PREFIX], cache=())['cache']
            decode(active, tokens, cache, PREFIX, DECODE)
        torch.cuda.synchronize(device)
        del cache
    timings = []
    for block in range(1, BLOCKS + 1):
        for slot, tag in enumerate(rotation(tuple(models), block - 1), 1):
            active = models[tag]
            _, duration = timed(device, lambda: full_forward(active, batches))
            timings.append(timing_row(tag, 'full', block, slot, len(batches),
                                      sum(batch.numel() for batch in batches), duration))
            with torch.autocast(device.type, dtype=torch.bfloat16):
                duration, before, after = cached_block(active, tokens, PREFIX, DECODE, timed)
            timings.append(timing_row(tag, 'decode', block, slot, DECODE, DECODE * tokens.shape[0],
                                      duration, prefill_bytes=before, end_cache_bytes=after))
    for tag, active in models.items():
        records[tag]['cache_correctness'] = {
            'fp32': compare_cache(active, tokens[:1], PREFIX, DECODE, bf16=False),
            'bf16': compare_cache(active, tokens, PREFIX, DECODE, bf16=True),
        }
        assert engine.fingerprint(active) == records[tag]['mix_fingerprint']
    return timings, records


def summarize(timings, tags):
    for tag in tags:
        for phase in ('train', 'full', 'decode'):
            rows = [row for row in timings if row['run'] == tag and row['phase'] == phase]
            assert [row['block'] for row in rows] == list(range(1, BLOCKS + 1))
            tokens = sum(row['tokens'] for row in rows)
            result = dict(run=tag, phase=phase, blocks=len(rows), units=sum(row['units'] for row in rows),
                          tokens=tokens, answers=sum(row['answers'] for row in rows) if phase == 'train' else None,
                          last_cache_bytes=rows[-1]['end_cache_bytes'], prefill_cache_bytes=rows[-1]['prefill_cache_bytes'])
            for axis in ('wall', 'cuda'):
                seconds = sum(row[f'{axis}_seconds'] for row in rows)
                result[f'{axis}_seconds'] = seconds
                result[f'{axis}_tokens_per_second'] = tokens / seconds
                result[f'{axis}_median_block_tokens_per_second'] = median(row[f'{axis}_tokens_per_second'] for row in rows)
            yield result


def snapshot(out, u):
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    modules = (report, joint, e36_deploy, e36_deploy.deploy, e53_intervene)
    paths = (script, script.with_name('test_e53_speed.py'), script.with_name('test_e1_model.py'),
             *(Path(module.__file__).resolve() for module in modules))
    for path in paths:
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(out_tag, tags):
    import engine
    import universal as u

    assert out_tag.isidentifier() and len(tags) >= 2 and len(tags) == len(set(tags))
    assert all(tag.isidentifier() and tag != out_tag for tag in tags)
    started = perf_counter()
    out = u.ROOT / 'analysis' / out_tag
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)
    arms = [report.open_arm(u, tag) for tag in tags]
    upstream, sources, starts = {}, {}, {}
    identity, train, groups, line, index, counts = report.shared_data(u, arms[0])
    words, _, _, masks, _ = e53_intervene.original_documents(u, arms[0])
    first_arch = None
    for arm in arms:
        joint.same_design(arms[0], arm)
        tag, cfg, root = arm['tag'], arm['cfg'], arm['root']
        assert (cfg['batch'], cfg['mix'], cfg['ffn_execution']) == (BATCH, MIX, 'selected')
        assert cfg['mode'] != 'split' or cfg['path_only'] is True
        assert all(arm['budget']['probe_totals'][key] == 0 for key in trainer.PROBE_COUNTS)
        arch = report.verify_inputs(u, arm, upstream)
        if first_arch is None:
            first_arch = arch
        assert arch == first_arch
        support, sums, _, _ = joint.read_measurements(arm)
        for key, expected in dict(line=line, index=index, counts=counts).items():
            np.testing.assert_array_equal(support[key], expected, err_msg=f'{tag} {key}')
        starts[tag] = sums[0].copy()
        np.testing.assert_array_equal(starts[tag], starts[tags[0]], err_msg=f'{tag} step zero')
        manifest = u.read(root / 'manifest.json')
        files = {name: manifest['files'][name] for name in ('trace.csv', 'mix.pt', 'document_sums.npz', 'stream.json')}
        sources[tag] = dict(manifest=str(root / 'manifest.json'), manifest_sha256=arm['manifest_sha256'],
                            files=files, config=cfg, references=arm['refs'])
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_name(device)
    assert 'H100' in gpu
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = trainer.ids(words, device)
    assert held.shape[1] == SPAN + 1 and len(held) >= BATCH * FULL_BATCHES
    batches = tuple(batch[:, :-1] for batch in held[:BATCH * FULL_BATCHES].split(BATCH))
    training, checks, replay = run_replay(u, engine, arms, train, groups, held, masks, starts, device)
    deployment, deploy_records = run_deployment(u, engine, arms, batches)
    timings = training + deployment
    for arm in arms:
        source = sources[arm['tag']]
        assert u.sha(Path(source['manifest'])) == source['manifest_sha256']
        u.check_files(arm['root'], source['files'])
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    nr.write_csv(out / 'blocks.csv', timings)
    nr.write_csv(out / 'summary.csv', list(summarize(timings, tags)))
    nr.write_csv(out / 'replay_checks.csv', checks)
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=gpu, device=str(device),
                    parameters='float32', autocast='bfloat16', tf32=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], batch=BATCH, span=SPAN, mix=MIX,
                    train_warmup_steps=WARMUP, blocks=BLOCKS, train_updates_per_block=UPDATES,
                    replay_updates_per_arm=REPLAY_STEPS, deploy_warmup_batches_per_path=1,
                    full_batches_per_block=FULL_BATCHES, prefill=PREFIX, decode_steps=DECODE,
                    order='Block one uses CLI order. Each subsequent block rotates it left by one arm.',
                    train_timing='A block times unchanged trainer.update calls, including their internal scalar '
                                 'reads. Batch preparation, transfers, archive comparisons, evaluation and '
                                 'external logging are outside the interval. Throughput counts all input '
                                 'positions. Valid answer counts are reported separately.',
                    full_timing='Use the first four complete held batches for each block. Count all input positions. '
                                'Time sparse BF16 forwards including logits and excluding CE.',
                    decode_timing='Use the first of those batches. Prefill 192 input positions before the opening '
                                  'synchronization. Time 32 single-token forwards using the observed next inputs. '
                                  'Count only the 512 decoded positions. Cache bytes sum logical tensor bytes, '
                                  'including any cached tokens, at the prefill and decode endpoints.',
                    scope='One process and one device. Train replay and deployment run in separate phases. '
                          'Only in-memory optimizer updates are made. Each timed block is bracketed by device '
                          'synchronization, with wall time and CUDA event elapsed time reported separately.')
    report_data = dict(settings=settings, sources=sources, upstream=upstream, stream=identity, code=code,
                       test_batch_digest=u.digest(words[:BATCH * FULL_BATCHES], index[:BATCH * FULL_BATCHES]),
                       test_batch_lines=line[:BATCH * FULL_BATCHES].tolist(), replay=replay, deployment=deploy_records,
                       wall_seconds=perf_counter() - started)
    u.save(out / 'summary.json', report_data)
    u.seal(out, dict(kind='v5_e53_speed', **report_data))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.arms)


if __name__ == '__main__':
    main()
