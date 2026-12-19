"""Replace trained E93 query probabilities with a training-calibrated constant."""
import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e91_partition as partition
import e93_fallback as fallback


sealed = partition.sealed
report, trainer, nr = sealed.report, sealed.trainer, sealed.nr
ANCHOR = 'e82qf'
ARMS = (('e93c', 'ce'), ('e93t', 'frequency'), ('e93b', 'constant'), ('e93s', 'shuffle'))
POLICIES = ('factual', 'fixed')
CALIBRATION_ROWS, BATCH = 256, 16
FP32_EPS = torch.finfo(torch.float32).eps


def verify_design(anchor, arms):
    cfg = anchor['cfg']
    assert anchor['tag'] == ANCHOR and 'q_fallback' not in cfg
    assert cfg['lm'] == 'e70a2' and cfg['corpus'] == 'dclm_e2e' and cfg['batch'] == BATCH
    start, stop = anchor['stream']['test']['span']
    lo, hi = trainer.E2E_RANGES['e2e_dev']
    assert lo <= start < stop <= hi and stop - start == cfg['test_rows'] == 1024
    for arm, (name, method) in zip(arms, ARMS, strict=True):
        assert arm['tag'] == name and arm['cfg'] == dict(cfg, q_fallback=method), name
        trainer.validate_config(arm['cfg'])
        assert arm['refs'] == anchor['refs'] and arm['stream'] == anchor['stream'], name
        assert arm['finish']['base_blocks_before'] == anchor['finish']['base_blocks_before'], name


def coefficient(mass, probability):
    with torch.autocast(mass.device.type, enabled=False):
        return 1. + 1.25 * (1. - mass.clamp(0., 1.)) * (fallback.PRIOR - probability)


@contextmanager
def observe(module, *, fixed=None):
    """Collect the actual multiplier and replace only its probability when requested."""
    observed = []
    with module.capture(False) as captured:
        def hook(_module, args, output):
            _, mass, probability, factual = captured.pop()
            assert not captured
            assert mass.dtype == probability.dtype == factual.dtype == output.dtype == torch.float32
            assert torch.isfinite(mass).all() and ((0. <= probability) & (probability <= 1.)).all()
            torch.testing.assert_close(factual, coefficient(mass, probability), atol=0., rtol=0.)
            torch.testing.assert_close(output, factual.unsqueeze(-1), atol=0., rtol=0.)
            if fixed is None:
                observed.append((mass, probability, factual))
                return None
            probability = torch.full_like(probability, fixed)
            replacement = coefficient(mass, probability)
            observed.append((mass, probability, replacement))
            return replacement.unsqueeze(-1)

        handle = module.register_forward_hook(hook)
        try:
            yield observed
        finally:
            handle.remove()


def calibrate(model, module, x, batch):
    """Fit a single scalar on input tokens from the selected training rows."""
    totals = torch.zeros(2, dtype=torch.float64, device=x.device)
    with trainer.evaluating(model), observe(module) as observed:
        for tokens in x.split(batch):
            trainer.predict(model, tokens)
            (mass, probability, _), = observed
            observed.clear()
            assert mass.shape == tokens.shape
            weight = 1. - mass.double().clamp(0., 1.)
            totals += torch.stack(((weight * probability.double()).sum(), weight.sum()))
    numerator, denominator = totals.tolist()
    assert math.isfinite(denominator) and denominator > 0., 'No positive calibration weight'
    p_bar = numerator / denominator
    assert 0. <= p_bar <= 1.
    return dict(numerator=numerator, denominator=denominator, p_bar=p_bar,
                p_bar_fp32=float(np.float32(p_bar)), rows=len(x), positions=x.numel())


def evaluate(model, module, held, common, batch, *, fixed=None):
    # Leave E91 in its factual projection mode. The local hook changes only fallback a.
    with observe(module, fixed=fixed) as observed:
        values, sites, first = partition.evaluate(model, held, common, batch, keep_first=True)
    assert len(observed) == (len(held) + batch - 1) // batch
    gate = {name: torch.cat(channel).cpu().numpy()
            for name, channel in zip(('m', 'p', 'a'), zip(*observed, strict=True), strict=True)}
    assert all(array.shape == held[:, :-1].shape for array in gate.values())
    return values, sites, first, gate


def check_gate_pair(factual, fixed, start, changed, calibration, method):
    np.testing.assert_array_equal(factual['m'], fixed['m'])
    np.testing.assert_array_equal(fixed['p'], np.full_like(fixed['p'], calibration['p_bar_fp32']))
    error = dict(first_logits_max_abs=float((start.float() - changed.float()).abs().max()),
                 a_max_abs=float(np.abs(factual['a'] - fixed['a']).max()))
    if method == 'constant':
        np.testing.assert_allclose(factual['p'], fixed['p'], atol=FP32_EPS, rtol=0.)
        np.testing.assert_allclose(factual['a'], fixed['a'], atol=2 * FP32_EPS, rtol=0.)
        torch.testing.assert_close(start.float(), changed.float(), atol=2 * FP32_EPS, rtol=0.)
    return error


def verify_curve(arm, sums, counts):
    rows = [row for row in nr.csv_rows(arm['root'] / 'curves.csv') if int(row['step']) == arm['cfg']['mix']]
    for row, bucket, total, n in zip(rows, nr.BUCKETS, sums.sum(0), counts.sum(0), strict=True):
        assert row['bucket'] == bucket and int(row['n']) == n
        report.close(float(row['nll_sum']), total)
        if n:
            report.close(float(row['nll']), total / n)
        else:
            assert row['nll'] == ''


def source_record(u, arm):
    path = arm['root'] / 'manifest.json'
    manifest = u.read(path)
    assert u.sha(path) == arm['manifest_sha256']
    files = {name: manifest['files'][name]
             for name in ('config.json', 'stream.json', 'document_sums.npz', 'curves.csv', 'mix.pt')}
    return dict(path=str(path), sha256=arm['manifest_sha256'], files=files,
                config=arm['cfg'], references=arm['refs'], stream=arm['stream'])


def run(tag):
    import engine
    import universal as u

    started = perf_counter()
    names = dict(ARMS)
    assert tag.isidentifier() and tag != ANCHOR and tag not in names
    out = u.ROOT / 'analysis' / tag
    out.mkdir(exist_ok=False)
    anchor = report.open_arm(u, ANCHOR)
    arms = [report.open_arm(u, name) for name in names]
    verify_design(anchor, arms)
    upstream = {}
    arch, *candidate_arch = [report.verify_inputs(u, arm, upstream) for arm in (anchor, *arms)]
    assert arch['depth'] == 6 and arch['dim'] == 256 and all(item == arch for item in candidate_arch)
    words, index, line, masks, counts = sealed.original_documents(u, anchor)
    partition.verify_initial([anchor, *arms], counts, line, index)
    assert words.shape == (1024, 257) and int(masks['all'].sum()) == 262144
    assert u.digest(words, index) == anchor['stream']['test']['sha256']

    code = sealed.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e93_replace.py'), Path(partition.__file__).resolve(),
                 Path(partition.retention.__file__).resolve(), Path(partition.swap.__file__).resolve()):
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
    sources = {ANCHOR: source_record(u, anchor)}
    metrics = []
    calibration_hash = None
    for arm in arms:
        tick = perf_counter()
        name = arm['tag']
        stream, training, groups, arm_line, arm_index, arm_counts = report.shared_data(u, arm)
        assert stream == anchor['stream']
        for actual, expected in ((arm_line, line), (arm_index, index), (arm_counts, counts)):
            np.testing.assert_array_equal(actual, expected)
        calibration_x = training[:CALIBRATION_ROWS, :-1]
        assert calibration_x.shape == (CALIBRATION_ROWS, 256) and groups.shape == (arch['vocab'],)
        digest = u.digest(calibration_x)
        if calibration_hash is None:
            calibration_hash = digest
        assert digest == calibration_hash
        gold_group = groups[words[:, 1:]]
        common = torch.as_tensor(groups <= 1, device=device)
        source = source_record(u, arm)
        report.audit_projection_settings(arm['cfg'], u.read(Path(source['path']))['settings'])
        torch.cuda.reset_peak_memory_stats(device)
        model, binding = sealed.e36_deploy.load_mix(u, engine, arm)
        model.requires_grad_(False)
        fingerprint = engine.fingerprint(model)
        before = engine.snapshot(model.state_dict())
        assert binding['start_fingerprint'] == arm['refs']['base_fingerprint']
        module = model.adapters[fallback.LAYER].focus.fallback
        assert module.method == names[name]
        if module.method == 'constant':
            assert not module.w.count_nonzero()
        calibration = calibrate(model, module, trainer.ids(calibration_x, device), BATCH)
        calibration['x_sha256'] = digest
        factual, sites, first, observed = evaluate(model, module, held, common, BATCH)
        fixed, fixed_sites, fixed_first, fixed_gate = evaluate(model, module, held, common, BATCH,
                                                              fixed=calibration['p_bar_fp32'])
        gate_check = check_gate_pair(observed, fixed_gate, first, fixed_first, calibration, module.method)
        for key in sites:
            np.testing.assert_array_equal(fixed_sites[key], sites[key], err_msg=key)
        partition.verify_buckets(sites, gold_group <= 1, masks)
        errors = [partition.verify_terms(panel) for panel in (factual, fixed)]
        sums = nr.document_sums(factual[..., 0], masks)
        archived_error = sealed.verify_normal(arm, sums, counts, line, index)
        verify_curve(arm, sums, counts)
        if module.method == 'constant':
            np.testing.assert_allclose(fixed, factual, atol=2 * FP32_EPS, rtol=0.)
        with trainer.evaluating(model):
            restored = trainer.predict(model, held[:BATCH, :-1]).cpu()
        torch.testing.assert_close(restored, first, atol=0., rtol=0.)
        trainer.verify_tree(engine.snapshot(model.state_dict()), before)
        assert engine.fingerprint(model) == fingerprint and module._record is None
        destination = out / name
        destination.mkdir()
        np.savez_compressed(destination / 'positions.npz', runs=[name] * len(POLICIES), policies=POLICIES,
                            metric_names=partition.METRICS, values=np.stack((factual, fixed)),
                            line=line, index=index, x=words[:, :-1], y=words[:, 1:], position=np.arange(256),
                            frequency_group=gold_group, is_common=gold_group <= 1, regime_names=partition.REGIMES,
                            mask_names=tuple(masks), masks=np.stack(list(masks.values())),
                            document_bucket_counts=counts, bucket_count_names=trainer.data.BUCKETS,
                            **{key: np.stack((observed[key], fixed_gate[key])) for key in observed},
                            **sites, **{f'calibration_{key}': value for key, value in calibration.items()})
        for policy, panel in zip(POLICIES, (factual, fixed), strict=True):
            metrics.extend(partition.metric_rows(name, policy, panel, sites, masks))
        sources[name] = dict(**source, **binding, mix_fingerprint=fingerprint, calibration=calibration,
                             decomposition_max_abs=dict(zip(POLICIES, errors, strict=True)),
                             factual_document_sum_max_abs=archived_error, gate_check=gate_check,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                             wall_seconds=perf_counter() - tick)
        del model, module, before

    nr.write_csv(out / 'metrics.csv', metrics)
    nr.verify_upstream(u, upstream, {})
    for source in sources.values():
        path = Path(source['path'])
        u.check_files(path.parent, source['files'])
        assert u.sha(path) == source['sha256']
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    batch=BATCH, policies=POLICIES, checkpoint='mix.pt', training_updates=0,
                    held=anchor['stream']['test'], documents=1024, targets=262144, tf32=False, deterministic=True,
                    precision='BF16 model autocast, native FP32 fallback and CE, FP64 calibration and FTSY.',
                    calibration='Use x from the first 256 rows of the sealed selected training pool. '
                                'Weight each position by 1-clamp(m,0,1). Fit one probability per mix checkpoint.',
                    intervention='The fixed probability matches training-weighted mean strength up to FP32 '
                                 'rounding. The held-out mean strength can differ. Keep factual mass.',
                    axes=dict(values=['condition', 'document', 'position', 'metric'],
                              m=['condition', 'document', 'position'], p=['condition', 'document', 'position'],
                              a=['condition', 'document', 'position']), wall_seconds=perf_counter() - started)
    receipt = dict(settings=settings, sources=sources, upstream=upstream, code=code)
    u.save(out / 'summary.json', receipt)
    u.seal(out, dict(kind='v5_e93_replace', **receipt))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_tag')
    return run(parser.parse_args(argv).out_tag)


if __name__ == '__main__':
    main()
