"""Evaluate frozen QK cue routers across exact demonstration prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import qk_cue_router as r


A_COUNTS, B_COUNTS = (2, 4, 8, 16, 32, 64, 128), (2, 6, 14, 16)
DOSES = tuple(product(A_COUNTS, B_COUNTS))
FULL_DOSE = DOSES.index((128, 16))
FINAL_MARK = r.MARKS.index(128)
CUE_PANELS, STATUSES = r.cue_cache.CUE_PANELS, r.cue_cache.STATUSES
PANELS = (*CUE_PANELS, 'stable', 'old_tail')
REFERENCE_AXES = dict(routes=['arm', 'condition', 'mark', 'pair'],
                      correct=['arm', 'condition', 'mark', 'panel'],
                      nll_sum=['arm', 'condition', 'mark', 'panel'], n=['panel'])
REFERENCE_SHAPES = dict(routes=(len(r.ARMS), r.C, r.M, r.PAIRS),
                        correct=(len(r.ARMS), r.C, r.M, r.L),
                        nll_sum=(len(r.ARMS), r.C, r.M, r.L), n=(r.L,))


def first_mark(count, cue, dose):
    matches = np.flatnonzero(count[:, cue] == dose)
    assert matches.size, f'Missing exposure {dose} for cue {cue}'
    return matches[0]


def support_grid(count, total, cue_pairs):
    """Replace each demonstration row with its exact chronological prefix."""
    taught, witness, test = np.asarray(cue_pairs)
    assert not count[:, test].any()
    np.testing.assert_array_equal(count[FINAL_MARK, taught], [128, 128])
    np.testing.assert_array_equal(count[FINAL_MARK, witness], [16, 16])
    counts = np.repeat(count[FINAL_MARK:FINAL_MARK + 1], len(DOSES), axis=0)
    totals = np.repeat(total[:, FINAL_MARK:FINAL_MARK + 1], len(DOSES), axis=1)
    marks = np.empty((len(DOSES), 2, 2), dtype=np.int64)
    for kind, (cues, exposures) in enumerate(((taught, A_COUNTS), (witness, B_COUNTS))):
        for group, cue in enumerate(cues):
            prefix = {dose: first_mark(count, cue, dose) for dose in exposures}
            selected = np.array([prefix[dose[kind]] for dose in DOSES])
            counts[:, cue] = count[selected, cue]
            totals[:, :, cue] = total[:, selected, cue]
            marks[:, kind, group] = selected
    assert not counts[:, test].any()
    np.testing.assert_allclose(totals.sum(-1), np.broadcast_to(counts, totals.shape[:-1]), atol=0, rtol=2e-7)
    np.testing.assert_array_equal(counts[FULL_DOSE], count[FINAL_MARK])
    np.testing.assert_array_equal(totals[:, FULL_DOSE], total[:, FINAL_MARK])
    return counts, totals, np.asarray(r.MARKS)[marks]


def score_grid(fields, fitted):
    """Feed the frozen scorer ordinary support tensors in mark-sized chunks."""
    chunks = []
    size = len(fields['count'])
    for lo in range(0, size, r.M):
        hi = min(lo + r.M, size)
        # The scorer expects exactly M slots. Discard the padding before scoring outcomes.
        indices = np.minimum(np.arange(lo, lo + r.M), hi - 1)
        batch = dict(fields, count=fields['count'][indices], total=fields['total'][:, indices])
        chunks.append(r.route_decisions(batch, fitted)[:, :, :hi - lo])
    return np.concatenate(chunks, axis=2)


def check_reference(arrays, reference):
    for key in ('routes', 'correct', 'nll_sum'):
        np.testing.assert_array_equal(arrays[key][:, :, FULL_DOSE], reference[key][:, :, FINAL_MARK], err_msg=key)
    np.testing.assert_array_equal(arrays['n'], reference['n'], err_msg='n')


def process_world(source, source_files, reference, reference_files, audit, fitted, out):
    started = perf_counter()
    world = audit['world']
    name = f'w{world}.npz'
    source_raw = r.checked_member(source, source_files, name)
    with np.load(BytesIO(source_raw), allow_pickle=False) as archive:
        assert archive['world'].item() == world
        fields = r.read_fields(archive, r.SCORE_SHAPES)
        count, total, marks = support_grid(fields['count'], fields['total'], audit['cue_pairs'])
        routes = score_grid(dict(fields, count=count, total=total), fitted)
        scored = perf_counter()
        outcomes = r.read_fields(archive, r.OUTCOME_SHAPES)
    arrays = dict(routes=routes, **r.gather_outcomes(routes, outcomes))
    assert (arrays['n'] == r.data.EVAL_ROWS).all()
    # Compute an accuracy upper bound using only aggregate hits per cue and route.
    # No oracle route is returned to the scorer or saved as a policy decision.
    arrays['oracle_upper'] = outcomes['correct'].max(-1).sum(-1, dtype=np.float64)
    reference_raw = r.checked_member(reference, reference_files, name)
    with np.load(BytesIO(reference_raw), allow_pickle=False) as archive:
        saved = r.read_fields(archive, REFERENCE_SHAPES)
        assert saved['routes'].dtype == np.uint8
        check_reference(arrays, saved)
    with (out / name).open('xb') as handle:
        np.savez_compressed(handle, **arrays, doses=DOSES, prefix_marks=marks)
    timing = dict(world=world, reference_exact=True, read_and_score_seconds=scored - started,
                  seconds=perf_counter() - started)
    return arrays['correct'], arrays['nll_sum'], arrays['n'], timing


def summary_rows(correct, nll_sum, n, worlds):
    """Pool actual numerators over worlds and matched condition-panel cells."""
    for panel in PANELS:
        statuses = STATUSES if panel in CUE_PANELS else ('overall',)
        for status in statuses:
            cells = [(c, p) for c, (_, *assignment) in enumerate(r.CONDITIONS)
                     for p, (name, group) in enumerate(r.PANELS)
                     if name == panel and (status == 'overall' or assignment[group] == status)]
            conditions, panels = np.asarray(cells).T
            denom = int(n[panels].sum())
            hits = correct[:, conditions, :, panels].sum(axis=0)
            losses = nll_sum[:, conditions, :, panels].sum(axis=0)
            for ai, arm in enumerate(r.ARMS):
                for di, (a, b) in enumerate(DOSES):
                    count, loss = int(hits[ai, di]), float(losses[ai, di])
                    yield dict(arm=arm, A=a, B=b, panel=panel, status=status, worlds=worlds,
                               cells_per_world=len(cells), correct=count, n=denom, accuracy=count / denom,
                               nll_sum=loss, nll=loss / denom)


def strict_rows(correct, n, worlds):
    """Each world passes only if every one of its 32 × 10 cells passes."""
    accuracy = correct / n[:, None, None, None, :]
    passed = accuracy >= .95
    minima = accuracy.min(axis=(2, 4))
    condition_passes = passed.all(axis=-1).sum(axis=2)
    cell_passes = passed.sum(axis=(2, 4))
    for ai, arm in enumerate(r.ARMS):
        for di, (a, b) in enumerate(DOSES):
            minimum = minima[:, ai, di]
            cp = condition_passes[:, ai, di]
            pp = cell_passes[:, ai, di]
            common = dict(arm=arm, A=a, B=b)
            for world, low, conditions, cells in zip(worlds, minimum, cp, pp, strict=True):
                yield dict(**common, world=world, min_accuracy=float(low), worlds_passing=int(conditions == r.C),
                           worlds=1, conditions_passing=int(conditions), conditions=r.C,
                           cells_passing=int(cells), cells=r.C * r.L)
            yield dict(**common, world='pooled', min_accuracy=float(minimum.min()), worlds_passing=int((cp == r.C).sum()),
                       worlds=len(worlds), conditions_passing=int(cp.sum()), conditions=len(worlds) * r.C,
                       cells_passing=int(pp.sum()), cells=len(worlds) * r.C * r.L)


def open_reference(folder, axes, cache, fitted):
    meta, digest = r.manifest(folder, r.EVAL_KIND)
    files = meta['files']
    settings = json.loads(r.checked_member(folder, files, 'settings.json'))
    inputs = json.loads(r.checked_member(folder, files, 'inputs.json'))
    assert inputs == meta['inputs'] == dict(cache=cache, fitted=fitted)
    assert settings == meta['settings'] and settings['cache_axes'] == axes
    assert {key: settings[key] for key in axes} == axes
    assert settings['worlds'] == cache['worlds'] and settings['arms'] == list(r.ARMS)
    assert settings['axes'] == REFERENCE_AXES
    assert settings['shapes'] == {key: list(shape) for key, shape in REFERENCE_SHAPES.items()}
    assert settings['route_dtype'] == 'uint8' and settings['parameter_checkpoint'] == r.UPDATES
    names = [f'w{world}.npz' for world in cache['worlds']]
    assert set(names) == {name for name in files if name.endswith('.npz')}
    return dict(path=str(folder / 'manifest.json'), sha256=digest,
                files={key: files[key] for key in ('settings.json', 'inputs.json', *names)})


def run(args):
    import universal as u
    import util

    names = (args.name, args.source, args.fitted, args.reference)
    assert all(name.isidentifier() for name in names) and len(set(names)) == len(names)
    assert args.workers > 0
    r.qr.cpu_setup()
    started = perf_counter()
    analysis = u.ROOT / 'analysis'
    out, source, fit_folder, ref_folder = (analysis / name for name in names)
    source_settings, cache = r.open_cache(source)
    assert source_settings['options']['archive'] == 'q51base' and source_settings['dose'] == 16
    axes = {key: source_settings[key] for key in ('condition', 'marks', 'panels')}
    worlds = cache['worlds']
    fitted, binding = r.open_fitted(fit_folder, axes, worlds)
    reference = open_reference(ref_folder, axes, cache, binding)
    audits = json.loads(r.checked_member(source, cache['files'], 'world_audit.json'))
    for world, audit in zip(worlds, audits, strict=True):
        assert audit['world'] == world and audit['file'] == f'w{world}.npz'
        assert audit['sha256'] == cache['files'][audit['file']]
    inputs = dict(cache=cache, fitted=binding, reference=reference)

    out.mkdir(exist_ok=False)
    base, profile, st = r.base, r.credit.profile, r.base.st
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = base.sc.copy_sources(out, u, (sys.modules[__name__], r, r.cue_cache, r.credit, r.s, profile,
                                                  base, profile.ar, profile.agg, base.dose, st, r.qr, profile.report,
                                                  r.data, st.core, st.gain, st.latent, st.prior, prefix, prefix.learn,
                                                  sys.modules[st.TopKSAE.__module__], u, util))
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(worlds)), mp_context=mp.get_context('spawn'), initializer=r.qr.cpu_setup) as pool:
        jobs = [pool.submit(process_world, source, cache['files'], ref_folder, reference['files'], audit, fitted, out)
                for audit in audits]
        results = []
        for world, job in zip(worlds, jobs, strict=True):
            hits, loss, n, timing = job.result()
            assert timing['world'] == world
            results.append((hits, loss, n))
            progress.write(json.dumps(timing) + '\n')
    correct, nll_sum, n = (np.stack(values) for values in zip(*results, strict=True))
    profile.report.write_csv(out / 'summary.csv', list(summary_rows(correct.sum(0), nll_sum.sum(0), n.sum(0), len(worlds))))
    profile.report.write_csv(out / 'strict.csv', list(strict_rows(correct, n, worlds)))
    for item in inputs.values():
        assert u.sha(Path(item['path'])) == item['sha256']
    base.sc.verify_sources(out, u, paths, hashes)
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], device='cpu', threads_per_worker=1,
                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version.split()[0], worlds=worlds,
                    arms=r.ARMS, panels=r.PANELS, condition=r.CONDITIONS, doses=DOSES, full_dose=(128, 16),
                    reference_mark=128, parameter_checkpoint=r.UPDATES, strict_threshold=.95,
                    axes=dict(routes=('arm', 'condition', 'dose', 'pair'), correct=('arm', 'condition', 'dose', 'panel'),
                              nll_sum=('arm', 'condition', 'dose', 'panel'), n=('panel',),
                              oracle_upper=('condition', 'panel'), doses=('dose', 'A_or_B'),
                              prefix_marks=('dose', 'taught_or_witness', 'group')),
                    metrics='Clean correct counts and expected NLL under the source noise distribution. Oracle upper is the sum of maximum clean hits across frozen experts per cue and is diagnostic only.',
                    pooling='Summary sums numerators and token counts over matching condition-panel cells and worlds. Strict uses a world as the unit and requires every condition-panel cell to pass.',
                    wall_seconds=perf_counter() - started)
    u.save(out / 'inputs.json', inputs)
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_cue_exposure', inputs=inputs, settings=settings, sources=hashes))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', required=True)
    parser.add_argument('--fitted', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--workers', type=int, default=2)
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
