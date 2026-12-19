"""Replay v06 step 129 from a sealed mix checkpoint without an optimizer step."""
import argparse
from collections import Counter
import importlib
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nat_report as nr
import v06
import v06_report as report
import v06_train as trainer


nt = trainer.nt
BATCH, LENGTH, STEP = 16, 256, 129
WARMUP, REPEATS = 3, 11
MATMUL = {'mm', 'bmm', 'addmm', 'baddbmm', 'matmul'}


class OperatorShapes(TorchDispatchMode):
    """Record shapes at the ATen boundary without reading tensor contents."""

    def __init__(self):
        super().__init__()
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        name = func._schema.name
        op = name.split('::')[-1]
        if op in MATMUL or 'attention' in op:
            operands = dict(zip((arg.name for arg in func._schema.arguments), args))
            operands.update(kwargs)
            shapes = tuple((key, tuple(value.shape)) for key, value in operands.items()
                           if isinstance(value, torch.Tensor))
            self.calls[str(func), shapes] += 1
        return func(*args, **kwargs)

    def rows(self):
        return [dict(operator=op, tensor_shapes=dict(shapes), calls=count)
                for (op, shapes), count in sorted(self.calls.items())]


def profile_call(call):
    """Use a fresh global counter for each phase, including backward on an existing graph."""
    shapes = OperatorShapes()
    reads = Counter()
    sdpa = F.scaled_dot_product_attention

    def record_sdpa(query, key, value, *args, **kwargs):
        mask = kwargs.get('attn_mask')
        reads[tuple(query.shape), tuple(key.shape), tuple(value.shape),
              None if mask is None else tuple(mask.shape), kwargs.get('is_causal', False)] += 1
        return sdpa(query, key, value, *args, **kwargs)

    counter = FlopCounterMode(display=False)
    with patch.object(F, 'scaled_dot_product_attention', record_sdpa), shapes, counter:
        result = call()
    by_op = {str(op): int(count) for op, count in counter.get_flop_counts()['Global'].items()}
    return result, dict(flops=sum(by_op.values()), by_operator=by_op, aten_shapes=shapes.rows(),
                        sdpa_calls=[dict(query=q, key=k, value=v, mask=mask, causal=causal, calls=count)
                                    for (q, k, v, mask, causal), count in reads.items()])


def replay_span(cfg):
    assert cfg['batch'] == BATCH and cfg['mix'] == STEP - 1 and cfg['review'] > 0
    lo = cfg['train_start'] + (STEP - 1) * BATCH
    return lo, lo + BATCH


def training_totals(forward, backward, mix, review):
    update = forward + backward
    return dict(forward_flops_per_update=forward, backward_flops_per_update=backward,
                train_flops_per_update=update, backward_to_forward=backward / forward,
                mix_updates=mix, total_updates=mix + review,
                mix_estimated_flops=update * mix, total_estimated_flops=update * (mix + review))


def forward_comparison(profile, budget, batch):
    reference = 2 * batch * int(budget['all_full_mac_per_document'])
    counted = profile['flops']
    return dict(forward_budget_flops=reference, forward_minus_budget_flops=counted - reference,
                forward_to_budget=counted / reference)


def timing_stats(milliseconds, tokens):
    q1, median, q3 = np.percentile(milliseconds, (25, 50, 75)).tolist()
    return dict(samples_ms=list(milliseconds), q1_ms=q1, median_ms=median, q3_ms=q3,
                tokens_per_second=1000 * tokens / median)


@torch.no_grad()
def time_cuda(call, tokens, device):
    for _ in range(WARMUP):
        call()
    torch.cuda.synchronize(device)
    milliseconds = []
    for _ in range(REPEATS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        end.synchronize()
        milliseconds.append(start.elapsed_time(end))
    return timing_stats(milliseconds, tokens)


def gather_top1(pred):
    logits = pred['logits']
    if logits.shape[-2] == 1:
        selected = logits.squeeze(-2)
        return selected, torch.zeros(selected.shape[:-1], device=selected.device, dtype=torch.long)
    route = v06._route_indices(pred['log_gate'])
    chosen = logits.gather(-2, route[..., None, None].expand(*route.shape, 1, logits.shape[-1]))
    return chosen.squeeze(-2), route


def cache_accounting(route_counts, independent, batch, length, width, element_size, *, sealed_budget):
    elements = sealed_budget['top1_k_cache_elements_per_document']
    full, remainder = divmod(elements, length * width)
    assert remainder == 0 and (full in (1, v06.ROUTES) or (full == 2 and not independent))
    all_public = independent and sum(route_counts[1:]) == 0
    selected = 1 if all_public else full
    bytes_per_bank = batch * length * width * element_size
    return dict(selected_public_shortcut=all_public, full_key_banks=full, selected_key_banks=selected,
                full_k_bytes_per_document=full * bytes_per_bank // batch,
                full_k_cache_bytes=full * bytes_per_bank, selected_k_cache_bytes=selected * bytes_per_bank)


@torch.no_grad()
def inference_profile(arm, context_for, tokens, target, sealed_budget):
    def dense():
        return arm.predict(*context_for())

    def selected():
        return arm.top1(*context_for())

    cached = context_for()

    def selected_compute():
        return arm.top1(*cached)

    pred, dense_ops = profile_call(dense)
    expected, routes = gather_top1(pred)
    del pred
    actual, selected_ops = profile_call(selected)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    error = float((actual - expected).abs().max())
    ce_error = float((nt.per_position_ce(actual, target) - nt.per_position_ce(expected, target)).abs().max())
    counts = torch.bincount(routes.flatten(), minlength=v06.ROUTES).tolist()
    del actual, expected, routes
    _, compute_ops = profile_call(selected_compute)
    timings = {name: time_cuda(call, tokens.numel(), tokens.device)
               for name, call in (('dense', dense), ('selected', selected), ('selected_compute', selected_compute))}
    batch, length = tokens.shape
    cache = cache_accounting(counts, arm.mode in v06.INDEPENDENT, batch, length,
                             arm.model.dim, arm.model.tok_emb.weight.element_size(),
                             sealed_budget=sealed_budget)
    return dict(max_logit_abs=error, max_ce_abs=ce_error, route_counts=counts, cache=cache,
                operators=dict(dense=dense_ops, selected=selected_ops, selected_compute=compute_ops), timing=timings)


def load_calibration(path, labels, device):
    with np.load(path, allow_pickle=False) as archive:
        basis = tuple(torch.as_tensor(archive[key], device=device) for key in ('pca_center', 'pca_vectors'))
        statistics = {view: tuple(torch.as_tensor(archive[f'{view}_{key}'], device=device) for key in ('mean', 'scale'))
                      for view in sorted(labels - {'none'})}
    return basis, statistics


def verify_budget(arm, length, view, encoders, sealed_budget):
    dictionary_view = next((piece for piece in view.split('+') if piece in trainer.DICTIONARY_VIEWS), None)
    encoder = None if dictionary_view is None else encoders[dictionary_view]
    budget = trainer.budget(arm, length, encoder, view=view)
    assert budget == sealed_budget
    return budget


def replay_objective(arm, pred, target, valid, cut):
    if hasattr(arm, 'objective'):
        return arm.objective(pred, target, valid, cut)
    return v06.objective(pred, target, valid, arm.mode, cut)


def replay_arm(u, engine, source, arm_cfg, base, basis, statistics, encoders, totals, tokens, target, valid):
    cfg, refs = source['cfg'], source['refs']
    root, manifest = source['root'], source['manifest']
    label, mode, view = (arm_cfg[key] for key in ('label', 'mode', 'view'))
    mix, end = cfg['mix'], cfg['mix'] + cfg['review']
    identity = dict(run=source['tag'], lm=cfg['lm'])

    def member(name):
        return report.member(root, manifest, f'{label}/{name}')

    _, clocks, writing = report.trace_metrics(member('trace.csv'), cfg, arm_cfg, totals)
    historical_budget = report.budget_row(root, manifest, u, cfg, arm_cfg, totals, clocks, writing, identity)
    sealed_budget = u.read(member('budget.json'))
    finish = u.read(member('finish.json'))
    logged_summary = nr.read_summary(member('summary.csv'))
    trace = nr.csv_rows(member('trace.csv'))
    logged_replay = trace[STEP - 1]
    assert int(logged_replay['step']) == STEP and logged_replay['phase'] == 'review'
    assert int(logged_replay['answers']) == int(valid.sum())
    assert int(logged_replay['inputs']) == tokens.numel()

    path = member('mix.pt')
    digest = manifest['files'][f'{label}/mix.pt']
    assert u.sha(path) == digest == finish['checkpoints']['mix.pt']
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert (saved['config'], saved['arm'], saved['references'], saved['progress']['step']) == (cfg, arm_cfg, refs, mix)
    progress = saved['progress']
    np.testing.assert_array_equal([progress[key] for key in nr.EXPOSURES], totals[mix])
    report.close(progress['optimizer_seconds'], clocks[mix, 0])
    skipped = sum(row['gain_skipped'] == 'True' for row in trace[:mix])
    expected_clocks = {group: mix - skipped if group == 'gain' else mix for group in arm_cfg['lr']}
    assert progress['group_steps'] == expected_clocks
    arm, optimizer = trainer.build_arm(base, arm_cfg, statistics, cfg['seed'])
    trainer.restore_checkpoint(arm, optimizer, saved)
    trainer.group_clocks(optimizer, expected_clocks)
    del optimizer, saved
    fingerprint = engine.fingerprint(arm)
    budget = verify_budget(arm, tokens.shape[1], view, encoders, sealed_budget)

    def context_for():
        return trainer.make_features(arm, tokens, view, basis, statistics, encoders)

    def forward_loss():
        pred = arm.predict(*context_for())
        loss, stats = replay_objective(arm, pred, target, valid, arm_cfg['cut'])
        return loss, int(stats['admitted'])

    arm.train()
    (loss, admitted), forward = profile_call(forward_loss)
    _, backward = profile_call(loss.backward)
    replay_ce = float(loss.detach())
    assert np.isfinite(replay_ce)
    del loss
    arm.zero_grad(set_to_none=True)
    arm.eval()
    infer = inference_profile(arm, context_for, tokens, target, sealed_budget)
    assert engine.fingerprint(arm) == fingerprint
    assert u.sha(path) == digest
    policy = infer['timing']
    params = ('total', 'trainable', 'dictionary_encoder', 'nominal_active_all',
              'nominal_active_top1_private', 'nominal_active_top1_public', 'private_gain_q_parameters_per_route')
    result = dict(**identity, arm=label, mode=mode, view=view, mix_sha256=digest, arm_fingerprint=fingerprint,
                  replay_step=STEP, batch=tokens.shape[0], length=tokens.shape[1], answers=int(valid.sum()),
                  replay_admitted=admitted, original_admitted=int(logged_replay['admitted']), replay_ce=replay_ce,
                  original_step_ce=float(logged_replay['ce']), replay_minus_original_ce=replay_ce - float(logged_replay['ce']),
                  **{key: budget[key] for key in params},
                  **training_totals(forward['flops'], backward['flops'], mix, cfg['review']),
                  **forward_comparison(forward, budget, tokens.shape[0]),
                  **infer['cache'], max_logit_abs=infer['max_logit_abs'], max_ce_abs=infer['max_ce_abs'],
                  **{f'selected_count_{i}': count for i, count in enumerate(infer['route_counts'])},
                  dense_inference_flops=infer['operators']['dense']['flops'],
                  selected_inference_flops=infer['operators']['selected']['flops'],
                  selected_compute_flops=infer['operators']['selected_compute']['flops'],
                  dense_to_selected_inference_flops=infer['operators']['dense']['flops'] / infer['operators']['selected']['flops'],
                  dense_to_selected_median=policy['dense']['median_ms'] / policy['selected']['median_ms'],
                  original_mix_elapsed_seconds=float(logged_summary[label, mix, 'all']['wall_seconds']),
                  original_total_elapsed_seconds=finish['wall_seconds'],
                  original_mix_optimizer_seconds=historical_budget['optimizer_seconds_mix'],
                  original_total_optimizer_seconds=historical_budget['optimizer_seconds_total'],
                  original_mix_train_wall_seconds=float(clocks[mix, 1]),
                  original_total_train_wall_seconds=float(clocks[end, 1]),
                  original_inference_mean_seconds=finish['inference']['mean_seconds'])
    for name, timing in policy.items():
        result.update({f'{name}_{key}': timing[key] for key in ('q1_ms', 'median_ms', 'q3_ms', 'tokens_per_second')})
    detail = dict(summary=result, forward=forward, backward=backward, inference=infer,
                  original_inference=finish['inference'], sealed_budget=sealed_budget)
    return result, detail


def run(tag, tags, arms):
    import engine
    import probe_capture
    import sae_collect
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    assert arms is None or len(arms) == len(set(arms))
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    preflight_corpora = {name: sae_collect.corpus_path(u.read(u.ROOT / 'analysis' / name / 'config.json'))
                        for name in tags}
    assert len(set(preflight_corpora.values())) == 1, 'mixed corpora'
    assets = (preflight_corpora[tags[0]], *nt.ASSETS[1:])
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    modules = ('v06', 'v07', 'v08', 'v09', 'v10', 'v06_signals', 'ffn_credit', 'ffn_residual', 'v06_train', 'v06_report',
               'nat_train', 'nat_data', 'nat_report', 'nat_gain',
               'universal', 'util', 'sae_collect', 'sae_step', 'per_layer', 'pyramid', 'phase_layout',
               'joint_query', 'engine', 'probe_capture', 'pair_response', 'text_verify', 'topk_sae', 'telemetry')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in modules)]
    src = out / 'src'
    src.mkdir()
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)

    upstream = {}
    runs = [report.open_run(u, name, upstream) for name in tags]
    for run in runs:
        assert sae_collect.corpus_path(run['cfg']) == preflight_corpora[run['tag']], 'sealed corpus differs from preflight'
    selected = {run['tag']: [arm for arm in run['cfg']['arms'] if arms is None or arm['label'] in arms] for run in runs}
    if arms is not None:
        assert {arm['label'] for group in selected.values() for arm in group} == set(arms)
    reference = runs[0]
    design = {key: value for key, value in reference['cfg'].items() if key not in ('arms', 'lm')}
    arm_designs = {}
    for run in runs:
        assert {key: value for key, value in run['cfg'].items() if key not in ('arms', 'lm')} == design
        assert run['stream'] == reference['stream']
        for key, mask in reference['masks'].items():
            assert run['masks'][key].dtype == mask.dtype
            np.testing.assert_array_equal(run['masks'][key], mask)
        for arm in selected[run['tag']]:
            assert arm_designs.setdefault(arm['label'], arm) == arm

    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(design['seed'])
    random.seed(design['seed'])
    np.random.seed(design['seed'])
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
                                         torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                                         device=str(device), gpu=torch.cuda.get_device_name(device), dtype='float32',
                                         tf32=False, deterministic=True,
                                         cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    lo, hi = replay_span(reference['cfg'])
    expected_totals = report.audit_stream(u, reference['cfg'], reference['refs'], reference['stream'], reference['masks'])
    dclm_root = u.ROOT / sae_collect.corpus_path(reference['cfg'])
    train, index, groups = (np.load(dclm_root / name, mmap_mode='r', allow_pickle=False)
                            for name in ('train.npy', 'train_index.npy', 'groups.npy'))
    rows = train[lo:hi]
    assert rows.shape == (BATCH, LENGTH + 1) and rows.dtype == np.uint16
    valid = torch.as_tensor(nt.data.review_mask(groups[rows[:, 1:]], review=True), device=device)
    assert valid.any()
    words = nt.ids(rows, device)
    tokens, target = words[:, :-1], words[:, 1:]
    table, details = [], []
    for source in runs:
        group = selected[source['tag']]
        if not group:
            continue
        cfg = source['cfg']
        asset_dir = out / 'assets' / source['tag']
        asset_dir.mkdir(parents=True)
        dclm, sae_dir, model_spec, inputs = sae_collect.assets(u, cfg, asset_dir)
        assert dclm == dclm_root and model_spec == source['model'] and inputs == source['refs']['inputs']
        base = probe_capture.load_model(model_spec)
        assert engine.fingerprint(base) == source['fingerprint']
        views = {arm['view'] for arm in group}
        calibration = report.member(source['root'], source['manifest'], 'features.npz')
        basis, statistics = load_calibration(calibration, views, device)
        pieces = {piece for view in views for piece in view.split('+')}
        encoders = nt.load_encoders(sae_dir, model_spec, cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
        for arm_cfg in group:
            print(source['tag'], arm_cfg['label'], 'replaying step', STEP, flush=True)
            row, detail = replay_arm(u, engine, source, arm_cfg, base, basis, statistics, encoders,
                                     expected_totals, tokens, target, valid)
            table.append(row)
            details.append(detail)
        assert engine.fingerprint(base) == source['fingerprint']
        del base, encoders

    nr.write_csv(out / 'summary.csv', table)
    u.save(out / 'profiles.json', details)
    settings = dict(step=STEP, weights_after_completed_step=STEP - 1, replay_lines=[lo, hi],
                    replay_sha256=u.digest(rows, index[lo:hi]), stream=reference['stream'],
                    mask='First review update. Targets in groups 0 and 1 contribute loss. All input positions remain visible.',
                    extrapolation='One fixed-shape replay at mix weights multiplied by the original update counts. The replay does not estimate changes in kernels or gradients across updates.',
                    accounting='ATen operator FLOPs using the installed FlopCounterMode, not hardware counters. Two FLOPs per MAC. Excludes pointwise work including bias adds, norms, optimizer, softmax, labels and cache bytes. addmm counts its matrix product. Parameter totals include bias parameters.',
                    sdpa='Registered fused SDPA formulas use the full query by key rectangle even with causal or local masks. Their backward formulas count score recomputation. Decomposed attention is counted through the executed registered operators. Logical SDPA calls and observed ATen operand shapes are reported separately.',
                    active='Original nominal active counts subtract unselected MoE matrices. The native path executes all expert matrix multiplications.',
                    cache='The verified sealed budget defines the full logical K bank count. Independent routing with all positions public uses one bank in selected replay. Shared K can serve multiple reads, and logical banks generated in sequence do not measure peak allocation.',
                    objective='Training replay uses the arm objective when provided and includes its counterfactual computation. FFN exact evaluates pair CE, while FFN wrong uses the permuted tangent approximation. Inference runs in eval mode with gradients disabled.',
                    timing='CUDA events outside profiling. Dense returns all branch logits. Selected calls real Top1. Both include prefix encode and features. Selected compute starts from cached context and features. Inputs are already on device.',
                    warmups=WARMUP, timed_repeats=REPEATS,
                    original_wall='Mix elapsed is the original all-bucket mix evaluation wall field. Total elapsed is the original finish wall field. Training wall and CUDA update clocks are reported separately.')
    if 'corpus' in reference['cfg']:
        settings['corpus'] = reference['cfg']['corpus']
    u.save(out / 'settings.json', settings)
    for source in runs:
        provenance = source['provenance']
        path = Path(provenance['path'])
        assert u.sha(path) == provenance['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(path) == provenance['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    assert all(u.sha(path) == u.sha(src / path.name) == hashes[str(path)] for path in paths)
    u.seal(out, dict(kind='v5_v06_cost_replay', runs={source['tag']: source['provenance'] for source in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('runs', nargs='+')
    cli.add_argument('--arms', nargs='+')
    args = cli.parse_args()
    run(args.tag, args.runs, args.arms)
