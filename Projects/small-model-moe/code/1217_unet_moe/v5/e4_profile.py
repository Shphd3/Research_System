"""Profile matrix and attention FLOPs by replaying sealed E1-family runs."""
import argparse
from collections import Counter
from itertools import islice
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import e1_report as report
import e1_retention as retention
import e10_write
import e9_task
from v06_cost import profile_call


trainer, nr, sae = report.trainer, report.nr, report.sae
TIE_TAG, TIE_STEP, TIE_LAYER = 'l12sp', 77, 2
MATRIX = {'mm', 'bmm', 'addmm', 'baddbmm', 'matmul', '_scaled_mm'}
LOSS_FIELDS = ('ce', 'aux', 'objective')
TRANSFER_COLUMNS = ('transfer_supervised', 'transfer_layer')
TRANSFER_REPLAY_FIELDS = (*TRANSFER_COLUMNS, 'transfer_clock')
SEALED_REVIEW = {'ffn_split', 'credit_path', 'q_fallback', 'detail_write', 'query_basis'}
PHASE_ONLY = SEALED_REVIEW - {'ffn_split'}


def operator_summary(profile):
    def included(operator):
        name = operator.removeprefix('aten.').split('.')[0]
        return name in MATRIX or 'scaled_dot_product' in name or name.startswith(('_flash_attention', '_efficient_attention'))

    raw = profile['by_operator']
    assert profile['flops'] == sum(raw.values())
    matrix = {op: count for op, count in raw.items() if included(op)}
    excluded = {op: count for op, count in raw.items() if op not in matrix}
    return dict(**profile, matrix_attention_flops=sum(matrix.values()), matrix_attention_by_operator=matrix,
                excluded_by_operator=excluded)


def update_class(row):
    if 'qb_sample' in row:
        return -1, row['phase'] == 'mix'
    if 'dw_enabled' in row:
        return -1, bool(int(row['dw_enabled']))
    if 'qf_train' in row:
        return -1, bool(int(row['qf_train']))
    if trainer.e89_credit.WIDTH_FIELD in row:
        return -1, row['phase'] == 'mix'
    if 'es_enabled' in row:
        return -1, bool(int(row['es_enabled']))
    if 'e66_enabled' in row:
        return -1, bool(int(row['e66_enabled']) and int(row['e66_sampled']) > 0)
    if 'transfer_supervised' in row:
        return -1, int(row['transfer_supervised'])
    if 'task_depth' in row:
        return -1, int(row['task_depth']) > 0
    if 'write_count' in row:
        return -1, int(row['write_count']) > 0
    if 'mass_bootstrap' in row:
        return -1, int(row['mass_bootstrap']) == 1
    layer = row['probe_layer']
    return (int(layer), int(row['probe_admitted']) > 0) if layer != '' else (-1, False)


def sample_steps(trace, cfg, depth):
    """Profile the first actual update in each observed backward class."""
    teaching = 'transfer_method' in cfg
    task_enabled = 'task_method' in cfg
    write_enabled = 'write_method' in cfg
    mass_enabled = 'mass_rule' in cfg
    velocity_enabled = 'ffn_velocity' in cfg
    samples, first_teacher_by_layer = {}, {}
    for row in trace:
        assert ('transfer_supervised' in row) == teaching, 'trace and transfer config disagree'
        assert ('task_depth' in row) == task_enabled, 'trace and task config disagree'
        assert ('write_count' in row) == write_enabled, 'trace and write config disagree'
        step = int(row['step'])
        key = update_class(row)
        assert (trainer.e89_credit.WIDTH_FIELD in row) == ('credit_path' in cfg)
        if 'credit_path' in cfg:
            assert row['phase'] == ('mix' if step <= cfg['mix'] else 'review') and row['probe_layer'] == ''
        assert ('qb_sample' in row) == ('query_basis' in cfg)
        if 'query_basis' in cfg:
            assert row['phase'] == ('mix' if step <= cfg['mix'] else 'review') and row['probe_layer'] == ''
            assert int(row['qb_sample']) == int(trainer.e95_signed.sampled(cfg, step))
        assert ('dw_enabled' in row) == ('detail_write' in cfg)
        if 'detail_write' in cfg:
            assert row['phase'] == ('mix' if step <= cfg['mix'] else 'review') and row['probe_layer'] == ''
            assert int(row['dw_enabled']) == int(step <= cfg['mix'])
        assert ('qf_train' in row) == ('q_fallback' in cfg)
        if 'q_fallback' in cfg:
            mix_step = step <= cfg['mix']
            assert row['phase'] == ('mix' if mix_step else 'review') and row['probe_layer'] == ''
            assert int(row['qf_train']) == int(mix_step)
        assert ('es_enabled' in row) == ('ffn_split' in cfg), 'trace and FFN split config disagree'
        if 'ffn_split' in cfg:
            mix_step = step <= cfg['mix']
            assert row['phase'] == ('mix' if mix_step else 'review')
            assert int(row['es_enabled']) == int(mix_step) and row['probe_layer'] == ''
        assert ('e66_enabled' in row) == velocity_enabled, 'trace and velocity config disagree'
        if velocity_enabled:
            report.audit_velocity(row, cfg, step, row['phase'], depth)
            assert row['probe_layer'] == ''
        assert ('mass_bootstrap' in row) == mass_enabled, 'trace and mass config disagree'
        if task_enabled or write_enabled:
            assert key == (-1, row['phase'] == 'mix') and row['probe_layer'] == ''
        if mass_enabled:
            assert int(row['mass_bootstrap']) == int(step == 1) and row['probe_layer'] == ''
        samples.setdefault(key, step)
        if teaching and key[1] > 0:
            first_teacher_by_layer.setdefault(int(row['transfer_layer']), step)
    steps = set(samples.values())
    if cfg['mode'] == 'split' and 'path_only' not in cfg:
        assert {layer for layer, _ in samples} == set(range(depth))
    else:
        if teaching:
            steps.update(first_teacher_by_layer.values())
        elif mass_enabled:
            assert samples == {(-1, True): 1, (-1, False): 2}
        elif velocity_enabled:
            expected = {(-1, False): 1}
            if cfg['mix'] >= 2:
                expected[-1, True] = 2
            assert samples == expected
        elif cfg.keys() & SEALED_REVIEW:
            assert samples == {(-1, True): 1, (-1, False): cfg['mix'] + 1}
            if cfg.keys() & PHASE_ONLY:
                return samples, steps
        elif task_enabled or write_enabled:
            assert samples.keys() == {(-1, False), (-1, True)}
        else:
            assert samples.keys() == {(-1, False)}
        steps.update(int(row['step']) for row in trace[:2])
        if 'path_only' in cfg:
            for row in trace:
                if any(int(row[f'factual_l{i}_eligible_private']) for i in range(depth)):
                    steps.add(int(row['step']))
                    break
    return samples, steps


def credit_matrix_flops(row, cfg, dim):
    return trainer.e89_credit.matrix_flops(cfg['credit_path'], int(row['credit_count']),
                                           int(row[trainer.e89_credit.WIDTH_FIELD]), dim)


def budget_rows(tag, trace, samples, profiles, *, cfg=None, dim=None):
    accumulated = 0
    for row in trace:
        layer, admitted = update_class(row)
        representative = samples[layer, admitted]
        count = profiles[representative]['matrix_attention_flops']
        credit_cost = {}
        if trainer.e89_credit.WIDTH_FIELD in row:
            extra = credit_matrix_flops(row, cfg, dim)
            base_count = count - profiles[representative]['e89_credit_matrix_flops']
            assert base_count > 0
            count = base_count + extra
            credit_cost = dict(e89_credit_matrix_flops=extra, e89_base_matrix_attention_flops=base_count)
            if int(row['step']) in profiles:
                assert count == profiles[int(row['step'])]['matrix_attention_flops']
        accumulated += count
        result = dict(run=tag, step=int(row['step']), phase=row['phase'], inputs=int(row['inputs']),
                      answers=int(row['answers']), probe_layer=layer if layer >= 0 else None,
                      probe_admitted=int(row['probe_admitted']), representative_step=representative,
                      directly_profiled=int(row['step']) in profiles, update_flops=count, cumulative_flops=accumulated,
                      update_cuda_seconds=float(row['step_cuda_seconds']), update_wall_seconds=float(row['step_wall_seconds']),
                      **credit_cost)
        if 'dw_enabled' in row:
            result[trainer.e94_detail.FLOP_FIELD] = profiles[representative][trainer.e94_detail.FLOP_FIELD]
        if 'qf_train' in row:
            cost = trainer.e93_fallback.matrix_flops(int(row['inputs']), dim, admitted)
            assert count > sum(cost.values())
            result.update(cost)
        if 'transfer_supervised' in row:
            result.update({key: int(row[key]) for key in TRANSFER_COLUMNS})
        if 'mass_bootstrap' in row:
            result['mass_bootstrap'] = int(row['mass_bootstrap'])
        if 'e66_enabled' in row:
            enabled = int(row['e66_enabled'])
            result.update(e66_enabled=enabled, e66_sampled=int(row['e66_sampled']) if enabled else None)
        yield result


def phase_rows(tag, rows):
    for phase in ('mix', 'review', 'total'):
        selected = [row for row in rows if phase == 'total' or row['phase'] == phase]
        inputs = sum(row['inputs'] for row in selected)
        total = sum(row['update_flops'] for row in selected)
        yield dict(run=tag, phase=phase, updates=len(selected), inputs=inputs,
                   answers=sum(row['answers'] for row in selected), update_flops=total, flops_per_input=total / inputs,
                   update_cuda_seconds=sum(row['update_cuda_seconds'] for row in selected),
                   update_wall_seconds=sum(row['update_wall_seconds'] for row in selected))


def verify_environment(recorded, current):
    for key in ('torch', 'cuda', 'gpu', 'parameters', 'autocast', 'tf32', 'deterministic', 'cublas_workspace'):
        assert recorded[key] == current[key], (key, recorded[key], current[key])


def tie_record(log_gate, archived, cut):
    log_gate = log_gate.detach()
    assert log_gate.dtype == torch.float32
    device = str(log_gate.device)
    with torch.autocast(device_type=log_gate.device.type, enabled=False):
        probability = log_gate.exp()
        hard, rounded = log_gate.argmax(-1), probability.argmax(-1)
        different = torch.nonzero(hard != rounded)
        hard_private = (hard != 0).sum()
        exp_private = (rounded != 0).sum()
        eligible_private = ((probability[..., 0] < cut) & (hard != 0)).sum()
    log_gate, probability, hard, rounded = (value.cpu() for value in (log_gate, probability, hard, rounded))
    with torch.autocast(device_type='cpu', enabled=False):
        cpu_probability = log_gate.exp()
        cpu_rounded = cpu_probability.argmax(-1)
    sites = []
    for batch, position in different.tolist():
        i = batch, position
        sites.append(dict(batch=batch, position=position, hard=int(hard[i]), rounded=int(rounded[i]),
                          logp=log_gate[i].tolist(), exp=probability[i].tolist(),
                          cpu_exp=cpu_probability[i].tolist(), cpu_rounded=int(cpu_rounded[i])))
    legacy = round(hard.numel() * sum(float(archived[f'k_l{TIE_LAYER}_route{i}_top1']) for i in range(1, trainer.ROUTES)))
    return dict(device=device, shape=list(log_gate.shape), differences=sites, hard_private=int(hard_private),
                exp_private=int(exp_private), eligible_private=int(eligible_private),
                cpu_exp_private=int((cpu_rounded != 0).sum()),
                cpu_exp_argmax_disagreements=int((cpu_rounded != rounded).sum()),
                archived_private=legacy, archived_eligible_private=int(archived[f'factual_l{TIE_LAYER}_eligible_private']))


def check_tie(record):
    assert len(record['differences']) == 1, record
    site = record['differences'][0]
    hard, rounded = site['hard'], site['rounded']
    assert rounded == 0 and hard != 0 and site['logp'][hard] > site['logp'][0]
    assert site['exp'][hard] == site['exp'][0]
    assert record['hard_private'] == record['eligible_private'] == record['archived_eligible_private'] == 3317
    assert record['exp_private'] == record['archived_private'] == 3316


def transfer_replay_record(actual, archived):
    observed = {key: actual[key] for key in TRANSFER_REPLAY_FIELDS}
    expected = {key: int(archived[key]) for key in TRANSFER_REPLAY_FIELDS}
    weighted = actual['transfer_weighted']
    return dict(actual=observed, archived=expected, weighted=weighted,
                archived_weighted=float(archived['transfer_weighted']),
                objective_error=actual['objective'] - (actual['ce'] + trainer.BALANCE * actual['aux'] + weighted))


def check_transfer_replay(record):
    assert record['actual'] == record['archived'], record
    report.close(record['weighted'], record['archived_weighted'], atol=5e-6, rtol=1e-6)
    report.close(record['objective_error'], 0., atol=5e-6, rtol=0.)


def task_replay_record(actual, archived):
    counters = (key for key in e9_task.TASK_FIELDS if key not in e9_task.TASK_LOSS_FIELDS)
    count_errors = {key: actual[key] - int(archived[key]) for key in counters}
    loss_errors = {key: actual[key] - float(archived[key]) for key in e9_task.TASK_LOSS_FIELDS}
    objective_error = actual['objective'] - (actual['ce'] + trainer.BALANCE * actual['aux'] + actual['task_weighted'])
    return dict(count_errors=count_errors, loss_errors=loss_errors, objective_error=objective_error)


def check_task_replay(record, archived):
    assert not any(record['count_errors'].values()), record
    assert record['loss_errors']['task_coefficient'] == 0.
    for key in ('task_raw', 'task_weighted'):
        tolerance = 5e-6 + 1e-6 * abs(float(archived[key]))
        assert abs(record['loss_errors'][key]) <= tolerance, (key, record)
    report.close(record['objective_error'], 0., atol=5e-6, rtol=0.)


def write_replay_record(actual, archived):
    decimal = ('write_loss', *e10_write.WRITE_GRAD_FIELDS)
    counts = (key for key in e10_write.WRITE_FIELDS if key not in decimal)
    count_errors = {key: actual[key] - int(archived[key]) for key in counts}
    value_errors = {key: actual[key] - float(archived[key]) for key in decimal}
    objective_error = actual['objective'] - (actual['ce'] + trainer.BALANCE * actual['aux'])
    return dict(count_errors=count_errors, value_errors=value_errors, objective_error=objective_error)


def check_write_replay(record, archived):
    assert not any(record['count_errors'].values()), record
    if int(archived['write_count']) == 0:
        assert all(error == 0. for error in record['value_errors'].values()), record
    else:
        for key, error in record['value_errors'].items():
            assert abs(error) <= 5e-6 + 1e-6 * abs(float(archived[key])), (key, record)
    report.close(record['objective_error'], 0., atol=5e-6, rtol=0.)


def check_velocity_replay(actual, archived, cfg, step, depth):
    phase = archived['phase']
    expected = report.audit_velocity(archived, cfg, step, phase, depth)
    observed = report.audit_velocity(actual, cfg, step, phase, depth)
    for key in trainer.VELOCITY_COUNTS:
        assert observed[key] == expected[key], (step, key, observed[key], expected[key])
    for key in trainer.VELOCITY_VALUES:
        if expected[key] is not None:
            report.close(observed[key], expected[key], atol=1e-10, rtol=1e-6)
    report.close(actual['objective'], actual['ce'] + trainer.BALANCE * actual['aux'], atol=5e-6, rtol=0.)
    return dict(actual=observed, archived=expected)


def velocity_matrix_flops(sampled, arch):
    experts, dim, hidden = (arch[key] for key in ('experts', 'dim', 'hidden'))
    # Two expert products and one router product on every sampled position.
    return 2 * sampled * experts * dim * (2 * hidden + 1)


def check_sample_classes(trace, samples, profiles):
    for step, profile in profiles.items():
        row = trace[step - 1]
        reference = profiles[samples[update_class(row)]]
        assert profile['matrix_attention_by_operator'] == reference['matrix_attention_by_operator'], (step, update_class(row))
        assert profile['matrix_attention_flops'] > 0


def mix_checkpoint_progress(cumulative, trace, mix, depth):
    """Add the per-layer probe totals stored in checkpoint progress."""
    by_layer = [dict.fromkeys(trainer.PROBE_COUNTS, 0) for _ in range(depth)]
    for row in trace[:mix]:
        layer, _ = update_class(row)
        if layer >= 0:
            for key in trainer.PROBE_COUNTS:
                by_layer[layer][key] += int(row[key])
    # Match trainer.run.assess by placing probe totals before the timing fields.
    items = list(cumulative[mix].items())
    timing_start = next((i for i, (key, _) in enumerate(items) if key in report.TIMES), len(items))
    items.insert(timing_start, ('probe_by_layer', by_layer))
    return dict(items)


def replay_batches(train, groups, cfg, replay_through, sampled):
    batches = islice(trainer.data.updates(train, groups, cfg), replay_through)
    if cfg.keys() & SEALED_REVIEW:
        return (batch for batch in batches if batch[0] in sampled)
    return batches


def restore_mix_update(u, engine, arm, model, optimizer, adapters, progress):
    """Restore the sealed mix boundary for one factual review update."""
    cfg = arm['cfg']
    mix = cfg['mix']
    path = arm['root'] / 'mix.pt'
    assert u.sha(path) == arm['finish']['checkpoints']['mix.pt']
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config'] == cfg and saved['references'] == arm['refs']
    assert saved['step'] == saved['data_cursor'] == progress['step'] == mix
    assert saved['tokens'] == progress['answers']
    trainer.verify_tree(saved['progress'], progress)
    base_groups = engine.snapshot(optimizer.state_dict()['param_groups'])
    trainer.verify_tree(saved['optimizer']['param_groups'], base_groups)
    if adapters is None:
        assert saved['adapter_optimizer'] is None
    else:
        adapter_groups = engine.snapshot(adapters.state_dict()['param_groups'])
        trainer.verify_tree(saved['adapter_optimizer']['param_groups'], adapter_groups)
    model.load_state_dict(saved['model'], strict=True)
    trainer.verify_tree(engine.snapshot(model.state_dict()), saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = group['lr'].to(device=group['params'][0].device)
    trainer.verify_tree(engine.snapshot(optimizer.state_dict()), saved['optimizer'])
    if adapters is not None:
        adapters.load_state_dict(saved['adapter_optimizer'])
        trainer.verify_tree(engine.snapshot(adapters.state_dict()), saved['adapter_optimizer'])
    gates = list(saved['progress']['adapter_steps'])
    trainer.check_clocks(model, optimizer, adapters, mix, gates)
    engine.load_rng(saved['rng'])
    return gates


def replay(u, engine, out, arm, arch, train, groups, cumulative, device, *, audit_tie):
    tag, cfg, refs = arm['tag'], arm['cfg'], arm['refs']
    trace = nr.csv_rows(arm['root'] / 'trace.csv')
    representatives, sampled = sample_steps(trace, cfg, arch['depth'])
    if audit_tie:
        settings = u.read(arm['root'] / 'settings.json')
        assert tag == TIE_TAG and cfg['mode'] == 'split' and 'path_grad' in cfg
        assert cfg.get('gain_side', 'query') == 'query' and 'path_only' not in cfg
        assert cfg['cut'] > .5 and 'route_top1_source' not in settings
    replay_through = max(max(sampled), TIE_STEP if audit_tie else 0)
    initial = {}
    base, optimizer, start_hash = trainer.load_base(
        u, engine, cfg, initial, refs['inputs'][sae.ORIGINAL_CORPUS]['manifest_sha256'])
    parent = trainer.parent_asset(cfg)
    assert start_hash == refs['base_fingerprint'] and initial[parent] == refs['inputs'][parent]
    lr = trainer.set_projection_rates(base, optimizer, cfg)
    if lr:
        assert lr == report.audit_projection_settings(cfg, u.read(arm['root'] / 'settings.json'))
    model = trainer.build_model(base, cfg).train()
    if 'detail_write' in cfg:
        detail_settings = u.read(arm['root'] / 'settings.json')['detail_write']
        assert model.detail_receipt['axis_sha256'] == detail_settings['axis_sha256']
        report.close(model.detail_receipt['gram_eigenvalues'], detail_settings['gram_eigenvalues'])
    torch.manual_seed(cfg['seed'])
    adapters = trainer.adapter_optimizer(model, cfg['adapter_lr'])
    gates = [0] * base.depth if adapters is not None else []
    banks = [0] * base.depth if 'path_grad' in cfg else None
    trainer.check_clocks(model, optimizer, adapters, 0, gates, banks)
    budget = trainer.parameter_budget(model)
    assert budget == {key: arm['budget'][key] for key in budget}
    training_groups = trainer.credit_groups(groups, device, cfg)
    measurements, replay_checks, tie = {}, [], None
    tie_path = out / f'{tag}_tie.json'
    mix = cfg['mix']
    progress = mix_checkpoint_progress(cumulative, trace, mix, base.depth)
    replayed_steps = []
    for step, x, y, keep, exposure in replay_batches(train, groups, cfg, replay_through, sampled):
        old = trace[step - 1]
        assert step == int(old['step']) and exposure == {key: int(old[key]) for key in exposure}
        if cfg.keys() & SEALED_REVIEW and step == mix + 1:
            gates[:] = restore_mix_update(u, engine, arm, model, optimizer, adapters, progress)
        x, y = trainer.ids(x, device), trainer.ids(y, device)
        keep = torch.as_tensor(keep, device=device)

        def update():
            return trainer.update(model, optimizer, adapters, x, y, keep, step, cfg, gates, banks,
                                  groups=training_groups)

        if audit_tie and step == TIE_STEP:
            adapter = model.adapters[TIE_LAYER]
            original = adapter.log_gate
            captured = []

            def capture(normalized):
                result = original(normalized)
                # The first call at this layer is the factual pass. Trials run afterward.
                if not captured:
                    assert result.shape == (*x.shape, trainer.ROUTES)
                    captured.append(result.detach())
                return result

            with patch.object(adapter, 'log_gate', side_effect=capture):
                if step in sampled:
                    actual, profile = profile_call(update)
                    measurements[step] = operator_summary(profile)
                else:
                    actual = update()
            log_gate, = captured
            tie = tie_record(log_gate, old, cfg['cut'])
            tie.update(run=tag, step=step, layer=TIE_LAYER)
        elif step in sampled:
            actual, profile = profile_call(update)
            measurements[step] = operator_summary(profile)
        else:
            actual = update()
        replayed_steps.append(step)
        if step in sampled or audit_tie:
            differences = {key: actual[key] - float(old[key]) for key in LOSS_FIELDS}
            match = (actual['probe_layer'], actual['probe_admitted']) == (
                int(old['probe_layer']) if old['probe_layer'] else None, int(old['probe_admitted']))
            check = dict(step=step, loss_error=differences, probe_matches=match)
            if 'transfer_method' in cfg:
                check['transfer'] = transfer_replay_record(actual, old)
            if 'task_method' in cfg:
                check['task'] = task_replay_record(actual, old)
            if 'write_method' in cfg:
                check['write'] = write_replay_record(actual, old)
            if 'mass_rule' in cfg:
                check['mass'] = {key: actual[key] - int(old[key]) for key in trainer.mass_trace_fields(base.depth)}
            if 'ffn_velocity' in cfg:
                check['velocity'] = check_velocity_replay(actual, old, cfg, step, base.depth)
            if 'ffn_split' in cfg:
                args = (cfg, old['phase'], exposure['inputs'], exposure['tails'])
                expected_split = report.audit_ffn_split(old, *args)
                observed_split = report.audit_ffn_split(actual, *args)
                for key in trainer.e86_split.FIELDS:
                    atol = 0. if key in ('es_enabled', 'es_top1_change', 'es_top2_change') else 5e-6
                    report.close(observed_split[key], expected_split[key], atol=atol, rtol=0.)
                check['ffn_split'] = dict(actual=observed_split, archived=expected_split)
            if 'credit_path' in cfg:
                keys = ('credit_count', trainer.e89_credit.WIDTH_FIELD)
                observed = {key: int(actual[key]) for key in keys}
                archived_credit = {key: int(old[key]) for key in keys}
                assert observed == archived_credit
                extra = credit_matrix_flops(actual, cfg, arch['dim'])
                measurements[step]['e89_credit_matrix_flops'] = extra
                assert measurements[step]['matrix_attention_flops'] > extra
                check['credit_rectangle'] = observed
            if 'q_fallback' in cfg:
                args = (cfg, old['phase'], exposure['answers'], exposure['tails'])
                expected_fallback = report.audit_q_fallback(old, *args)
                observed_fallback = report.audit_q_fallback(actual, *args)
                for key, value in expected_fallback.items():
                    observed = observed_fallback[key]
                    if value is None or key in trainer.e93_fallback.COUNT_FIELDS:
                        assert observed == value, (step, key)
                    else:
                        report.close(observed, value, atol=5e-6, rtol=1e-6)
                check['q_fallback'] = dict(actual=observed_fallback, archived=expected_fallback)
                measurements[step].update(trainer.e93_fallback.matrix_flops(x.numel(), base.dim, step <= mix))
            if 'detail_write' in cfg:
                detail = trainer.e94_detail
                expected_detail = detail.audit(old, cfg, old['phase'])
                observed_detail = detail.audit(actual, cfg, old['phase'])
                report.close(list(observed_detail.values()), list(expected_detail.values()), atol=1e-10, rtol=1e-6)
                extra = detail_settings['projection_matrix_flops'] * observed_detail['dw_enabled']
                measurement = measurements[step]
                mm = sum(value for name, value in measurement['matrix_attention_by_operator'].items()
                         if name.removeprefix('aten.').split('.')[0] == 'mm')
                assert mm >= extra
                measurement[detail.FLOP_FIELD] = extra
                check['detail_write'] = dict(actual=observed_detail, archived=expected_detail)
            if 'query_basis' in cfg:
                args = (cfg, step, exposure['tails'])
                expected_basis = trainer.e95_signed.audit(old, *args)
                observed_basis = trainer.e95_signed.audit(actual, *args)
                for key in ('qb_sample', *trainer.e95_signed.COUNTS):
                    assert observed_basis[key] == expected_basis[key], (step, key)
                for key in (*trainer.e95_signed.MEANS, 'qb_ac_dot', 'qb_ac_negative', 'qb_max_norm_sq_error'):
                    report.close(observed_basis[key], expected_basis[key], atol=5e-6, rtol=1e-6)
                check['query_basis'] = dict(actual=observed_basis, archived=expected_basis)
            replay_checks.append(check)
            if tie is not None:
                tie['loss_error'] = differences
                tie['through_step_checks'] = replay_checks
                tie['replay_logged_factual_private'] = actual[f'factual_l{TIE_LAYER}_eligible_private']
                u.save(tie_path, tie)
        expected = cumulative[step]
        if gates != expected['adapter_steps'] or (banks is not None and banks != expected['bank_steps']):
            u.save(out / f'{tag}_replay_mismatch.json', dict(step=step, gates=gates, banks=banks, expected=expected,
                                                           checks=replay_checks))
            assert False, (tag, step, 'adapter clocks differ')
    if 'ffn_split' in cfg:
        assert replayed_steps == sorted({1, 2, mix + 1})
    if cfg.keys() & PHASE_ONLY:
        assert replayed_steps == [1, mix + 1]
    if 'detail_write' in cfg:
        assert trainer.e94_detail.axis_hashes(model.detail_axes) == detail_settings['axis_sha256']
    trainer.check_clocks(model, optimizer, adapters, replay_through, gates, banks)
    assert set(measurements) == sampled
    u.save(out / f'{tag}_replay_checks.json', replay_checks)
    for row in replay_checks:
        assert row['probe_matches'], (tag, row)
        if 'transfer_method' in cfg:
            check_transfer_replay(row['transfer'])
        archived = trace[row['step'] - 1]
        if 'task_method' in cfg:
            check_task_replay(row['task'], archived)
        if 'write_method' in cfg:
            check_write_replay(row['write'], archived)
        if 'mass_rule' in cfg:
            assert not any(row['mass'].values()), (tag, row)
        for key, error in row['loss_error'].items():
            assert abs(error) <= 5e-6 + 1e-6 * abs(float(archived[key])), (tag, row)
    if audit_tie:
        assert tie is not None and tie['shape'] == [16, 256, 4]
        assert tie['replay_logged_factual_private'] == tie['eligible_private']
        check_tie(tie)
    check_sample_classes(trace, representatives, measurements)
    if 'ffn_velocity' in cfg:
        baseline = measurements[1]['matrix_attention_flops']
        for step, measurement in measurements.items():
            saved = trace[step - 1]
            slots = int(saved['e66_sampled']) if int(saved['e66_enabled']) else 0
            extra = measurement['matrix_attention_flops'] - baseline
            assert extra == velocity_matrix_flops(slots, arch), (tag, step, extra, slots)
            measurement['e66_teacher_matrix_flops'] = extra

    del optimizer, adapters
    retention.load_checkpoint(arm, model, 'mix', mix, progress)
    model_hash = engine.fingerprint(model)
    x = trainer.ids(train[:cfg['batch'], :-1], device)
    with trainer.evaluating(model):
        logits, deploy = profile_call(lambda: trainer.predict(model, x))
    assert logits.shape == (*x.shape, base.vocab) and torch.isfinite(logits).all()
    assert engine.fingerprint(model) == model_hash
    deploy = operator_summary(deploy)
    assert deploy['matrix_attention_flops'] > 0
    summary = dict(run=tag, mode=cfg['mode'], length=x.shape[1], batch=x.shape[0], **budget,
                   mix_model_fingerprint=model_hash, deployment_flops_per_batch=deploy['matrix_attention_flops'],
                   deployment_flops_per_position=deploy['matrix_attention_flops'] / x.numel(),
                   replay_through=replay_through, profiled_updates=len(measurements))
    details = dict(summary=summary, config=cfg, deployment=deploy, actual_group_rates=lr,
                   updates={str(step): measurements[step] for step in sorted(measurements)})
    if cfg.keys() & SEALED_REVIEW:
        details['replayed_steps'] = replayed_steps
    if 'detail_write' in cfg:
        details['detail_write'] = detail_settings
    if 'q_fallback' in cfg:
        deploy.update(trainer.e93_fallback.matrix_flops(x.numel(), base.dim, False))
    return summary, details, list(budget_rows(tag, trace, representatives, measurements, cfg=cfg, dim=arch['dim']))


def run(tag, tags, audit_tie=None):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    assert audit_tie is None or audit_tie == TIE_TAG
    names = [*tags, audit_tie] if audit_tie is not None and audit_tie not in tags else tags
    assert tag not in names
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    corpus = report.requested_corpus(u, names)
    assets = (corpus, sae.ORIGINAL_CORPUS, *report.requested_parents(u, names), *(f'analysis/{name}' for name in names))
    flags = [flag for asset in assets for flag in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e4_profile.py'), script.with_name('v06_cost.py'),
             Path(report.__file__).resolve(), Path(retention.__file__).resolve())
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
    environment = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                       parameters='float32', autocast='bfloat16', tf32=False, deterministic=True,
                       cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'environment.json', environment)
    checked, sources, profiles = {}, {}, {}
    summaries, steps, phases = [], [], []
    for name in names:
        arm = report.open_arm(u, name)
        assert trainer.corpus_path(arm['cfg']) == corpus
        sealed = u.read(arm['root'] / 'manifest.json')
        assert u.sha(arm['root'] / 'environment.json') == sealed['files']['environment.json']
        verify_environment(u.read(arm['root'] / 'environment.json'), environment)
        arch = report.verify_inputs(u, arm, checked)
        _, train, groups, _, _, _ = report.shared_data(u, arm)
        cumulative, audited, _ = report.trace_audit(arm, arch, train, groups)
        report.audit_events(arm, audited)
        report.audit_journal(arm, cumulative)
        summary, details, rows = replay(u, engine, out, arm, arch, train, groups, cumulative, device,
                                        audit_tie=name == audit_tie)
        summaries.append(summary)
        steps.extend(rows)
        phases.extend(phase_rows(name, rows))
        profiles[name] = details
        path = arm['root'] / 'manifest.json'
        assert u.sha(path) == arm['manifest_sha256']
        assert u.sha(arm['root'] / 'mix.pt') == arm['finish']['checkpoints']['mix.pt']
        sources[name] = dict(path=str(path), sha256=arm['manifest_sha256'], references=arm['refs'],
                             stream=arm['stream'], mix_sha256=arm['finish']['checkpoints']['mix.pt'])
    if any('transfer_supervised' in row for row in steps):
        # A combined CSV has one header. Legacy rows have no transfer measurements.
        steps = [row if 'transfer_supervised' in row else dict(row, transfer_supervised=None, transfer_layer=None)
                 for row in steps]
    has_mass = any('mass_bootstrap' in row for row in steps)
    if has_mass:
        steps = [dict(mass_bootstrap=None, **row) if 'mass_bootstrap' not in row else row for row in steps]
    has_velocity = any('e66_enabled' in row for row in steps)
    if has_velocity:
        steps = [row if 'e66_enabled' in row else dict(row, e66_enabled=None, e66_sampled=None) for row in steps]
    credit_columns = ('e89_credit_matrix_flops', 'e89_base_matrix_attention_flops')
    if any(credit_columns[0] in row for row in steps):
        steps = [row if credit_columns[0] in row else dict(row, **dict.fromkeys(credit_columns)) for row in steps]
    fallback_columns = trainer.e93_fallback.FLOP_FIELDS
    if any(fallback_columns[0] in row for row in steps):
        steps = [row if fallback_columns[0] in row else dict(row, **dict.fromkeys(fallback_columns)) for row in steps]
    detail_column = trainer.e94_detail.FLOP_FIELD
    if any(detail_column in row for row in steps):
        steps = [row if detail_column in row else dict(row, **{detail_column: None}) for row in steps]
    for name, rows in (('summary', summaries), ('steps', steps), ('phases', phases)):
        nr.write_csv(out / f'{name}.csv', rows)
    u.save(out / 'profiles.json', profiles)
    settings = dict(command=[sys.executable, *sys.argv], audit_tie=audit_tie,
                    scope='Executed registered ATen matrix products and fused attention estimates. Raw registered counts and excluded operators are stored separately. Pointwise work, optimizer elementwise arithmetic, memory traffic and unregistered kernels are outside the estimate.',
                    attention='Fused attention counts the registered dense rectangle including causal masking. Decomposed paths count executed matrix operators. Nominal active parameters describe routing, while native FFNs execute matrix products for all experts.',
                    sampling='Within each run, replay sequentially from the archived parent through the last sampled step. Count the first update in each observed probe layer and admitted/nonadmitted class, or the first update at each observed E7 supervision count including zero. Also sample each layer’s first supervised E7 update when observed. For E9 and E10 measure the first mix and review updates in separate classes. The E10 mix replay includes the native backward and the private gradient VJP. Audit additional no-probe samples and verify identical operator totals within class.',
                    deployment='Full sequence native BF16 on the first verified training input batch at mix weights, in evaluation mode with gradients disabled.',
                    timing='CSV update clocks are original sealed training times. Instrumented replay contributes only operator counts.',
                    tie='Factual first log_gate call at layer index 2. FP32 exp and choices on the replay device determine the audit. CPU exp is reported separately for comparison. The receipt contains positions, scores and replay errors without token content.')
    if any('ffn_split' in profile['config'] for profile in profiles.values()):
        settings['sampling'] += (' E86 replays only the first two updates and the first review update. '
                                 'Before review it restores model, optimizers and RNG from sealed mix.pt. '
                                 'E86 replay_through is the largest sampled step and replayed_steps lists the '
                                 'executed updates. Charge each phase its first measured matrix and attention cost. '
                                 'Mix includes classifier backward. Review skips predictor AdamW and plain '
                                 'skips the predictor forward.')
    if any('credit_path' in profile['config'] for profile in profiles.values()):
        settings['sampling'] += (' E89 replays the first mix and review updates, restoring sealed mix.pt before '
                                 'review. Each phase uses its measured matrix and attention cost minus the '
                                 'sampled E89 adjoint products. Add each row’s own analytic adjoint cost '
                                 'from its archived credit_count, e89_tail_width, model width and path.')
    if any('q_fallback' in profile['config'] for profile in profiles.values()):
        settings['sampling'] += (' E93 profiles the first mix update and restores sealed mix.pt for the first '
                                 'review update. The Q projection cost columns are included in the measured '
                                 'total. The forward and mix weight gradient each cost 2*width per input.')
    if any('query_basis' in profile['config'] for profile in profiles.values()):
        settings['sampling'] += (' E95 profiles the first mix update and restores sealed mix.pt for the first '
                                 'review update. Apply each measured matrix and attention cost to its phase. '
                                 'Coefficient arithmetic and sampled diagnostics add no matrix products. '
                                 'Scalar arithmetic, sorting, searches, and reductions are excluded.')
    if any('detail_write' in profile['config'] for profile in profiles.values()):
        settings['sampling'] += (' E94 profiles the first mix update and restores sealed mix.pt for the first '
                                 'review update. Its projection FLOPs are included in the measured matrix total. '
                                 'Elementwise updates, reductions, copies and CPU axis preparation are excluded.')
    if has_mass:
        settings['sampling'] += (' For E16 measure step one with free compensation and step two with the configured '
                                 'rule. Charge later updates the regular class and measure deployment with the configured rule.')
    if has_velocity:
        settings['sampling'] += (' E66 replays steps one and two. Warmup and review share the no-teacher matrix '
                                 'class. Later mix uses the teacher class whenever sampled positions are positive, '
                                 'including when there are no matched pairs or active layers. The observed matrix '
                                 'increment includes both expert products and the router product. Shadow AdamW and '
                                 'gradient rotation overhead are included in original timing.')
    u.save(out / 'settings.json', settings)
    nr.verify_upstream(u, checked, {})
    for item in sources.values():
        assert u.sha(Path(item['path'])) == item['sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_e4_profile', sources=sources, upstream=checked, code=code,
                     access_sha256=access, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--audit-tie')
    args = parser.parse_args(argv)
    return run(args.out, args.runs, args.audit_tie)


if __name__ == '__main__':
    main()
