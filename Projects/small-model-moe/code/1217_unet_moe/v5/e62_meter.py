"""Count the first training microbatch from each sealed E62 branch without updating it."""
import argparse
from collections import Counter
import gc
from hashlib import sha256
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode


RULES = ('standard', 'rec_match_half', 'soft_detach')
START, STOP, START_TOKENS = 1908, 1932, 500_000_000
MICRO, ROWS, SPAN = 8, 128, 2048
FULL_BATCH = ROWS * SPAN
E62_MODULES = ('e62_core', 'e62_model', 'e62_run')
FROZEN_MODULES = (*E62_MODULES, 'e1_model', 'e40_recall', 'e53_match', 'per_layer', 'pyramid',
                  'moe_baseline.model', 'moe_baseline.train', 'moe_baseline.data_stream',
                  'moe_baseline.token_policy', 'dense_sae.data')
MATRIX = {'mm', 'bmm', 'addmm', 'baddbmm', 'matmul', '_scaled_mm'}


class OperatorCalls(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls[str(func)] += 1
        return func(*args, **(kwargs or {}))


def operator_summary(by_operator):
    matrix_attention, excluded = {}, {}
    for op, count in by_operator.items():
        name = op.removeprefix('aten.').split('.')[0]
        included = (name in MATRIX or 'scaled_dot_product' in name or
                    name.startswith(('_flash_attention', '_efficient_attention')))
        (matrix_attention if included else excluded)[op] = count
    return dict(flops=sum(by_operator.values()), by_operator=by_operator,
                matrix_attention_flops=sum(matrix_attention.values()),
                matrix_attention_by_operator=matrix_attention, excluded_by_operator=excluded)


def profile_call(call):
    counter = FlopCounterMode(display=False)
    calls = OperatorCalls()
    with patch.object(F, 'scaled_dot_product_attention', wraps=F.scaled_dot_product_attention) as sdpa:
        with calls, counter:
            result = call()
        read_count = sdpa.call_count
    by_op = {str(op): int(count) for op, count in counter.get_flop_counts()['Global'].items()}
    return result, dict(**operator_summary(by_op), aten_calls_by_operator=dict(calls.calls),
                        aten_calls=sum(calls.calls.values()), logical_sdpa_calls=read_count)


def profile_micro(model, x, y, global_count, *, bf16):
    """Profile aligned target CE and its actual globally normalized backward."""
    valid = int(y.ne(-100).sum())
    assert 0 < valid <= global_count

    def forward():
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
            result = model(input_ids=x, target_ids=y)
            return result.lm_loss_sum, result.lm_tokens

    (loss_sum, counted), fwd = profile_call(forward)
    assert int(counted) == valid
    nll_sum = float(loss_sum.detach())
    assert math.isfinite(nll_sum)
    # The division is scalar accounting. The backward counter sees all recomputation.
    loss = loss_sum / global_count
    _, bwd = profile_call(loss.backward)
    return dict(valid_targets=valid, global_loss_denominator=global_count,
                lm_loss_sum=nll_sum, lm_nll=nll_sum / valid, backward_loss=float(loss.detach()),
                forward=fwd, backward=bwd)


def check_tags(tag, tags):
    assert len(tags) == len(RULES) and len(set((tag, *tags))) == len(tags) + 1
    assert all(name.isidentifier() for name in (tag, *tags))


def check_arms(arms, contract_diff):
    assert tuple(arm['contract']['rule'] for arm in arms) == RULES
    base = arms[0]
    for arm in arms[1:]:
        assert not contract_diff(base['contract'], arm['contract']), arm['tag']
        assert arm['config']['evaluate_steps'] == base['config']['evaluate_steps']
        for key in ('global_sample_ids', 'global_sample_id_sha256', 'global_sample_mask_sha256', 'lm_loss'):
            assert arm['rows'][0][key] == base['rows'][0][key], (arm['tag'], key)


def check_batch(batch, row, *, micro, rows, span):
    assert batch.ids == row['global_sample_ids']
    assert batch.mask_sha256 == row['global_sample_mask_sha256']
    assert batch.ids_sha256 == row['global_sample_id_sha256']
    assert batch.count == row['effective_tokens_per_update'] == rows * span
    assert len(batch.micros) == rows // micro
    x, y = batch.micros[0]
    assert x.device.type == y.device.type == 'cpu'
    assert x.shape == y.shape == (micro, span)
    assert int(y.ne(-100).sum()) == micro * span
    return x, y


def load_arm(u, root, history, reference, inputs, compare, kernel):
    manifest_path = root / 'manifest.json'
    digest = u.sha(manifest_path)
    manifest = u.read(manifest_path)
    files = manifest['files']
    consumed = {name: files[name] for name in ('config.json', 'contract.json', 'complete.json', 'metrics.jsonl')}
    u.check_files(root, consumed)
    config, receipt, complete = (u.read(root / name) for name in ('config.json', 'contract.json', 'complete.json'))
    contract = receipt['contract']
    assert manifest['kind'] == 'v5_e62_run' and complete == {k: v for k, v in manifest.items() if k != 'files'}
    assert receipt['sha256'] == compare.json_digest(contract) == config['contract_sha256'] == complete['contract_sha256']
    assert config['tag'] == root.name and complete['resume'] is config['resume'] is None
    assert complete['tensorboard_verified'] is True
    for meta in (contract, config, complete):
        assert (meta['start_step'], meta['start_tokens']) == (START, START_TOKENS)
    assert config['stop_step'] == complete['step'] == STOP
    assert config['evaluate_steps'] == complete['evaluated_steps']
    compare.check_schedule(START, STOP, config['evaluate_steps'])
    assert contract['original_contract'] == reference['contract_sha256']
    assert contract['inputs'] == inputs
    batch = contract['batch']
    assert (batch['micro'], batch['rows'], batch['span'], batch['full_valid_targets']) == (MICRO, ROWS, SPAN, FULL_BATCH)
    assert batch['gradient_checkpointing'] is True
    assert contract['precision'] == dict(autocast='cuda:bfloat16', float32_matmul='highest', tf32=False,
                                          deterministic=True, cublas_workspace=':4096:8')
    with (root / 'metrics.jsonl').open('rb') as handle:
        first_line = handle.readline()
        rows = [json.loads(line) for line in (first_line, *handle)]
    costs = compare.update_coordinates(rows, history, START, START_TOKENS, STOP, FULL_BATCH, kernel.LAST_STEP)
    assert costs[STOP][0] == complete['tokens']
    model = reference['config']['model']
    compare.check_training(rows, contract, model['num_hidden_layers'], model['num_experts'], model['num_experts_per_tok'])
    assert u.sha(manifest_path) == digest
    return dict(tag=root.name, root=root, manifest=manifest, manifest_sha256=digest, contract=contract,
                contract_sha256=receipt['sha256'], config=config, rows=rows,
                metrics_sha256=consumed['metrics.jsonl'], first_metrics_sha256=sha256(first_line).hexdigest(),
                original_update_seconds=costs[STOP][1], training_targets=costs[STOP][0] - START_TOKENS)


def verify_sources(u, arms, modules, current):
    paths = {name: Path(module.__file__).resolve() for name, module in modules.items()}
    digests = {name: u.sha(path) for name, path in paths.items()}
    for name in E62_MODULES:
        assert u.sha(current / f'{name}.py') == digests[name], name
    for arm in arms:
        code = arm['contract']['code']
        selected = {}
        for name, path in paths.items():
            if '.' in name:
                entry = f"vendor/{name.replace('.', '/')}.py"
            else:
                entry, = (entry for entry in code if Path(entry).name == path.name)
            assert code[entry] == digests[name] == arm['manifest']['files'][f'src/{entry}'], (arm['tag'], name)
            selected[f'src/{entry}'] = digests[name]
        u.check_files(arm['root'], selected)
    return paths, digests


def measure_arm(arm, kernel, model_api, reference, history, state_path, device, digest_arrays):
    contract = arm['contract']
    rule, batch_cfg = contract['rule'], contract['batch']
    core = kernel.open_core(reference, state_path, history, rule=rule, contract_sha256=arm['contract_sha256'],
                            device=device, micro=MICRO, ce_chunk_tokens=batch_cfg['ce_chunk_tokens'])
    assert (core.step, core.tokens) == (START, START_TOKENS)
    batch = core.replay.take(core.step, core.tokens)
    x, y = check_batch(batch, arm['rows'][0], micro=MICRO, rows=ROWS, span=SPAN)
    coordinates = dict(lane=0, sample_ids=batch.ids[0][:MICRO],
                       sample_mask_sha256=digest_arrays(y.ne(-100).numpy()),
                       inputs_targets_sha256=digest_arrays(x.numpy(), y.numpy()))
    model, count = core.model, batch.count
    del core, batch
    model.train()
    assert (len(model.gates) == len(model.blocks)) if rule != 'standard' else not model.gates
    assert all(not p.detach().count_nonzero() for p in model.gates.parameters())
    model.begin_load_step()
    profile = profile_micro(model, x.to(device), y.to(device), count, bf16=True)
    params = list(model.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert all(any(p.grad.count_nonzero() for p in gate.parameters()) for gate in model.gates)
    for block in model.blocks:
        moe = block.moe
        assert int(moe._tokens) == profile['valid_targets']
        assert int(moe._counts.sum()) == model.config.num_experts_per_tok * profile['valid_targets']
        assert int(moe.load_bias_updates) == START and torch.equal(moe.load_bias, moe._step_bias)
    parameter_budget = model_api.parameter_budget(model)
    assert parameter_budget['base'] == reference['parameters']['total'] == 507_988_992
    profile.update(coordinates=coordinates, parameters=parameter_budget,
                   static_forward_matrix_macs=model_api.matrix_mac_budget(model, SPAN))
    return profile


def check_micro_match(reference, actual, tag):
    for key in ('coordinates', 'valid_targets', 'global_loss_denominator', 'lm_loss_sum', 'lm_nll', 'backward_loss'):
        assert actual[key] == reference[key], (tag, key, actual[key], reference[key])


def cost_row(arm, profile, baseline):
    fwd, bwd = (profile[phase]['matrix_attention_flops'] for phase in ('forward', 'backward'))
    base_fwd, base_bwd = (baseline[phase]['matrix_attention_flops'] for phase in ('forward', 'backward'))
    n = profile['valid_targets']
    total = fwd + bwd
    targets = arm['training_targets']
    return dict(run=arm['tag'], rule=arm['contract']['rule'], weights_at_step=START, batch_step=START + 1,
                training_targets=targets, original_update_seconds=arm['original_update_seconds'],
                micro_targets=n, global_loss_denominator=profile['global_loss_denominator'], micro_nll=profile['lm_nll'],
                parameters_total=profile['parameters']['total'], nominal_active_parameters=profile['parameters']['nominal_active'],
                micro_forward_matrix_attention_flops=fwd, micro_backward_matrix_attention_flops=bwd,
                micro_total_matrix_attention_flops=total, forward_to_standard=fwd / base_fwd,
                backward_to_forward=bwd / fwd, train_to_standard=total / (base_fwd + base_bwd),
                forward_flops_per_target=fwd / n, backward_flops_per_target=bwd / n,
                train_flops_per_target=total / n, estimated_training_matrix_attention_flops=total * targets / n)


def run(tag, tags, milestone):
    check_tags(tag, tags)
    import universal as u
    import e62_compare as compare

    modules = {name: importlib.import_module(name) for name in FROZEN_MODULES}
    kernel, model_api, runner = (modules[name] for name in E62_MODULES)
    assert (kernel.START_STEP, kernel.START_TOKENS, kernel.SPAN, kernel.GLOBAL_BATCH) == (START, START_TOKENS, SPAN, FULL_BATCH)
    analysis = u.ROOT / 'analysis'
    out = analysis / tag
    out.mkdir(exist_ok=False)
    base = u.ROOT / 'inputs' / 'a0'
    a0_path, milestone_path = base / 'manifest.json', milestone / 'manifest.json'
    a0_sha, milestone_sha = u.sha(a0_path), u.sha(milestone_path)
    a0, origin = u.read(a0_path), u.read(milestone_path)
    assert a0['id'] == runner.ASSETS[0] and origin['complete'] is True
    assert (origin['optimizer_step'], origin['tokens_seen']) == (START, START_TOKENS)
    state_path = milestone / 'state.pt'
    state_sha = {row['path']: row['sha256'] for row in origin['files']}['state.pt']
    assert state_sha == runner.MILESTONE_SHA
    u.check_files(milestone, {'state.pt': state_sha})
    u.check_files(base, {key: a0['files'][key] for key in ('reference.json', 'batches.json')})
    reference, history = (u.read(base / name) for name in ('reference.json', 'batches.json'))
    inputs = dict(a0_manifest_sha256=a0_sha, milestone_manifest_sha256=milestone_sha,
                  milestone_state_sha256=state_sha, files=a0['files'], asset_ids=list(runner.ASSETS))
    arms = [load_arm(u, analysis / name, history, reference, inputs, compare, kernel) for name in tags]
    check_arms(arms, compare.contract_diff)
    script = Path(__file__).resolve()
    paths, digests = verify_sources(u, arms, modules, script.parent)
    src = out / 'src'
    src.mkdir()
    paths.update(e62_meter=script, test_e62_meter=script.with_name('test_e62_meter.py'),
                 e62_compare=Path(compare.__file__).resolve(), universal=Path(u.__file__).resolve())
    code = {}
    for name, path in paths.items():
        dest = src / f'{name}.py'
        shutil.copyfile(path, dest)
        code[dest.name] = u.sha(path)
        if name in digests:
            assert code[dest.name] == digests[name]
    u.check_files(src, code)
    device = runner.configure_cuda()
    env = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
               cuda=torch.version.cuda, device=str(device), gpu=torch.cuda.get_device_name(device),
               cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    profiles, table = {}, []
    for arm in arms:
        profile = measure_arm(arm, kernel, model_api, reference, history, state_path, device, u.digest)
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        profiles[arm['tag']] = profile
        baseline = profiles[tags[0]]
        check_micro_match(baseline, profile, arm['tag'])
        table.append(cost_row(arm, profile, baseline))
    compare.write_csv(out / 'summary.csv', table)
    u.save(out / 'profiles.json', profiles)
    assert u.sha(a0_path) == a0_sha and u.sha(milestone_path) == milestone_sha
    for arm in arms:
        assert u.sha(arm['root'] / 'manifest.json') == arm['manifest_sha256']
    settings = dict(environment=env, code=code, a0_manifest=str(a0_path), inputs=inputs,
                    origin=dict(manifest=str(milestone_path), state=str(state_path), initial_identity=reference['initial_identity']),
                    arms={arm['tag']: dict(manifest=str(arm['root'] / 'manifest.json'),
                                          **{key: arm[key] for key in ('manifest_sha256', 'contract', 'contract_sha256',
                                                                    'metrics_sha256', 'first_metrics_sha256')},
                                          first_metrics=arm['rows'][0]) for arm in arms},
                    accounting='One factual BF16 forward with chunked CE and one globally normalized backward per arm. '
                               'Registered ATen FLOPs use two FLOPs per multiply-add. Backward includes actual layer '
                               'and CE recomputations. Fused SDPA uses the installed counter formulas, which can charge '
                               'the full attention rectangle. Logical SDPA and ATen calls are separate from FLOPs.',
                    exclusions='The matrix and attention sum excludes matching scans, indexing, embedding lookup, '
                               'elementwise operations, optimizer, data movement and scheduling. These can affect wall time.',
                    extrapolation='Multiply the first microbatch FLOPs per valid target by the original segment\'s '
                                  'logged valid targets. Later routing mix and kernel costs are unsampled. Original '
                                  'update seconds sum logged step_seconds, independent of this replay.',
                    updates_applied=0)
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e62_meter', settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('arms', nargs='+')
    parser.add_argument('--milestone', type=Path, required=True, help='Directory with the sealed 500M state.pt')
    args = parser.parse_args(argv)
    return run(args.tag, args.arms, args.milestone)


if __name__ == '__main__':
    main()
