"""Full-precision reference for real sparse L8 execution in the ten-loop model."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import observe
import policy


DOCS, BATCH, WARMUP = 512, 32, 2
P = observe.P
B_ACTIONS = policy.OPTIONS['B']
HISTORY_FAMILIES = ('H', 'HC', 'R')
COMMON_NAMES = ('shared_relative_norm', 'first_relative_norm', 'sum_relative_norm',
                'shared_first_cos', 'shared_residual_cos', 'first_residual_cos',
                'shared_change_cos', 'first_change_cos')
FFN_LINE = '            f, _ = self.ffn(xf, step_idx=t, shared_stage_idx=self.shared_stage_map[t])'
HEAD_LINE = '        logits = self.head(self.nf(x))'


def names_for(family, heads, dim, projection_width):
    names = policy.CHEAP + policy.EXTRA
    if family in HISTORY_FAMILIES:
        history = tuple(f'{stem}{i}' for stem in ('l7_s', 'l7_selected') for i in range(1, 5))
        history += ('ffn_input_cos', 'qangle')
        history += tuple(f'{stem}{i}' for stem in ('qangle_h', 'read_cosdiff_h', 'read_norm_ratio_h')
                         for i in range(1, heads + 1))
        history += ('attention_update_norm_ratio',)
        names += tuple(f'history.{name}' for name in history)
    if family == 'HC':
        names += tuple(f'common.{name}' for name in COMMON_NAMES)
    if family == 'X':
        names += tuple(f'hidden.{i}' for i in range(dim))
    if family == 'R':
        names += tuple(f'projection.{i}' for i in range(projection_width))
    return names


def fold_fit(archive, method, *, heads, dim, device):
    family = method.split('_', 1)[0]
    projection = archive['projection']
    prefix = method + '__'
    expected = names_for(family, heads, dim, projection.shape[1])
    np.testing.assert_array_equal(archive[prefix + 'names'], expected)
    coef = archive[prefix + 'coef'][:, B_ACTIONS]
    weight = coef / archive[prefix + 'scale'][:, None]
    bias = archive[prefix + 'intercept'][list(B_ACTIONS)] - archive[prefix + 'mean'] @ weight
    arrays = weight, bias, projection if family == 'R' else None
    return tuple(torch.as_tensor(value, device=device, dtype=torch.float32) if value is not None else None
                 for value in arrays)


def cheap_features(scores, biased, idx, weights, shared_gate):
    b = biased.gather(-1, idx)
    raw3 = weights[..., :3]
    w = raw3 / (raw3.sum(-1, keepdim=True) + 1.e-9)
    entropy = torch.special.entr(scores / scores.sum(-1, keepdim=True)).sum(-1)
    b12, b23, b34 = b[..., 0] - b[..., 1], b[..., 1] - b[..., 2], b[..., 2] - b[..., 3]
    extra = (w[..., 1].square(), w[..., 2].square(), b12, b23, weights[..., 1] - weights[..., 2],
             weights[..., 2] - weights[..., 3], b12.square(), b23.square(), b34.square())
    return torch.cat((weights, b, w, torch.stack((entropy, shared_gate, b34, *extra), dim=-1)), dim=-1)


def history_features(ffn, state, q, read, update, xf, idx):
    q7, read7, update7, xf7 = state['layer7']
    scores7 = state['gate7'].reshape(*xf.shape[:2], ffn.E).sigmoid()
    top7 = (scores7 + ffn.expert_bias).topk(3, dim=-1).indices
    included = (idx.unsqueeze(-1) == top7.unsqueeze(-2)).any(-1).float()
    angle = (1. - F.cosine_similarity(q7, q, dim=-1)).transpose(1, 2)
    read_angle = (1. - F.cosine_similarity(read7, read, dim=-1)).transpose(1, 2)
    read_ratio = (read.norm(dim=-1) / read7.norm(dim=-1)).transpose(1, 2)
    update_ratio = update.norm(dim=-1) / update7.norm(dim=-1)
    return torch.cat((scores7.gather(-1, idx), included, F.cosine_similarity(xf7, xf, dim=-1)[..., None],
                      angle.mean(-1, keepdim=True), angle, read_angle, read_ratio, update_ratio[..., None]), dim=-1)


def common_features(residual, xf, previous, shared, first):
    norm = residual.norm(dim=-1)
    change = xf - previous
    return torch.stack((shared.norm(dim=-1) / norm, first.norm(dim=-1) / norm,
                        (shared + first).norm(dim=-1) / norm,
                        F.cosine_similarity(shared, first, dim=-1), F.cosine_similarity(shared, residual, dim=-1),
                        F.cosine_similarity(first, residual, dim=-1), F.cosine_similarity(shared, change, dim=-1),
                        F.cosine_similarity(first, change, dim=-1)), dim=-1)


def forward_gate(ffn, family, fit, action_ids, xf, residual, q, read, update, state):
    """Dispatch only rank one and the selected second slot for each position."""
    module = ffn.module
    flat = xf.flatten(0, 1)
    scores = module.gates[8](flat).sigmoid().reshape(*xf.shape[:2], module.E)
    idx, biased = observe.ranked_candidates(scores, module.expert_bias)
    weights = scores.gather(-1, idx)
    first = None
    if family == 'simple':
        choice = weights[..., 1:].argmax(-1)
        shared, _ = observe.shared_output(ffn, xf)
    else:
        weight, bias, projection = fit
        shared, shared_gate = observe.shared_output(ffn, xf)
        features = [cheap_features(scores, biased, idx, weights, shared_gate)]
        if family in HISTORY_FAMILIES:
            features.append(history_features(module, state, q, read, update, xf, idx))
        if family == 'HC':
            first = observe.grouped_outputs(module, flat, idx[..., 0].reshape(-1)).reshape_as(xf)
            features.append(common_features(residual, xf, state['layer7'][3], shared, first))
        elif family == 'X':
            features.append(xf.half().float())
        elif family == 'R':
            features.append(xf.half().float() @ projection)
        choice = (torch.cat(features, dim=-1) @ weight + bias).argmin(-1)

    slots = choice.unsqueeze(-1) + 1
    second_ids = idx.gather(-1, slots)
    raw = torch.cat((weights[..., :1], weights.gather(-1, slots)), dim=-1)
    normalized = raw / (raw.sum(dim=-1, keepdim=True) + 1.e-9)
    if first is None:
        pair = torch.cat((idx[..., :1], second_ids), dim=-1)
        values = observe.grouped_outputs(module, flat.repeat_interleave(2, dim=0), pair.reshape(-1))
        first, second = values.reshape(*xf.shape[:2], 2, xf.size(-1)).unbind(-2)
    else:
        second = observe.grouped_outputs(module, flat, second_ids.reshape(-1)).reshape_as(xf)
    routed = first * normalized[..., :1] + second * normalized[..., 1:]
    return routed + shared, action_ids[choice]


def build_forward(source, probe_forward, router, history):
    tree = ast.parse(source)
    node, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    body = ast.get_source_segment(source, node)
    assert body.splitlines().count(FFN_LINE) == body.splitlines().count(HEAD_LINE) == 1
    native = FFN_LINE.replace('f, _ =', 'f =')
    ffn = native
    if router is not None:
        ffn = ('            if t == 8:\n'
               '                f = sparse_router(self, xf, x, q, y, a)\n'
               '            else:\n' + '    ' + native)
    if history:
        ffn = ('            if t == 7:\n'
               '                sparse_router.state[\'layer7\'] = (q, y, a, xf)\n' + ffn)
    body = '\n'.join(ffn if line == FFN_LINE else
                     '        return self.head(self.nf(x[:, 128:]))' if line == HEAD_LINE else line
                     for line in body.splitlines())
    env = dict(probe_forward.__globals__, sparse_router=router)
    exec(compile(body, '<sparse v7 forward>', 'exec'), env)
    return env['forward']


class Arm:
    def __init__(self, name, source, reference, fit, device):
        self.name = name
        self.family = name.split('_', 1)[0]
        self.fit = fit
        self.history = self.family in HISTORY_FAMILIES
        self.state = {}
        self.action = None
        self.action_ids = (torch.tensor(B_ACTIONS, device=device)
                           if name not in ('native3', 'fixed2') else None)
        self.forward = build_forward(source, reference, None if name == 'native3' else self, self.history)

    def __call__(self, net, xf, residual, q, read, update):
        stage = net.shared_stage_map[8]
        if self.name == 'fixed2':
            with patch.object(net.ffn, 'k', 2):
                return net.ffn(xf, step_idx=8, shared_stage_idx=stage)
        ffn = observe.L8Experts(net.ffn, stage)
        contribution, self.action = forward_gate(ffn, self.family, self.fit, self.action_ids,
                                                 xf, residual, q, read, update, self.state)
        return contribution

    def run(self, net, x):
        if not self.history:
            return self.forward(net, x)

        def capture(_module, _args, output):
            self.state['gate7'] = output

        try:
            with net.ffn.gates[7].register_forward_hook(capture):
                return self.forward(net, x)
        finally:
            self.state.clear()

    def take_actions(self, shape):
        if self.name in ('native3', 'fixed2'):
            return np.full(shape, int(self.name == 'fixed2'), dtype=np.int8)
        action = self.action[:, P:].cpu().numpy().astype(np.int8)
        self.action = None
        return action


def benchmark(net, arms, ids):
    device = net.ffn.expert_bias.device
    records = {arm.name: dict(actions=[], nll=[], batch_ms=[], batch_peak_bytes=[]) for arm in arms}
    for arm in arms:
        for _ in range(WARMUP):
            arm.run(net, ids[:BATCH, :-1])
            arm.action = None
    torch.cuda.synchronize(device)
    order = []
    for i, rows in enumerate(ids.split(BATCH)):
        offset = i % len(arms)
        rotated = arms[offset:] + arms[:offset]
        order.append([arm.name for arm in rotated])
        x = rows[:, :-1]
        for arm in rotated:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            logits = arm.run(net, x)
            torch.cuda.synchronize(device)
            ms = 1000. * (perf_counter() - started)
            peak = torch.cuda.max_memory_allocated(device)

            gold = rows[:, P + 1:]
            nll = -logits.log_softmax(-1, dtype=torch.float32).gather(-1, gold.unsqueeze(-1)).squeeze(-1)
            record = records[arm.name]
            record['actions'].append(arm.take_actions(tuple(gold.shape)))
            record['nll'].append(nll.cpu().numpy())
            record['batch_ms'].append(ms)
            record['batch_peak_bytes'].append(peak)
            del logits
            print(f'batch={i} arm={arm.name} ms={ms:.3f} gpu_peak_bytes={peak}', flush=True)
    return records, order


def save_and_audit(args, rows, records, order, chosen, buffers_exact):
    arrays = dict(ids=rows, batch_order=np.asarray(order), action_names=np.asarray(observe.ACTIONS))
    means = {}
    for name, record in records.items():
        for key in ('actions', 'nll'):
            arrays[f'{name}__{key}'] = np.concatenate(record[key])
        for key in ('batch_ms', 'batch_peak_bytes'):
            arrays[f'{name}__{key}'] = np.asarray(record[key])
        mean_ms = float(np.mean(record['batch_ms']))
        means[name] = dict(mean_ms=mean_ms, mean_nll=float(arrays[f'{name}__nll'].mean(dtype=np.float64)),
                           input_tokens_per_second=1000. * BATCH * (observe.WIDTH - 1) / mean_ms,
                           targets_per_second=1000. * BATCH * observe.POSITIONS / mean_ms,
                           peak_bytes=max(record['batch_peak_bytes']))
    policy.save_npz(args.out / 'execution.npz', arrays)
    with np.load(args.teacher, allow_pickle=False) as teacher, \
            np.load(args.fit / 'long_actions.npz', allow_pickle=False) as offline:
        np.testing.assert_array_equal(rows, teacher['ids'])
        np.testing.assert_array_equal(rows, offline['ids'])
        np.testing.assert_array_equal(teacher['actions'], observe.ACTIONS)
        np.testing.assert_array_equal(offline['actions'], observe.ACTIONS)
        nll = teacher['nll']
        for name, stat in means.items():
            actual = arrays[f'{name}__actions']
            expected = (0 if name == 'native3' else 1 if name == 'fixed2' else offline[f'B_{name}'])
            actual_loss = arrays[f'{name}__nll']
            stat['action_agreement'] = float((actual == expected).mean())
            stat['teacher_nll_mae'] = float(np.abs(actual_loss - policy.replay(nll, actual)).mean())
    policy.save_json(args.out / 'receipt.json', dict(case=args.case, choice=chosen, arms=means,
                     buffers_exact=buffers_exact, batch=BATCH, warmups_per_arm=WARMUP,
                     timing_scope='FP32 reference: ten loops and vocabulary projection at the last 16 positions'))
    assert buffers_exact, 'Expert bias, EMA, evaluation mode or TopK changed'
    for name, stat in means.items():
        assert stat['action_agreement'] >= .999, (name, stat)
        assert stat['teacher_nll_mae'] < .001, (name, stat)


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('base', 'full30'))
    for name in ('root', 'panel', 'fit', 'out', 'teacher'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.fit / 'selection.json').open(encoding='utf-8') as stream:
        choice = json.load(stream)['choices']['B']
    chosen = {role: 'fixed2' if choice[role] == 'native' else choice[role] for role in ('candidate', 'strong')}
    names = tuple(dict.fromkeys(('native3', 'fixed2', chosen['candidate'], chosen['strong'])))
    rows = np.load(args.panel / 'long_384.npy', mmap_mode='r', allow_pickle=False)[:DOCS, :observe.WIDTH]
    assert rows.shape == (DOCS, observe.WIDTH) and rows.dtype.kind in 'iu'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(observe.SEED)
    with patch.object(sys, 'argv', [sys.argv[0], str(args.out)]):
        import probe
    probe.R = args.root
    assert probe.P == P
    net, reference = probe.load(args.case)
    net.float().eval()
    assert net.stride == 1 and net.n_loops == 10 and net.ffn.k == 3
    assert not (net.aux_ntp or net.rank or net.order or net.narrow or {8, 9} & net.ref_set)
    source = (args.root / '1220_pair/d384/src/v7_arch.py').read_text(encoding='utf-8')
    bias, ema = net.ffn.expert_bias.clone(), net.ffn.usage_ema.clone()
    device = bias.device
    with np.load(args.fit / 'fit.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['actions'], observe.EXPERT_ACTIONS)
        arms = tuple(Arm(name, source, reference,
                         None if name in ('native3', 'fixed2', 'simple') else
                         fold_fit(archive, name, heads=net.h, dim=net.d, device=device), device) for name in names)
    ids = torch.tensor(rows, dtype=torch.long, device=device)
    with torch.autocast('cuda', enabled=False):
        records, order = benchmark(net, arms, ids)
    exact = (torch.equal(net.ffn.expert_bias, bias) and torch.equal(net.ffn.usage_ema, ema)
             and all(not module.training for module in net.modules()) and net.ffn.k == 3)
    save_and_audit(args, rows, records, order, chosen, exact)


if __name__ == '__main__':
    main()
