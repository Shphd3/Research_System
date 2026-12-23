"""Collect frozen Loop L8 expert-action teachers after the final KV write."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from model import causal_mask, native_sdpa, unit_rms


P = 128
POSITIONS = 16
WIDTH = P + POSITIONS + 1
HEAD_CHUNK = 512
SEED = 122121
SPLITS = {'train': 3072, 'select': 256, 'long': 512}
ACTIONS = ('123', '12', '1', '13', '14', '124', 'reuse')
EXPERT_ACTIONS = ACTIONS[:-1]


class L8Experts(NamedTuple):
    module: torch.nn.Module
    shared_stage: int


def action_masks(device):
    return torch.tensor([[str(rank) in action for rank in range(1, 5)]
                         for action in EXPERT_ACTIONS], device=device, dtype=torch.bool)


def ranked_candidates(scores, bias):
    biased = scores + bias
    top3 = biased.topk(3, dim=-1).indices
    fourth = biased.scatter(-1, top3, -torch.inf).argmax(dim=-1, keepdim=True)
    return torch.cat((top3, fourth), dim=-1), biased


def subset_weights(weights, mask):
    chosen = weights.masked_fill(~mask, 0.)
    return chosen / (chosen.sum(dim=-1, keepdim=True) + 1.e-9)


def grouped_outputs(ffn, rows, experts):
    """Dispatch each requested token-expert pair and restore the request order."""
    order = experts.argsort()
    sorted_rows = rows.index_select(0, order)
    counts = torch.bincount(experts, minlength=ffn.E).tolist()
    offset = 0
    pieces = []
    for expert, count in enumerate(counts):
        if count:
            end = offset + count
            block = sorted_rows[offset:end]
            pieces.append((F.silu(block @ ffn.w1[expert]) * (block @ ffn.w3[expert])) @ ffn.w2[expert])
            offset = end
    return torch.cat(pieces).index_select(0, order.argsort())


def shared_output(ffn, xf):
    module, stage = ffn
    flat = xf.flatten(0, 1)
    gate = module.sh_gate[8](flat).sigmoid()
    hidden = F.silu(module.sh_w1_list[stage](flat)) * module.sh_w3_list[stage](flat)
    shared = module.sh_w2_list[stage](hidden) * gate
    return shared.view_as(xf), gate.reshape(*xf.shape[:2])


def candidate_outputs(ffn, xf, idx):
    rows = xf.flatten(0, 1).repeat_interleave(idx.size(-1), dim=0)
    outputs = grouped_outputs(ffn, rows, idx.flatten())
    return outputs.reshape(*idx.shape, xf.size(-1))


def apply_subset(ffn, xf, idx, weights, mask):
    """Use the bound L8 shared stage and dispatch only the selected routed pairs.

    Weights are raw router sigmoids. The Boolean mask is broadcastable to idx.
    """
    flat = xf.flatten(0, 1)
    active = mask.expand_as(idx)
    tokens, slots = active.flatten(0, 1).nonzero(as_tuple=True)
    experts = idx.flatten(0, 1)[tokens, slots]
    normalized = subset_weights(weights, active).flatten(0, 1)[tokens, slots]
    selected = grouped_outputs(ffn.module, flat.index_select(0, tokens), experts)
    routed = torch.zeros_like(flat).index_add_(0, tokens, selected * normalized[:, None])
    shared, _ = shared_output(ffn, xf)
    return routed.view_as(xf) + shared


def capture_native(net, forward, x):
    """Capture pre-FFN L7 state and native Qs during one original forward."""
    captured = {}
    project = net._proj_q
    loop = None

    def query(xn, cos, sin, wq, t, block):
        nonlocal loop
        loop = t
        q = project(xn, cos, sin, wq, t, block)
        if t in (7, 8):
            captured[t] = q[:, :, P:]
        return q

    def ffn_input(_module, args):
        if loop == 7:
            captured['xf7'] = args[0][:, P:]

    def gate_scores(_module, _args, out):
        captured['scores7'] = out.reshape(*x.shape, out.size(-1))[:, P:].sigmoid()

    def attention_update(_module, _args, out):
        if loop == 7:
            captured['update7'] = out[:, P:]

    wo7 = net.body_wo[net.body_layer_map[6]]
    with (patch.object(net, '_proj_q', query),
          net.ffn.register_forward_pre_hook(ffn_input),
          net.ffn.gates[7].register_forward_hook(gate_scores),
          wo7.register_forward_hook(attention_update)):
        snapshot = forward(net, x)
    return snapshot, captured


def attention_input(net, h, sources, t):
    mix = net.tok_mixer_attn(t, sources)
    return net.n1[t](h + net.tokmix_alpha_attn[t] * mix)


def ffn_input_from_read(net, h, sources, t, xn, read):
    block = net.body_layer_map[t - 1]
    gate = net.q_gates[t - 1](xn).sigmoid().transpose(1, 2).unsqueeze(-1)
    raw, source = read.chunk(2, dim=-1)
    raw = (gate * net.yn_raw(raw)).transpose(1, 2).flatten(2)
    source = ((1. - gate) * net.yn_src(source)).transpose(1, 2).flatten(2)
    update = net.body_wo[block](source * net.og_body[block](xn) + raw * net.raw_scale[t - 1])
    residual = h + update
    mix = net.tok_mixer_ffn(t, sources)
    xf = net.n2[t](residual + net.tokmix_alpha_ffn[t] * mix)
    return residual, xf, update


def reuse_l8(net, h, sources, xn, r7):
    residual, xf, _ = ffn_input_from_read(net, h, sources, 8, xn, r7)
    return residual + net.ffn(xf, 8, net.shared_stage_map[8])


def l9(net, h, sources, k, v, mask, length):
    sources = [*sources, unit_rms(h)]
    t = 9
    block = net.body_layer_map[t - 1]
    xn = attention_input(net, h, sources, t)
    q = net._proj_q(xn, net.cos[:, :, P:length], net.sin[:, :, P:length], net.body_wq[block], t, block)
    read = native_sdpa(q, k, v, mask)
    residual, xf, _ = ffn_input_from_read(net, h, sources, t, xn, read)
    return residual + net.ffn(xf, t, net.shared_stage_map[t])


def score_states(net, reference, states, labels):
    """Project at most HEAD_CHUNK positions at once, including the reference."""
    shape = labels.shape
    targets = labels.reshape(-1, 1)
    states = tuple(state.flatten(0, 1) for state in states)
    nll, kl, ref_nll = [], [], []
    for start in range(0, len(targets), HEAD_CHUNK):
        end = start + HEAD_CHUNK
        gold = targets[start:end]
        native = net.head(net.nf(reference.flatten(0, 1)[start:end])).log_softmax(-1, dtype=torch.float32)
        ref_nll.append(-native.gather(-1, gold).squeeze(-1))
        prob = native.exp()
        losses, divergences = [], []
        for state in states:
            action = net.head(net.nf(state[start:end])).log_softmax(-1, dtype=torch.float32)
            losses.append(-action.gather(-1, gold).squeeze(-1))
            divergences.append(action.neg_().add_(native).mul_(prob).sum(-1))
        nll.append(torch.stack(losses, dim=-1))
        kl.append(torch.stack(divergences, dim=-1))
    return (torch.cat(nll).reshape(*shape, len(states)), torch.cat(kl).reshape(*shape, len(states)),
            torch.cat(ref_nll).reshape(shape))


def rank_columns(prefix, values):
    return {f'{prefix}{i}': col for i, col in enumerate(values.unbind(-1), 1)}


def features(net, captured, r7, r8, update8, residual, xf, idx, scores, biased, weights, shared, gate, first):
    raw_top = scores.topk(4, dim=-1)
    biased_top = biased.gather(-1, idx)
    choice = subset_weights(weights[..., :3], torch.ones_like(weights[..., :3], dtype=torch.bool))
    prob = scores / scores.sum(dim=-1, keepdim=True)
    cheap = {**rank_columns('s', weights), **rank_columns('b', biased_top),
             **rank_columns('raw_top_s', raw_top.values), **rank_columns('raw_top_id', raw_top.indices.float()),
             **rank_columns('w', choice), 'margin_b34': biased_top[..., 2] - biased_top[..., 3],
             'entropy': torch.special.entr(prob).sum(-1), 'shared_gate': gate}

    scores7 = captured['scores7']
    top7 = (scores7 + net.ffn.expert_bias).topk(3, dim=-1).indices
    selected7 = (idx.unsqueeze(-1) == top7.unsqueeze(-2)).any(-1).float()
    xf7 = captured['xf7']
    qangle = (1. - F.cosine_similarity(captured[7], captured[8], dim=-1)).transpose(1, 2)
    read_angle = (1. - F.cosine_similarity(r7, r8, dim=-1)).transpose(1, 2)
    read_ratio = (r8.norm(dim=-1) / r7.norm(dim=-1)).transpose(1, 2)
    history = {**rank_columns('l7_s', scores7.gather(-1, idx)), **rank_columns('l7_selected', selected7),
               'ffn_input_cos': F.cosine_similarity(xf7, xf, dim=-1),
               'qangle': qangle.mean(-1), **rank_columns('qangle_h', qangle),
               **rank_columns('read_cosdiff_h', read_angle), **rank_columns('read_norm_ratio_h', read_ratio),
               'attention_update_norm_ratio': update8.norm(dim=-1) / captured['update7'].norm(dim=-1)}

    norm = residual.norm(dim=-1)
    change = xf - xf7
    common = {'shared_relative_norm': shared.norm(dim=-1) / norm,
              'first_relative_norm': first.norm(dim=-1) / norm,
              'sum_relative_norm': (shared + first).norm(dim=-1) / norm,
              'shared_first_cos': F.cosine_similarity(shared, first, dim=-1),
              'shared_residual_cos': F.cosine_similarity(shared, residual, dim=-1),
              'first_residual_cos': F.cosine_similarity(first, residual, dim=-1),
              'shared_change_cos': F.cosine_similarity(shared, change, dim=-1),
              'first_change_cos': F.cosine_similarity(first, change, dim=-1)}
    return dict(cheap=cheap, history=history, common=common)


def observe_batch(net, forward, rows, verify):
    x = rows[:, :-1]
    labels = rows[:, P + 1:]
    (z, sources, k, v, r7, r8, _ref8, ref9), captured = capture_native(net, forward, x)
    xn = attention_input(net, z, sources, 8)
    residual, xf, update = ffn_input_from_read(net, z, sources, 8, xn, r8)
    ffn = L8Experts(net.ffn, net.shared_stage_map[8])
    scores = net.ffn.gates[8](xf.flatten(0, 1)).sigmoid().view(*xf.shape[:2], net.ffn.E)
    idx, biased = ranked_candidates(scores, net.ffn.expert_bias)
    weights = scores.gather(-1, idx)
    shared, gate = shared_output(ffn, xf)
    routed = candidate_outputs(net.ffn, xf, idx)
    feature_groups = features(net, captured, r7, r8, update, residual, xf, idx,
                              scores, biased, weights, shared, gate, routed[..., 0, :])
    mask9 = causal_mask(k.size(2), k.device)[P:]

    def finish(h):
        return l9(net, h, sources, k, v, mask9, x.size(1))

    masks = action_masks(x.device)
    states = []
    for mask in masks:
        combined = (routed * subset_weights(weights, mask).unsqueeze(-1)).sum(dim=-2)
        states.append(finish(residual + (combined + shared)))
    states.append(finish(reuse_l8(net, z, sources, xn, r7)))
    if verify:
        choice = torch.arange(labels.numel(), device=x.device).view_as(labels) % len(EXPERT_ACTIONS)
        subset = apply_subset(ffn, xf, idx, weights, masks[choice])
        states.append(finish(residual + subset))
    nll, kl, ref_nll = score_states(net, ref9, states, labels)
    if verify:
        native_error = (nll[..., 0] - ref_nll).abs().mean().item()
        picked = nll.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        mixed_error = (nll[..., -1] - picked).abs().mean().item()
        assert native_error < .001, ('native NLL MAE', native_error)
        assert mixed_error < .001, ('mixed NLL MAE', mixed_error)
        print(f'first_batch native_nll_mae={native_error:.8g} mixed_nll_mae={mixed_error:.8g}', flush=True)
    result = dict(nll=nll[..., :len(ACTIONS)], kl=kl[..., :len(ACTIONS)], rank=idx, hidden=xf.half())
    for key, fields in feature_groups.items():
        result[key] = torch.stack(tuple(fields.values()), dim=-1)
    names = {key + '_names': np.asarray(tuple(fields), dtype=np.str_) for key, fields in feature_groups.items()}
    return {key: value.cpu().numpy() for key, value in result.items()}, names


def read_panels(data):
    panels = {split: np.load(data / f'{split}_384.npy', mmap_mode='r', allow_pickle=False)[:count, :WIDTH]
              for split, count in SPLITS.items()}
    seen = {}
    for split, rows in panels.items():
        assert rows.shape == (SPLITS[split], WIDTH), (split, rows.shape)
        assert np.issubdtype(rows.dtype, np.integer), (split, rows.dtype)
        duplicates = 0
        for i, prefix in enumerate(rows[:, :P]):
            key = tuple(prefix.tolist())
            if key in seen:
                first_split, first_row = seen[key]
                if first_split != split:
                    raise ValueError(f'Shared {P}-token input prefix at {first_split} row {first_row} '
                                     f'and {split} row {i}')
                duplicates += 1
            else:
                seen[key] = (split, i)
        print(f'{split} duplicate_prefix_rows={duplicates} rows={len(rows)}', flush=True)
    return panels


def atomic_save(path, values):
    tmp = NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False)
    temporary_path = Path(tmp.name)
    try:
        with tmp:
            np.savez_compressed(tmp, **values)
            tmp.flush()
            os.fsync(tmp.fileno())
        if os.path.lexists(path):
            raise FileExistsError(path)
        os.rename(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def check_output(values, count, dim):
    shape = (count, POSITIONS)
    assert values['ids'].shape == (count, WIDTH)
    assert values['rank'].shape == (*shape, 4) and values['rank'].dtype.kind in 'iu'
    assert values['nll'].shape == values['kl'].shape == (*shape, len(ACTIONS))
    assert values['hidden'].shape == (*shape, dim) and values['hidden'].dtype == np.float16
    assert values['actions'].shape == (len(ACTIONS),) and values['actions'].dtype.kind == 'U'
    for name in ('cheap', 'history', 'common'):
        columns = values[name + '_names']
        assert columns.ndim == 1 and columns.dtype.kind == 'U'
        assert values[name].shape == (*shape, len(columns))
    for name in ('ids', 'nll', 'kl', 'rank', 'cheap', 'history', 'common', 'hidden'):
        assert np.isfinite(values[name]).all(), name


def collect(net, forward, split, rows, out, batch):
    bias = net.ffn.expert_bias.clone()
    ema = net.ffn.usage_ema.clone()
    device = bias.device
    assert all(not module.training for module in net.modules())
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    parts = []
    for boundary in range(0, len(rows), 256):
        stop = min(boundary + 256, len(rows))
        for start in range(boundary, stop, batch):
            tokens = torch.tensor(rows[start:min(start + batch, stop)], dtype=torch.long, device=device)
            values, names = observe_batch(net, forward, tokens, verify=not parts)
            parts.append(values)
        torch.cuda.synchronize(device)
        print(f'{split} docs={stop}/{len(rows)} seconds={perf_counter() - started:.3f} '
              f'gpu_peak_bytes={torch.cuda.max_memory_allocated(device)}', flush=True)
    assert all(not module.training for module in net.modules())
    assert torch.equal(net.ffn.expert_bias, bias)
    assert torch.equal(net.ffn.usage_ema, ema)
    values = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    values.update(names, ids=rows, actions=np.asarray(ACTIONS, dtype=np.str_))
    check_output(values, len(rows), net.d)
    atomic_save(out / f'{split}.npz', values)
    print(f'{split} saved seconds={perf_counter() - started:.3f} '
          f'gpu_peak_bytes={torch.cuda.max_memory_allocated(device)}', flush=True)


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('base', 'full30'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args(argv)
    if args.batch < 1:
        parser.error('--batch must be positive')
    for split in SPLITS:
        dest = args.out / f'{split}.npz'
        if os.path.lexists(dest):
            raise FileExistsError(dest)
    panels = read_panels(args.data)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    # probe reads its output directory on import. Its load API accepts the case separately.
    with patch.object(sys, 'argv', [sys.argv[0], str(args.out)]):
        import probe
    assert probe.P == P
    probe.R = args.root
    net, forward = probe.load(args.case)
    net.float().eval()
    assert net.stride == 1 and net.ffn.E == 224 and net.ffn.k == 3
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.autocast('cuda', enabled=False):
        for split, rows in panels.items():
            collect(net, forward, split, rows, args.out, args.batch)


if __name__ == '__main__':
    main()
