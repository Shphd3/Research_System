"""Collect V7 shared and routed output interventions from a frozen parent."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


LAYERS = (4, 8, 9)
LOOPS = tuple(range(10))
HISTORY_DISTANCE = 65536
DIAG_NAMES = ('s1', 's2', 's3', 'biased_margin_34', 'top3_weight_entropy', 'prev_shared_gate',
              'prev_shared_over_routed_norm', 'prev_shared_cos_x', 'prev_routed_cos_x', 'prev_x_cos_x')
ARMS = (('base', None, None),) + tuple(
    arm for t in LAYERS for arm in ((f'C{t}', t - 1, None), (f'P{t}', None, t), (f'CP{t}', t - 1, t)))


def intervene(output, step, shared_step, routed_step):
    """Return a new residual contribution while preserving auxiliary output and carry."""
    if step != shared_step and step != routed_step:
        return output
    out, aux, shared = output
    shared_view = shared.reshape_as(out).float()
    contribution = out.float()
    component = shared_view if step == shared_step else contribution - shared_view
    return (contribution - .5 * component).to(out.dtype), aux, shared


def routing(ffn, flat, step):
    # Match native Top3 directly. Compute rank four after masking those IDs.
    scores = ffn.gates[step](flat).float().sigmoid()
    bias = ffn.expert_bias[step] if ffn.per_loop_bias else ffn.expert_bias
    biased = scores + bias
    top3, ids = biased.topk(ffn.k, dim=-1)
    fourth = biased.scatter(-1, ids, -torch.inf).amax(-1)
    return ids, scores.gather(-1, ids), top3[:, -1] - fourth


def evidence_arrays(states, active):
    arrays = {key: [] for key in ('x', 'prev_x', 'prev_sh', 'prev_p', 'diag', 'selected')}
    for t in LAYERS:
        now, prev = states[t], states[t - 1]
        x, previous = now['x'].float(), prev['x'].float()
        shared, routed = prev['sh'], prev['p']
        scores = now['scores']
        weight = scores / (scores.sum(dim=-1, keepdim=True) + 1.e-9)
        entropy = torch.special.entr(weight).sum(-1)
        diag = torch.stack((*scores.unbind(-1), now['margin'], entropy, prev['shared_gate'],
                            shared.norm(dim=-1) / routed.norm(dim=-1), F.cosine_similarity(shared, x, dim=-1),
                            F.cosine_similarity(routed, x, dim=-1), F.cosine_similarity(x, previous, dim=-1)), dim=-1)
        for key, value in (('x', x), ('prev_x', previous), ('prev_sh', shared), ('prev_p', routed)):
            arrays[key].append(value.half())
        arrays['diag'].append(diag)
        arrays['selected'].append(now['selected'].to(torch.int16))
    result = {key: torch.stack(parts).cpu().numpy() for key, parts in arrays.items()}
    assert all(np.isfinite(value).all() for value in result.values()), 'Non-finite stored evidence'
    result['active_experts'] = np.asarray(active, dtype=np.int64)
    return result


def forward_arm(model, ids, arm, collect=False):
    name, shared_step, routed_step = arm
    layers = set(LAYERS) | {t - 1 for t in LAYERS}
    observed, finite, states, active = [], [], {}, []

    def hook(ffn, args, kwargs, output):
        step = kwargs['step_idx']
        observed.append(step)
        x = args[0]
        out, aux, sh = output
        changed = intervene(output, step, shared_step, routed_step)
        finite.append(torch.stack([torch.isfinite(value).all() for value in (x, out, aux, sh, changed[0])]).all())
        if collect:
            flat = x.reshape(-1, ffn.d)
            selected, scores, margin = routing(ffn, flat, step)
            active.append(selected.unique().numel())
            if step in layers:
                batch, length, _ = out.shape
                state = dict(x=x[:, :-1])
                if step in LAYERS:
                    state.update(selected=selected.reshape(batch, length, 3)[:, :-1],
                                 scores=scores.reshape(batch, length, 3)[:, :-1],
                                 margin=margin.reshape(batch, length)[:, :-1])
                if step + 1 in LAYERS:
                    shared = sh.reshape_as(out)[:, :-1].float()
                    state.update(sh=shared, p=out[:, :-1].float() - shared,
                                 shared_gate=ffn.sh_gate[step](flat).sigmoid().to(sh.dtype)
                                 .reshape(batch, length)[:, :-1].float())
                states[step] = state
        return changed

    with model.ffn.register_forward_hook(hook, with_kwargs=True):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(ids)
    assert tuple(observed) == LOOPS, (name, observed)
    assert torch.stack(finite).all().item(), f'Non-finite FFN values in {name}'
    evidence = evidence_arrays(states, active) if collect else None
    return logits, evidence


def next_token_nll(logits, ids):
    losses = []
    for row, tokens in zip(logits, ids, strict=True):
        ce = F.cross_entropy(row[:-1].float(), tokens[1:], reduction='none')
        losses.append(ce)
    result = torch.stack(losses).cpu().numpy()
    assert np.isfinite(result).all(), 'Non-finite next-token cross entropy'
    return result


def check_logits(logits, expected):
    assert logits.shape == expected.shape and logits.dtype == expected.dtype
    for row, ref in zip(logits, expected, strict=True):
        assert torch.equal(row.cpu(), ref), 'Zero-gate or repeated logits differ from native'


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=256)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args(argv)
    if not 0 < args.rows <= HISTORY_DISTANCE or args.batch < 1:
        parser.error(f'--rows must be in [1, {HISTORY_DISTANCE}] and --batch must be positive')

    import os
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)

    import compat
    import h100_progress
    import joint
    import pair_single
    import route
    import runner
    import train_d3_v6_ceiling as source

    compat.install(source)
    h100_progress.install()
    import v7_arch

    started = perf_counter()
    parent = runner.load_checkpoint(args.parent)
    data_path = args.data / 'train.bin'
    train = np.memmap(data_path, mode='r', dtype=np.uint16)
    n_rows = len(train) // joint.SEQ
    train = train[:n_rows * joint.SEQ].reshape(n_rows, joint.SEQ)
    cfg = joint.validate_parent(parent, n_rows, 0)
    cursor = parent['sampler']['cursor']
    start = cursor - HISTORY_DISTANCE
    stop = start + args.rows
    assert 0 <= start < stop <= cursor, 'Probe rows must lie inside the historical sampler prefix'
    indices = parent['sampler']['permutation'][start:stop].numpy().copy()
    assert (indices >= 0).all() and (indices < n_rows).all()
    args.output.mkdir(parents=True, exist_ok=False)

    device = torch.device('cuda:0')
    torch.cuda.reset_peak_memory_stats(device)
    model = pair_single.build_model(v7_arch, cfg)
    model.load_state_dict(parent['arms']['base']['model'], strict=True)
    model.to(device).eval()
    parent_step = parent['step']
    del parent
    ffn = model.ffn
    assert model.n_loops == len(LOOPS) and ffn.k == 3 and ffn.route_act == 'sigmoid'
    assert ffn.aux_free and ffn.shared_gate and ffn.route_norm and ffn.anti_repeat == 0.
    bias, usage = ffn.expert_bias.clone(), ffn.usage_ema.clone()

    def batch_ids(rows):
        return torch.from_numpy(train[rows].astype(np.int64)).to(device)

    first_ids = batch_ids(indices[:args.batch])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits, _ = model(first_ids)
    native_logits = logits.cpu()
    del logits
    torch.manual_seed(joint.ROUTER_SEED)
    route.attach(model, 'common').eval()
    torch.cuda.synchronize(device)
    batches = []
    for i, offset in enumerate(range(0, len(indices), args.batch)):
        batch_started = perf_counter()
        rows = indices[offset:offset + args.batch]
        ids = first_ids if i == 0 else batch_ids(rows)
        losses = []
        logits, evidence = forward_arm(model, ids, ARMS[0], collect=True)
        if i == 0:
            check_logits(logits, native_logits)
        losses.append(next_token_nll(logits, ids))
        del logits
        if i == 0:
            repeated, _ = forward_arm(model, ids, ARMS[0])
            check_logits(repeated, native_logits)
            del repeated, native_logits, first_ids
        for arm in ARMS[1:]:
            logits, _ = forward_arm(model, ids, arm)
            losses.append(next_token_nll(logits, ids))
            del logits
        path = args.output / f'batch_{i:03d}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, ids=ids.cpu().numpy(), nll=np.stack(losses), **evidence)
        batches.append(dict(file=path.name, rows=len(rows), seconds=perf_counter() - batch_started,
                            active_experts=evidence['active_experts'].tolist()))
    assert torch.equal(ffn.expert_bias, bias) and torch.equal(ffn.usage_ema, usage)
    assert all(not module.training for module in model.modules())
    torch.cuda.synchronize(device)
    done = dict(parent=str(args.parent.resolve()), parent_step=parent_step, model=cfg, data=str(data_path.resolve()),
                sampler_cursor=cursor, permutation_slice=[start, stop], row_indices=indices.tolist(),
                rows=len(indices), targets=len(indices) * (joint.SEQ - 1), batch=args.batch,
                autocast='bfloat16', deterministic_algorithms=True, native_logits_exact=True,
                repeat_logits_exact=True, buffers_exact=True, layers=LAYERS, active_expert_layers=LOOPS,
                diag_names=DIAG_NAMES, interventions=[arm[0] for arm in ARMS], batches=batches,
                seconds=perf_counter() - started, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
    with (args.output / 'done.json').open('x', encoding='utf-8') as stream:
        json.dump(done, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
