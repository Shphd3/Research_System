from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from teacher import dump, offline_paths
from hd4_teacher import encode

R = Path('/data/250010109/MoE_Router/experiments/20261109_atom_concentration_regularizer')
from tree import node_deltas, target_paths
from measure import accumulate,load_counts,concentration,bands,concentration_rows,sibling_match

def read(name):
    return torch.load(R/'data'/name,map_location='cpu',mmap=True,weights_only=False)

class FrozenEval:
    def __init__(self):
        self.cache=read('EVAL_codes.pt')
        self.p=read('frozen.pt')['p']
        self.tokens=np.load(R/'data/EVAL_tokens.npy',mmap_mode='r')
    def batch(self,seqs,device):
        index=np.asarray(seqs)[:,None]*2048+np.arange(2048)[None,:]
        x=torch.from_numpy(np.asarray(self.tokens[index],dtype=np.int64)).to(device)
        y=torch.from_numpy(np.asarray(self.tokens[index+1],dtype=np.int64)).to(device)
        idx=torch.from_numpy(index.ravel())
        i=self.cache['indices'][idx].to(device).long()
        v=self.cache['values'][idx].to(device).float()
        return x,y,i,v

def atomic_npz(path,**data):
    p=path.with_suffix('.tmp.npz')
    np.savez(p,**data)
    p.replace(path)

def gather_sequence_array(array, nseq, rank, world, device):
    if world == 1:
        return array
    # All ranks contribute strided sequences, while rank 0 assembles the
    # exact global arrays. Keep GPU communication bounded to one array.
    per_rank = (nseq + world - 1) // world
    local = torch.zeros((per_rank, *array.shape[1:]), dtype=torch.from_numpy(array).dtype, device=device)
    local[:len(array)].copy_(torch.from_numpy(array))
    merged = torch.empty((per_rank * world, *local.shape[1:]), dtype=local.dtype, device=device)
    dist.all_gather_into_tensor(merged, local)
    if rank != 0:
        return None
    interleaved = merged.view(world, per_rank, *local.shape[1:]).transpose(0, 1)
    return interleaved.flatten(0, 1)[:nseq].cpu().numpy()


def gather_position_arrays(paths, losses, nseq, rank, world, device):
    gathered_paths = gather_sequence_array(np.moveaxis(paths, 1, 0), nseq, rank, world, device)
    gathered_losses = gather_sequence_array(losses, nseq, rank, world, device)
    if rank == 0:
        return np.moveaxis(gathered_paths, 0, 1), gathered_losses
    return None, None


def node_abs_medians(path, abs_deltas):
    result = []
    for depth, n in enumerate((1, 2, 4, 8)):
        parents = path[..., depth].reshape(-1) >> 1
        margins = abs_deltas[..., depth].reshape(-1)
        for node in range(n):
            values = margins[parents == node]
            result.append(float(np.median(values)) if len(values) else None)
    return result


def previous_position_paths(path, nseq, layers, rank, world, device):
    # Read the preceding artifact on its writer and share the same rows with
    # every rank, including after a change of job or world size.
    previous = None
    size = torch.zeros((), dtype=torch.long, device=device)
    read_error = None
    if rank == 0:
        try:
            with np.load(path) as artifact:
                previous = torch.as_tensor(artifact['paths'][:, :nseq], device=device).contiguous()
            size.fill_(previous.shape[1])
        except (OSError, ValueError, KeyError) as exc:
            size.fill_(-1)
            read_error = exc
    if world > 1:
        dist.broadcast(size, src=0)
    count = int(size)
    if count <= 0:
        raise RuntimeError(f'Could not read previous evaluation routes from {path}') from read_error
    if rank != 0:
        previous = torch.empty((layers, count, 2048, 4), dtype=torch.uint8, device=device)
    if world > 1:
        dist.broadcast(previous, src=0)
    return previous[:, rank::world].cpu().numpy()


@torch.no_grad()
def measure_rebuild_flip(model, side, previous, ev, nseq, device, rank, world):
    """Compare full route trajectories with identical weights/EMA on fixed EVAL prefixes."""
    model.eval()
    flips = torch.zeros((len(model.deep_blocks), 4), dtype=torch.long, device=device)
    ids = np.arange(rank, nseq, world)
    for start in range(0, len(ids), 2):
        x, _, _, _ = ev.batch(ids[start:start + 2], device)
        with torch.autocast('cuda', torch.bfloat16):
            model.forward_features(x, side=side, trees=previous)
            old = [block.moe.last_routes for block in model.deep_blocks]
            model.forward_features(x, side=side)
            new = [block.moe.last_routes for block in model.deep_blocks]
        flips += torch.stack([(a != b).sum(dim=0) for a, b in zip(old, new)])
    if world > 1:
        dist.all_reduce(flips)
    model.train()
    return (flips.double() / (nseq * 2048)).tolist()


@torch.no_grad()
def evaluate(model, side, ht, ev, step, nseq, out, device, rank, world, tb,
             rebuild, train_counts, previous_step=None, teacher=None):
    model.eval()
    layers_count = len(model.deep_blocks)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    counts = torch.zeros(30000, device=device, dtype=torch.long)
    ce_sum = torch.zeros(30000, device=device, dtype=torch.float64)
    joint = torch.zeros(layers_count, 30000, 30, device=device, dtype=torch.long)
    actual = torch.zeros(layers_count, 30, device=device, dtype=torch.long)
    cross = torch.zeros(layers_count, 340, device=device, dtype=torch.long)
    agreement = torch.zeros(layers_count, 4, device=device, dtype=torch.long)
    oracle_positions = torch.zeros((), device=device, dtype=torch.long)
    bias_flips = torch.zeros(layers_count, 15, device=device, dtype=torch.long)
    offsets = torch.tensor([0, 1, 3, 7], device=device, dtype=torch.long)
    flip = torch.zeros(layers_count, 4, device=device, dtype=torch.long)
    dictionary_eval = torch.zeros(layers_count, 3, device=device, dtype=torch.float64)
    ids = np.arange(rank, nseq, world)
    paths = np.empty((layers_count, len(ids), 2048, 4), np.uint8)
    abs_deltas = np.empty(paths.shape, np.float32)
    losses = np.empty((len(ids), 2048), np.float32)
    prev = None if previous_step is None else previous_position_paths(
        out / f'positions_{previous_step:06d}.npz', nseq, layers_count, rank, world, device)

    for start in range(0, len(ids), 2):
        seq = ids[start:start + 2]
        x, y, i, v = ev.batch(seq, device)
        # Keep the frozen R04 FP32-forward codes as the shared ruler. HA5-T
        # routes from its actual online BF16 teacher on the same token batch.
        online = oracle_codes = None
        if teacher is not None:
            online_indices, online_values = encode(*teacher, x, bf16=True)
            online = node_deltas(online_indices, online_values, ht)
            if np.any(seq < 2):
                subset = torch.as_tensor(np.repeat(seq < 2, 2048), device=device)
                oracle_codes = (subset, online_indices[subset], online_values[subset])
                oracle_positions += len(oracle_codes[1])
        pos = None
        if side is not None and np.any(seq < 32):
            # Fixed 8,192 positions in the 65,536-position EVAL prefix.
            offset = np.flatnonzero(seq < 32)[:, None] * 2048 + np.arange(0, 2048, 8)
            pos = torch.as_tensor(offset.flatten(), device=device)
        with torch.autocast('cuda', torch.bfloat16):
            h, sample = model.forward_features(x, teacher_deltas=online, side=side, samples=pos, diagnostics=True)
            chunks = [
                F.cross_entropy(F.linear(a, model.output_weight).float(), b, reduction='none')
                for a, b in zip(h.reshape(-1, h.shape[-1]).split(128), y.flatten().split(128))
            ]
        if pos is not None:
            for meter, dictionary, rows in zip(dictionary_eval, side.models, sample):
                target = dictionary.normalized(rows)
                mse = dictionary.fit_loss(rows)
                meter[0] += mse.double() * len(rows)
                meter[1] += target.square().mean().double() * len(rows)
                meter[2] += len(rows)
        ce = torch.cat(chunks)
        totals[0] += ce.double().sum()
        totals[1] += len(ce)
        losses[start:start + len(seq)] = ce.cpu().numpy().reshape(len(seq), 2048)
        ok = v > 0
        counts += torch.bincount(i[ok], minlength=30000)
        ce_sum.scatter_add_(0, i[ok], ce[:, None].expand(-1, i.shape[1])[ok].double())
        reference = target_paths(i, v, ht)
        for layer, block in enumerate(model.deep_blocks):
            path = block.moe.last_routes
            joint[layer] += accumulate(i, v, path)
            actual[layer] += load_counts(path)
            cpu = path.reshape(len(seq), 2048, 4).to(dtype=torch.uint8).cpu().numpy()
            paths[layer, start:start + len(seq)] = cpu
            raw = block.moe.last_route_delta
            abs_deltas[layer, start:start + len(seq)] = raw.abs().view(len(seq), 2048, 4).cpu().numpy()
            parent_nodes = (path >> 1) + offsets
            direct_flips = path.bitwise_and(1).bool() != (raw > 0)
            bias_flips[layer].scatter_add_(0, parent_nodes.flatten(), direct_flips.flatten().long())
            if prev is not None:
                flip[layer] += torch.as_tensor((prev[layer, start:start + len(seq)] != cpu).sum(axis=(0, 1)), device=device)
            if side is None:
                if oracle_codes is not None:
                    subset, online_indices, online_values = oracle_codes
                    expected = offline_paths(online_indices, online_values, ht, block.moe.load_bias)
                    agreement[layer] += (path[subset] == expected).sum(dim=0)
            else:
                offset = 0
                for j, k in enumerate((2, 4, 8, 16)):
                    cross[layer, offset:offset + k * k] += torch.bincount(
                        path[:, j] * k + reference[:, j], minlength=k * k)
                    offset += k * k

    if world > 1:
        for tensor in (totals, counts, ce_sum, joint, actual, agreement, oracle_positions, bias_flips, flip, cross, dictionary_eval):
            dist.all_reduce(tensor)
    if not torch.isfinite(totals).all() or not torch.isfinite(dictionary_eval).all():
        raise FloatingPointError('Nonfinite evaluation loss')
    if side is not None and not torch.all(dictionary_eval[:, 2] == 8192):
        raise RuntimeError('HA5-B evaluation sample count differs from 8192')
    npos = int(totals[1])
    if npos != nseq * 2048:
        raise RuntimeError(f'Expected {nseq * 2048} evaluation positions, observed {npos}')
    if side is None and (int(oracle_positions) != 4096 or not torch.all(agreement == oracle_positions)):
        raise RuntimeError('HA5-T expert path disagrees with same-bias offline BF16 target')

    all_paths, all_losses = gather_position_arrays(paths, losses, nseq, rank, world, device)
    median_abs_deltas = []
    for layer in range(layers_count):
        layer_deltas = gather_sequence_array(abs_deltas[layer], nseq, rank, world, device)
        if rank == 0:
            median_abs_deltas.append(node_abs_medians(all_paths[layer], layer_deltas))
    nll = float(totals[0] / npos)
    if rank == 0:
        dest = out / f'positions_{step:06d}.npz'
        atomic_npz(dest, loss=all_losses, paths=all_paths, seq_ids=np.arange(nseq))
        binid = bands(ev.p.to(device))
        tb.add_scalar('eval/lm_loss', nll, step)
        tb.add_scalar('eval/tokens/lm_loss', nll, step * 262144)
        p = ev.p.to(device).double()
        edges16 = torch.quantile(p[p > 0].log(), torch.linspace(0, 1, 17, device=device, dtype=p.dtype))
        bands16 = torch.bucketize(p.clamp_min(1e-30).log(), edges16[1:-1], right=True)
        bands16[p == 0] = -1
        frequency16 = []
        for k in range(16):
            mask = bands16 == k
            n = int(counts[mask].sum())
            nll_band = float(ce_sum[mask].sum() / n) if n else None
            frequency16.append(dict(band=k, feature_occurrences=n, nll=nll_band))
            if n:
                tb.add_scalar(f'eval/frequency16/{k}/nll', nll_band, step)
        frequencies = []
        for band in range(10):
            mask = binid == band
            n = int(counts[mask].sum())
            by_band = float(ce_sum[mask].sum() / n) if n else None
            frequencies.append(dict(band=band, feature_occurrences=n, nll=by_band))
            if n:
                tb.add_scalar(f'eval/frequency_{band}/nll', by_band, step)
        eval_mse = None if side is None else (dictionary_eval[:, 0] / dictionary_eval[:, 2]).tolist()
        eval_nmse = None if side is None else (dictionary_eval[:, 0] / dictionary_eval[:, 1].clamp_min(1e-20)).tolist()
        layers = []
        for layer in range(layers_count):
            ct = actual[layer].reshape(-1, 2).cpu().numpy()
            medians = concentration_rows(concentration(joint[layer], actual[layer]), binid)
            for row in medians:
                for k, q in enumerate(row['median']):
                    if q is not None:
                        key = f'level_{k + 1}' if k < 4 else 'level_overall'
                        tb.add_scalar(f'concentration/layer_{layer}/band_{row["band"]}/{key}', q, step)
            fs = (flip[layer].double() / npos).tolist() if prev is not None else None
            ag = (agreement[layer].double() / oracle_positions).tolist() if side is None else None
            overlap = None
            if side is not None:
                matrices, offset = [], 0
                for k in (2, 4, 8, 16):
                    matrices.append(cross[layer, offset:offset + k * k].view(k, k).cpu().numpy())
                    offset += k * k
                overlap = sibling_match(matrices)
            for name, arr in [('path_flip', fs), ('target_agreement', ag), ('HT_overlap', overlap)]:
                for k, val in enumerate(arr or []):
                    tb.add_scalar(f'router/layer_{layer}/{name}/level_{k + 1}', val, step)

            flips_per_node = bias_flips[layer].tolist()
            bias = model.deep_blocks[layer].moe.load_bias.tolist()
            right, flips_at_node = [], []
            level_flips = [
                sum(flips_per_node[lo:hi]) / npos
                for lo, hi in zip((0, 1, 3, 7), (1, 3, 7, 15))
            ]
            for depth, fraction in enumerate(level_flips, 1):
                tb.add_scalar(f'eval/layer_{layer}/bias_flip/level_{depth}', fraction, step)
            for k, (left_count, right_count) in enumerate(ct.tolist()):
                p = right_count / (left_count + right_count) if left_count + right_count else None
                right.append(p)
                flips_at_node.append(flips_per_node[k] / (left_count + right_count) if p is not None else None)
                tb.add_scalar(f'eval/layer_{layer}/node_{k}/bias', bias[k], step)
                if p is not None:
                    tb.add_scalar(f'eval/layer_{layer}/node_{k}/right_fraction', p, step)
                    tb.add_scalar(f'eval/layer_{layer}/node_{k}/bias_flip_fraction', flips_at_node[k], step)
                    tb.add_scalar(f'eval/layer_{layer}/node_{k}/abs_delta_median', median_abs_deltas[layer][k], step)
            unvisited = sum(v is None for v in right)
            tb.add_scalar(f'eval/layer_{layer}/unvisited_nodes', unvisited, step)
            layers.append(dict(layer=len(model.blocks) - layers_count + layer, concentration=medians, node_child_counts=ct.tolist(),
                               right_fraction=right, unvisited_nodes=unvisited, node_bias=bias,
                               bias_flip_by_level=level_flips, node_bias_flip_fraction=flips_at_node,
                               node_bias_flip_count=flips_per_node,
                               node_abs_delta_median=median_abs_deltas[layer],
                               path_flip=fs, target_agreement=ag, ht_overlap=overlap,
                               train_node_child_counts=train_counts[layer],
                               rebuild=None if rebuild is None else rebuild['layers'][layer]))
            if side is not None:
                tb.add_scalar(f'eval/dictionary/layer_{layer}/reconstruction_mse', eval_mse[layer], step)
                tb.add_scalar(f'eval/dictionary/layer_{layer}/normalized_mse', eval_nmse[layer], step)
                tb.add_scalar(f'eval/dictionary/layer_{layer}/never_activated', side.dead[layer], step)

        dump(out / f'eval_{step:06d}.json', dict(
            step=step, positions=npos, nll=nll, frequency=frequency16, legacy_frequency=frequencies, layers=layers,
            frequency_definition='16 log-frequency quantiles of frozen R04 teacher features, occurrence-weighted; legacy 10-bin rows retained',
            reconstruction_mse=eval_mse, normalized_reconstruction_mse=eval_nmse,
            reconstruction_eval_positions=None if side is None else 8192,
            train_sampled_normalized_mse=None if side is None else side.nmse,
            never_activated=None if side is None else side.dead,
            gate_tau=None if side is None else float(side.tau),
            concentration_reference='Frozen R04 EVAL FP32-forward teacher codes',
            bias_flip_scope='Compare raw delta > 0 against actual biased choice at the visited parent, without replaying earlier decisions',
            same_bias_oracle_positions=None if side is not None else int(oracle_positions),
            previous_step=previous_step, positions_file=str(dest)))
        tb.flush()
    if world > 1:
        dist.barrier()
    model.train()
    return nll
