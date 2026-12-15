"""Fit a four-times-wide TopK SAE at the frozen Q/K/V input, then export native events."""
import argparse
import fcntl
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

from panel import GPU_LOCK, LENGTH, OUT


class Autoencoder(nn.Module):
    def __init__(self, hidden, topk):
        super().__init__()
        self.topk = topk
        self.encoder = nn.Linear(hidden, 4 * hidden)
        self.decoder = nn.Parameter(nn.functional.normalize(self.encoder.weight.detach().clone(), dim=-1))
        self.bias = nn.Parameter(torch.zeros(hidden))
        with torch.no_grad():
            self.encoder.bias.zero_()

    def forward(self, x):
        pre = self.encoder(x - self.bias)
        values, ids = pre.relu().topk(self.topk, dim=-1, sorted=False)
        code = torch.zeros_like(pre).scatter_(1, ids, values)
        return code @ self.decoder + self.bias, ids, values


@torch.inference_mode()
def export(arm, root, model, mean, scale, split, write):
    raw = np.load(root / f'h_{split}.npy', mmap_mode='c')
    with np.load(OUT / f'input_{split}.npz') as cache:
        docs = cache['docs']
    assert raw.shape[:2] == (len(docs), LENGTH)
    ids = np.empty((*raw.shape[:2], model.topk), dtype=np.uint16) if write else None
    values = np.empty(ids.shape, dtype=np.float32) if write else None
    known = torch.zeros(4 * raw.shape[2], device='cuda')
    total = residual = positive = 0.
    for start in range(0, len(raw), 64):
        x_cpu = raw[start:start + 64].reshape(-1, raw.shape[-1])
        x = (torch.from_numpy(x_cpu).cuda().float() - mean) / scale
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction, feature, coefficient = model(x)
        total += float(x.square().sum())
        residual += float((prediction.float() - x).square().sum())
        positive += float((coefficient > 0).sum())
        known.scatter_add_(0, feature.flatten(), (coefficient > 0).flatten().float())
        if write:
            end = start + len(x_cpu) // LENGTH
            ids[start:end] = feature.cpu().numpy().reshape(end - start, LENGTH, -1)
            values[start:end] = coefficient.float().cpu().numpy().reshape(end - start, LENGTH, -1)
    if write:
        dest = OUT / f'{arm}_{split}.npz'
        stage = dest.with_suffix('.tmp.npz')
        # Uncompressed arrays keep repeated downstream reads fast.
        np.savez(stage, docs=docs, j=ids, v=values)
        stage.replace(dest)
    return dict(documents=int(len(docs)), positions=int(len(docs) * LENGTH),
                explained_energy=float(1 - residual / total),
                mean_active_per_position=positive / (len(docs) * LENGTH),
                features_with_positive_activation=int((known > 0).sum()))


def fit(arm, steps, batch, seed):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('highest')
    root = OUT / arm
    h = np.load(root / 'h_sae_fit.npy', mmap_mode='c')
    hidden = h.shape[-1]
    topk = hidden // 32
    model = Autoencoder(hidden, topk).cuda()
    model.eval()
    dest = root / 'sae.pt'
    if dest.is_file():
        previous = torch.load(dest, map_location='cuda', weights_only=True)
        model.load_state_dict(previous['model'])
        mean, scale = previous['mean'], previous['scale']
        assert previous['steps'] == steps and previous['seed'] == seed
    else:
        tic = perf_counter()
        h = torch.from_numpy(h.reshape(-1, hidden)).cuda()
        occupied = len(h)
        chunks = torch.split(h, 32768)
        mean = sum(x.sum(0, dtype=torch.float32) for x in chunks) / occupied
        scale = (sum((x.float() - mean).square().sum() for x in chunks) / h.numel()).sqrt()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=0, fused=True)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=.0012, total_steps=steps, pct_start=.08, final_div_factor=80)
        losses = []
        model.train()
        for t in range(steps):
            positions = torch.randint(occupied, (batch,), device='cuda')
            x = (h[positions].float() - mean) / scale
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction, _, _ = model(x)
            loss = (prediction.float() - x).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                model.decoder.copy_(nn.functional.normalize(model.decoder, dim=-1))
            if t % 150 == 0 or t + 1 == steps:
                value, norm = float(loss), float(gradient)
                assert np.isfinite([value, norm]).all()
                record = dict(step=t + 1, loss=value, gradient_norm=norm, seconds=perf_counter() - tic)
                print(arm, record, flush=True)
                losses.append(record)
        del h, chunks, optimizer
        model.eval()
        payload = dict(model={k: v.cpu() for k, v in model.state_dict().items()}, mean=mean.cpu(),
                       scale=scale.cpu(), steps=steps, seed=seed, topk=topk, hidden=hidden, batch=batch,
                       losses=losses)
        tmp = dest.with_suffix('.tmp.pt')
        torch.save(payload, tmp)
        tmp.replace(dest)
    np.save(OUT / f'{arm}_decoder.npy', model.decoder.detach().cpu().numpy())
    stats = dict(model=arm, dictionary_width=4 * hidden, hidden_size=hidden, topk=topk,
                 normalization_rms=float(scale), seed=seed, steps=steps, global_batch=batch,
                 seconds_note='Training and exports are measured in service log', splits={})
    for split in ('sae_dev', 'build', 'replicate', 'fresh'):
        stats['splits'][split] = export(arm, root, model, mean, scale, split, split != 'sae_dev')
        (root / 'sae_receipt.json').write_text(json.dumps(stats, indent=2)+'\n')
        print(arm, split, stats['splits'][split], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--arm', choices=['qwen3', 'qwen35'], required=True)
    cli.add_argument('--steps', type=int, default=2100)
    cli.add_argument('--batch', type=int, default=2048)
    cli.add_argument('--seed', type=int, default=120416)
    a = cli.parse_args()
    torch.set_num_threads(3)
    with GPU_LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.arm, a.steps, a.batch, a.seed)
