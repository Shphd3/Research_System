"""Track C shared inputs, frozen-front features, and routing utilities."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
OLD_CODE = HERE.parent / '1201_spectral_training'
sys.path.insert(0, str(OLD_CODE))
from data_panel import TOKENIZER, LEFT, RIGHT
from experts_train import Bank, prefix, open_panel, sha
from split_model import SplitModel, rms, rotate, HEAD

OLD = Path('/data/250010109/MoE_Router/experiments/1201_spectral_training')
DATA = OLD / 'data'
ROOT = OLD.parent / '1202_twohop_sae_routing'
OUT = ROOT / 'C'
SEEDS = (17, 29, 43)
ARMS = ('sae', 'gate8', 'random', 'oracle')


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def checkpoint(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def json_rows(split):
    with (DATA / (split + '.jsonl')).open() as stream:
        return [json.loads(line) for line in stream]


def folder(panel, seed):
    return OUT / f'{panel}_s{seed}'


def tokenize(tokenizer, texts):
    seqs = tokenizer.encode_batch(texts, add_special_tokens=False)
    lengths = torch.tensor([len(x.ids) for x in seqs], device='cuda')
    ids = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long, device='cuda')
    for i, seq in enumerate(seqs):
        ids[i, :len(seq.ids)] = torch.tensor(seq.ids, device='cuda')
    return ids, lengths


def text_row(row, variant='base'):
    lines = row['prompt'].splitlines()
    start, a, b, _ = lines[-1].split()
    if variant == 'table_edit':
        # Change every visible table without changing the query, template, or table names.
        lines[:-1] = [key + ':' + vals[1:] + vals[:1] for key, vals in
                      [line.split(':') for line in lines[:-1]]]
    if variant == 'query_edit':
        names = [line.split(':')[0] for line in lines[:-1]]
        a = next(n for n in names if n in LEFT and n != a)
        b = next(n for n in names if n in RIGHT and n != b)
        lines[-1] = f'{start} {a} {b} ='
    if variant == 'paraphrase':
        return 'State tables:\n' + '\n'.join(reversed(lines[:-1])) + f'\nLookup order: {a} then {b}. Start: {start}. Result:'
    return '\n'.join(lines)


def fp32_projection(hidden, table):
    return F.linear(hidden.float(), table.float())


class EndpointBase(nn.Module):
    """C split base, 1201 interface, FP32 vocab projection during both training and verification."""
    def __init__(self, seed):
        super().__init__()
        self.raw = SplitModel('C', seed, torch.bfloat16, 'cuda').requires_grad_(False)
        self.vocab = self.raw.embed.weight.float()

    def logits(self, ids, lengths, bank, routes, gate_weight=None):
        model = self.raw
        delta = bank.callback(model, routes) if bank is not None else None
        if gate_weight is not None:
            def apply(x, lens):
                return delta(x, lens) * gate_weight[:, None].to(x.dtype)
        else:
            apply = delta
        model.attn.delta_fn = apply
        try:
            x = model.embed(ids)
            rope = model.rope(ids)
            for i, layer in enumerate(model.layers):
                h = rms(x, layer.pre)
                write = model.attn(h, rope, lengths) if i == 13 else layer.attn(h, rope)
                x = layer.finish(x, write)
            final = rms(model.attn.select(x, lengths), model.norm)
            return F.linear(final.float(), self.vocab)
        finally:
            model.attn.delta_fn = None
            model.attn.live = None

    @torch.no_grad()
    def features(self, ids, lengths):
        model = self.raw
        d = model.inspect(ids, lengths, (lengths - 1)[:, None])['tail']
        weights = d['probs'][:, 0].clone()
        bos_mass = weights[:, :, 0].mean(1)
        bos = weights[:, :, :1] * d['v'][:, 0].repeat_interleave(2, dim=1).float()
        written_bos = model.attn.base.o_proj(bos.reshape(len(ids), -1).to(d['v'].dtype))
        total = d['write'][:, 0]
        bos_energy = written_bos.float().square().sum(1) / total.float().square().sum(1).clamp_min(1e-20)
        weights[:, :, 0] = 0
        weights /= weights.sum(-1, keepdim=True).clamp_min(1e-20)
        full = d['v'].transpose(1,2).repeat_interleave(2, dim=1)
        weighted = torch.einsum('bht,bhtd->bhd', weights.to(full.dtype), full)
        tail = model.attn.base.o_proj(weighted.flatten(1))
        return tail.float(), bos_mass, bos_energy


class Gate8(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1024, 8), nn.Tanh(), nn.Linear(8, 4))

    def forward(self, x):
        return self.net(x.float()).softmax(-1)


def hist(z):
    counts = np.bincount(z, minlength=4)
    p = counts / max(1, counts.sum())
    return dict(loads=counts.tolist(), entropy_bits=float(-sum(v*np.log2(v) for v in p if v)))


def random_routes(routes, freq, seed):
    out = routes.copy()
    rng = np.random.default_rng(seed)
    for f in np.unique(freq):
        take = np.flatnonzero(freq == f)
        out[take] = rng.permutation(routes[take])
    return out


def paired_interval(values, seed=111):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    draws = np.asarray([values[rng.integers(len(values), size=len(values))].mean() for _ in range(1000)])
    return dict(mean=float(values.mean()), lo=float(np.quantile(draws,.025)), hi=float(np.quantile(draws,.975)))


def cross_template(rows, route0, route1):
    """Nonrepeating within-split triplets matched on gold, family for positive and first-name for rival."""
    from reasoning_clusters import same_and_different
    per = {(c,y): [] for c in range(16) for y in 'LMNP'}
    for i,r in enumerate(rows):
        per[r['gold']['combo'],r['answer']].append(i)
    size = min(map(len, per.values())) // 3
    triplets=[]
    for (c,y),members in per.items():
        friend,rival=same_and_different(c)
        for j in range(size):
            triplets.append([members[j], per[friend,y][size+j], per[rival,y][2*size+j]])
    ids = np.asarray(triplets)
    assert len(np.unique(ids)) == ids.size
    anchor,friend,rival=ids.T
    yes=route0[anchor]==route1[friend]
    no=route0[anchor]==route1[rival]
    delta=yes.astype(float)-no
    return dict(n=len(delta),same=float(yes.mean()),other=float(no.mean()),**paired_interval(delta)), delta


class Spherical:
    def __init__(self, seed):
        self.seed=seed

    def fit(self, data):
        # Initialization from ordinary K-means++, then cosine assignment and sphere projection.
        from sklearn.cluster import kmeans_plusplus
        vals = F.normalize(data)
        init,_=kmeans_plusplus(vals.cpu().numpy(),n_clusters=4,random_state=self.seed)
        centers=torch.tensor(init,device=vals.device)
        for _ in range(60):
            groups=(vals @ centers.T).argmax(1)
            new=[]
            for k in range(4):
                mask=groups==k
                if mask.any():
                    new.append(F.normalize(vals[mask].mean(0),dim=0))
                else:
                    ix=(vals@centers.T).max(1).values.argmin()
                    new.append(vals[ix])
            updated=torch.stack(new)
            if torch.allclose(updated,centers,atol=1e-5):
                break
            centers=updated
        self.centers=centers
        return self

    def predict(self,data):
        return (F.normalize(data) @ self.centers.T).argmax(1).cpu().numpy()
