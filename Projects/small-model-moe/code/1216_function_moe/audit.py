"""Independent CPU replay of primary arms and literal enumeration of mixed-code MAP."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import expit, softmax
import torch
from task import ROOT, dataset, write_json, sha
from stress_data import CODES, encode


def check(actual, expected):
    assert abs(float(actual) - float(expected)) < 1e-9, (actual, expected)


def state(folder, name):
    p = folder / name / 's64.pt'
    return torch.load(p, map_location='cpu', weights_only=False)


def replay(row):
    seed, case, k = (row[x] for x in ('seed', 'case', 'k'))
    stress = case in ['rewire', 'majority', 'random']
    stage = 'confirm02' if stress else 'confirm01'
    data = 'stress_inputs' if stress else 'inputs'
    root = ROOT/stage/f'{seed}_{case}_{k}'
    source = dataset(seed, case, 'train', data)
    test = dataset(seed, case, 'test', data)
    output = dict(seed=seed, case=case, k=k)
    with np.load(root/'predictions.npz') as f:
        public = f['public']
        ids = f['ids']
        primary = f['route']
        assert (f['prediction'] == test['y']).all() if case == 'rewire' else True
    trainj = source['j'][:, :k]
    trainy = source['y'][:, :k]
    actual = np.array([np.bincount(trainy[trainj == j], minlength=len(set(test['base']))).argmax()
                       for j in range(len(public))])
    assert np.array_equal(actual, public)
    c, t = np.where(test['y'] != test['base'][test['j']])
    u = public[test['j'][c, t]]
    a = test['y'][c, t]
    if stress:
        assert not np.intersect1d(trainj[test['g'] != 0], test['hold']).size
        assert not np.intersect1d(trainj[ids >= 0], test['hold']).size
        assert (public == test['base']).all()
        support = dataset(seed, case, 'support', data)
        query = dataset(seed, case, 'query', data)
        assert not np.intersect1d(support['j'], query['j']).size
    else:
        assert not np.any(test['base'][trainj][:, :, None] == test['base'][test['j']][:, None, :])
    for name in ['group', 'soft', 'shuffle', 'top2']:
        s = state(root, name)
        assert s['step'] == 64 and s['tokens'] == trainy.size*64
        assert s['train_hash'] == sha(ROOT/data/f'{seed}_{case}_train.npz')
        assert np.array_equal(public, s['public'])
        m = s['model']
        raw = m['router'].numpy()
        if not stress:
            ops = np.concatenate((m['bypass'].numpy()[None], softmax(m['ops'].numpy(), axis=-1)))
            pred = ops[raw.argmax(-1)[c], u].argmax(-1)
            check((pred == a).mean(), row['results'][name]['tail'])
            if name == 'group':
                assert np.array_equal(raw.argmax(1)-1, primary)
            continue
        gate = np.where(ids >= 0, raw.argmax(1), -1)
        W = m['delta'].numpy() + 2 * np.eye(8)
        logits = np.einsum('vd,edb->evb', CODES, W)
        hard = encode(logits)
        pred = np.where(gate[c] >= 0, hard[gate[c], u], u)
        check((pred == a).mean(), row['results'][name]['tail'])
        if case in ['rewire', 'majority']:
            # For every expert and input code, enumerate the probability of each full output code.
            # log P(code)=sum_b z_b*(code_b>0) - softplus(z_b).
            p = np.exp(logits @ (CODES > 0).astype(float).T - np.logaddexp(logits, 0).sum(-1, keepdims=True))
            assert np.allclose(p.sum(-1), 1)
            w = softmax(raw.astype(float), axis=-1)
            if name != 'soft':
                keep = torch.topk(m['router'], min(2, len(W)), dim=1).indices.numpy()
                mask = np.zeros_like(w)
                np.put_along_axis(mask, keep, 1, axis=1)
                w *= mask
                w /= w.sum(1, keepdims=True)
            mixed = np.einsum('ne,env->nv', w[c], p[:, u, :])
            output[name + '_mixed'] = float((np.where(ids[c] < 0, u, mixed.argmax(1)) == a).mean())
        if name != 'group':
            continue
        assert np.array_equal(gate, primary)
        z = public[support['j'][:, :2]]
        yy = support['y'][:, :2]
        prob = expit(logits[:, z] * CODES[yy][None]).prod((2, 3))
        route = np.where((z == yy).all(1), -1, prob.argmax(0))
        query_u = public[query['j']]
        reply = np.where(route[:, None] >= 0, hard[route[:, None], query_u], query_u)
        mask = query['y'] != query['base'][query['j']]
        check((reply[mask] == query['y'][mask]).mean(), row['fresh']['group_2']['tail'])
        output['new_denominator'] = int(mask.sum())
        output['new_correct'] = int((reply[mask] == query['y'][mask]).sum())
        if case == 'rewire':
            output.update(bits=0, right_bits=0, exhaustive=0, routes=[])
            for g in range(1, 5):
                choice = np.bincount(gate[test['g'] == g] + 1).argmax()-1
                assert choice >= 0
                truth = CODES[test['table'][g]]
                src = CODES.T @ truth / 256.
                assert (abs(src).sum(0) == 1).all()
                changed = (np.eye(8) != src).any(0)
                pick = abs(W[choice]).argmax(0)
                found = np.zeros_like(src)
                found[pick, np.arange(8)] = np.sign(W[choice][pick, np.arange(8)])
                output['bits'] += int(changed.sum())
                output['right_bits'] += int((src[:, changed] == found[:, changed]).all(0).sum())
                output['exhaustive'] += int((hard[choice] == test['table'][g]).sum())
                output['routes'].append(int(choice+1))
    return output


if __name__ == '__main__':
    rows = [r for stage in ('confirm01', 'confirm02')
            for r in json.loads((ROOT/stage/'results.json').read_text()) if r['k'] == 4]
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = list(pool.map(replay, rows))
    write_json(ROOT / 'audit.json', out)
    print('audited', len(out), 'world settings x 4 checkpoints')
    for case in ['rewire', 'majority']:
        group = [r for r in out if r['case'] == case]
        print(case, {k: (sum(r[k] for r in group) if not k.endswith('mixed') else np.mean([r[k] for r in group]))
                     for k in group[0] if k not in ('seed','case','k','routes')})
