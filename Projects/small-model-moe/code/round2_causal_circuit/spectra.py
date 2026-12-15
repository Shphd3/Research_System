"""Causal patches within static headwise QK and OV singular subspaces."""
import argparse
from collections import defaultdict
import math

import numpy as np
import torch

from proof_cases import BASE, OUT, content
from frozen import Replay, append


CUTS = (10, 20, 30)


class Circuit:
    def __init__(self, replay):
        self.replay = replay
        self.factor = {}

    def bases(self, layer, h):
        key = layer, h
        if key not in self.factor:
            m = self.replay.modules[layer]
            d = m.head_dim
            g = h // m.num_key_value_groups
            wq = m.q_proj.weight.reshape(-1, d*(1+self.replay.gated), m.q_proj.in_features)[h, :d].float()
            wk = m.k_proj.weight[g*d:(g+1)*d].float()
            wv = m.v_proj.weight[g*d:(g+1)*d].float()
            wo = m.o_proj.weight[:,h*d:(h+1)*d].float()

            def left_right(a, b):
                qa, ra = torch.linalg.qr(a)
                qb, rb = torch.linalg.qr(b)
                u, s, vh = torch.linalg.svd(ra @ rb.T, full_matrices=False)
                rank = int((s > s[0]*1e-6).sum())
                return qa @ u[:, :rank], qb @ vh[:rank].T

            _, qkr = left_right(wq.T, wk.T)
            ovl, _ = left_right(wo, wv.T)
            rng = torch.Generator(device='cuda').manual_seed(3001 + 137*layer + h)
            def random_basis(basis):
                d = basis.shape[1]
                rot, _ = torch.linalg.qr(torch.randn(d, d, device='cuda', generator=rng))
                return basis @ rot
            self.factor[key] = wk, wo, (qkr, random_basis(qkr)), (ovl, random_basis(ovl))
        return self.factor[key]

    def perturbations(self, layer, h, state, case, cuts=CUTS):
        wk, wo, qks, ovs = self.bases(layer, h)
        m = self.replay.modules[layer]
        d = m.head_dim
        group = h // m.num_key_value_groups
        _, _, _, div, outs, inputs, rots = state
        j = div-1
        x = inputs[layer][:4, :div]
        sampled = outs[layer][:4,j,h*d:(h+1)*d].float()
        order = [2,3,0,1]
        baseline_write = sampled @ wo.T
        full_delta = baseline_write[order] - baseline_write
        gate = 1.
        q_and_gate = m.q_proj(x).reshape(4, div, -1, d*(1+self.replay.gated))[:,:,h]
        if self.replay.gated:
            qraw, raw_gate = q_and_gate.chunk(2, dim=-1)
            gate = raw_gate[:,j].float().sigmoid()
        else:
            qraw = q_and_gate
        kraw = m.k_proj(x).reshape(4, div, -1, d)[:,:,group]
        value = m.v_proj(x).reshape(4, div, -1, d)[:,:,group].float()
        cos, sin = (x[:4,:div] for x in rots[layer])

        def rotate(q, k):
            qr, kr = self.replay.rotate(q[:,None], k[:,None], cos, sin)
            return qr[:,0], kr[:,0]

        query, keys = rotate(m.q_norm(qraw), m.k_norm(kraw))
        logits = (query[:,j,None].float() * keys.float()).sum(-1) * m.scaling
        native = logits.softmax(-1)
        predicted = (native[:,:,None] * value).sum(1)*gate
        audit = float((predicted-sampled).norm()/sampled.norm().clamp_min(1e-8))

        # Transport K only at the exact edited span. All Q, V, and gates stay native.
        left, right = case['premise']['tokens'][self.replay.name]
        if right >= div:
            return []
        xdiff = x[order,left:right].float() - x[:,left:right].float()
        variance_eps = m.k_norm.eps if self.replay.gated else m.k_norm.variance_epsilon
        denom = torch.rsqrt(kraw.float().square().mean(-1,keepdim=True) + variance_eps)
        gains = m.k_norm.weight.float()+int(self.replay.gated)

        def score_change(part):
            raw = (part @ wk.T) * gains * denom[:,left:right]
            zeros = torch.zeros(4,div,d,device='cuda')
            zeros[:,left:right] = raw
            _, newk = rotate(zeros, zeros)
            return (query[:,j,None].float() * newk.float()).sum(-1) * m.scaling

        def matched(x, ref):
            norm = x.norm(dim=1, keepdim=True)
            return x * (ref.norm(dim=1, keepdim=True) / norm.clamp_min(1e-8))

        def project(v, basis):
            return (v@basis)@basis.T

        def writes(change):
            shifted = (logits+change).softmax(-1)
            return ((shifted-native)[:,:,None]*value).sum(1)*gate @ wo.T

        def diag(change):
            p = (logits[:,1:]+change[:,1:]).softmax(-1)
            return float(p[0,left-1:right-1].mean())

        results = []
        qzero = torch.zeros_like(logits)
        for op, basis_pair in [('QK', qks), ('OV', ovs)]:
            results.append((op, 0, 'full', 'native', writes(score_change(xdiff)) if op == 'QK' else full_delta,
                            diag(qzero), audit))
            for cut in cuts:
                native_b, random_b = basis_pair
                rank = math.ceil(native_b.shape[1]*cut/100)
                for spec, sl in [('top', slice(None,rank)), ('rest',slice(rank,None))]:
                    if op == 'QK':
                        effect = score_change(project(xdiff, native_b[:,sl]))
                        ctrl = matched(score_change(project(xdiff, random_b[:,sl])), effect)
                        a, b = writes(effect), writes(ctrl)
                        pa, pb = diag(effect), diag(ctrl)
                    else:
                        a = project(full_delta, native_b[:,sl])
                        b = matched(project(full_delta, random_b[:,sl]), a)
                        pa = pb = None
                    results.extend(((op,cut,spec,'spectrum',a,pa,audit),
                                    (op,cut,spec,'random',b,pb,audit)))
        return results

    def run(self, case, state, coords, batch, joint=False):
        jobs = defaultdict(list)
        ids, pos, _, div, *_ = state
        for layer, head in coords:
            for op, k, spec, control, write, mass, err in self.perturbations(layer, head, state, case):
                coordinate = (-1, -1) if joint else (layer, head)
                jobs[(*coordinate, op, k, spec, control)].append((layer, head, write, mass, err))
        jobs = list(jobs.items())
        rows = []
        for start in range(0,len(jobs),batch):
            selected = jobs[start:start+batch]
            groups = defaultdict(list)
            for p, (_, pieces) in enumerate(selected):
                for layer in {piece[0] for piece in pieces}:
                    writes = [piece[2] for piece in pieces if piece[0] == layer]
                    groups[layer].append((p, torch.stack(writes).sum(0)))
            hooks = []
            for layer, todo in groups.items():
                offsets = torch.tensor([[4*p+i for i in range(4)] for p,_ in todo],device='cuda').flatten()
                delta = torch.cat([write for p,write in todo])
                def hook(module,args,res,offsets=offsets,delta=delta):
                    out = res.clone()
                    out[offsets,div-1] = (out[offsets,div-1].float()+delta).to(out.dtype)
                    return out
                hooks.append(self.replay.modules[layer].o_proj.register_forward_hook(hook))
            try:
                value = self.replay.evaluate(ids[:2].flatten(0,1).repeat(len(selected),1),
                                             [p for pair in pos[:2] for p in pair],torch.arange(4).repeat(len(selected)),
                                             None,case['gold'])
            finally:
                for hook in hooks:
                    hook.remove()
            for i, ((l,h,op,k,spec,ctrl), pieces) in enumerate(selected):
                masses = [piece[3] for piece in pieces if piece[3] is not None]
                rows.append(dict(layer=l,head=h,operator=op,cut=k,spec=spec,direction_type=ctrl,
                                 orig_donor_flip=value[2*i],flip_donor_orig=value[2*i+1],
                                 write_energy=sum(float(piece[2].square().sum()) for piece in pieces),
                                 edited_span_attn=float(np.mean(masses)) if masses else None,
                                 replay_error=max(piece[4] for piece in pieces),
                                 source_heads=[list(piece[:2]) for piece in pieces]))
        return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('model',choices=BASE)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--joint',action='store_true')
    args = p.parse_args()
    replay = Replay(args.model)
    circuit = Circuit(replay)
    assignments = {r['id']:r for r in content(OUT/'head_assignments.jsonl') if r['model']==args.model}
    cases = content(OUT/'proofwriter_verified.jsonl')
    path = OUT/f'spectral_verified_{args.model}.jsonl'
    seen = {r['id'] for r in content(path)} if path.exists() else set()
    with path.open('a') as log:
        for n,case in enumerate(cases):
            chosen = assignments.get(case['id'])
            if not chosen or case['id'] in seen:
                continue
            row,state = replay.baseline(case,True)
            row['spectra'] = circuit.run(case,state,chosen['crossfit_heads'],args.batch,args.joint)
            append(log,row)
            print(args.model,n+1,len(cases),case['id'],len(row['spectra']),flush=True)
            if args.limit:
                args.limit-=1
                if args.limit==0:
                    break

if __name__=='__main__':
    main()
