"""Gate-triggered frozen circuit intervention and paired same-layer controls."""
import argparse
from collections import defaultdict
import json
import math

import numpy as np
import torch

from frozen import Replay, append
from proof_cases import BASE, OUT, content, save_csv
from measure import metric, load
from spectra import Circuit


SCALES = (1.25,1.5,2.0)


def spectral_output_hooks(replay, circuit, selection, jobs, spec, query):
    layers = defaultdict(list)
    for coord in selection['crossfit_heads']:
        layers[coord[0]].append(coord[1])
    hooks = []
    direction = spec['spec']
    for layer, heads in layers.items():
        module = replay.modules[layer]
        dims = module.head_dim
        snapshot = {}
        if spec['operator']=='QK':
            def input_hook(mod,args,kwargs,snapshot=snapshot):
                snapshot.update(x=kwargs['hidden_states'],rope=kwargs['position_embeddings'])
            hooks.append(module.register_forward_pre_hook(input_hook,with_kwargs=True))
        def output_hook(mod,args,out,layer=layer,heads=heads,dims=dims,module=module,snapshot=snapshot):
            updates = torch.zeros_like(out[:,query],dtype=torch.float32)
            for h in heads:
                wk,wo,qk_dirs,ov_dirs = circuit.bases(layer,h)
                if spec['operator']=='OV':
                    basis_pair = ov_dirs
                    write = args[0][:,query,h*dims:(h+1)*dims].float() @ wo.T
                    def project_delta(b,rows,scale):
                        original = write[rows]
                        top = (original @ b) @ b.T
                        semantic = top if direction=='top' else original-top
                        return (scale-1)*semantic+(1/scale-1)*(original-semantic)
                else:
                    basis_pair = qk_dirs
                    x = snapshot['x'][:,:query+1]
                    qraw = module.q_proj(x).reshape(len(x),query+1,-1,dims*(1+replay.gated))[:,:,h]
                    gate = 1.
                    if replay.gated:
                        qraw,gate_ = qraw.chunk(2,dim=-1)
                        gate = gate_[:,query].float().sigmoid()
                    g = h//module.num_key_value_groups
                    kraw = module.k_proj(x).reshape(len(x),query+1,-1,dims)[:,:,g]
                    value = module.v_proj(x).reshape(len(x),query+1,-1,dims)[:,:,g].float()
                    cos,sin = (a[:,:query+1] for a in snapshot['rope'])
                    q,k = replay.rotate(module.q_norm(qraw)[:,None],module.k_norm(kraw)[:,None],cos,sin)
                    q = q[:,0,query,None].float()
                    native = (q*k[:,0].float()).sum(-1)*module.scaling
                    eps = module.k_norm.eps if replay.gated else module.k_norm.variance_epsilon
                    norm = torch.rsqrt(kraw.float().square().mean(-1,keepdim=True)+eps)
                    weights = module.k_norm.weight.float()+int(replay.gated)
                    def project_delta(b,rows,scale):
                        xx = x[rows].float()
                        raw = (((xx@b)@b.T)@wk.T)*norm[rows]*weights
                        _,key = replay.rotate(torch.zeros_like(raw)[:,None],raw[:,None],cos[rows],sin[rows])
                        top = (q[rows]*key[:,0].float()).sum(-1)*module.scaling
                        current = native[rows]
                        semantic = top if direction=='top' else current-top
                        difference = (scale-1)*semantic + (1/scale-1)*(current-semantic)
                        difference[:,0] = 0
                        return difference
                rank = math.ceil(basis_pair[0].shape[1]*spec['cut']/100)
                b,r = (basis[:,:rank] for basis in basis_pair)
                for k,(group,scale) in enumerate(jobs):
                    rows = slice(2*k,2*k+2)
                    d_native = project_delta(b,rows,scale)
                    delta = d_native
                    if group=='same_rank_random':
                        delta = project_delta(r,rows,scale)
                        delta = delta*(d_native.norm(dim=1,keepdim=True)/delta.norm(dim=1,keepdim=True).clamp_min(1e-8))
                    if spec['operator']=='QK':
                        shifted = native[rows]+delta
                        diff = shifted.softmax(-1)-native[rows].softmax(-1)
                        ag = gate[rows] if replay.gated else gate
                        delta = ((diff[:,:,None]*value[rows]).sum(1)*ag) @ wo.T
                    updates[rows] += delta
            result = out.clone()
            result[:,query] = (result[:,query].float()+updates).to(out.dtype)
            return result
        hooks.append(module.o_proj.register_forward_hook(output_hook))
    return hooks


@torch.inference_mode()
def run(model, branch, exploratory=False):
    decisions = json.loads((OUT/'gate2_decision.json').read_text())
    if decisions[model]['branch'] != branch and not exploratory:
        raise ValueError(f'inactive branch {model}/{branch}')
    if branch not in ('2A','2B'):
        raise ValueError('rescue run requires a spectral or whole-head branch')
    replay = Replay(model)
    circuit = Circuit(replay)
    assigns = {r['id']:r for r in content(OUT/'head_assignments.jsonl') if r['model']==model}
    target = OUT / f'rescue_{model}.jsonl'
    cases = [c for c in content(OUT/'proofwriter_verified.jsonl') if c['group']=='wrong']
    seen = {r['id'] for r in load(target)}
    with target.open('a') as handle:
        for case in cases:
            if case['id'] in seen:
                continue
            orig, state = replay.baseline(case,True)
            ids, pos, _, div, cache, *_ = state
            selected = assigns[case['id']]
            ctrl = 'same_rank_random' if branch=='2A' else 'same_layer_control'
            jobs = [(g,s) for g in ('crossfit_heads',ctrl) for s in SCALES]
            if branch=='2A':
                hooks = spectral_output_hooks(replay,circuit,selected,jobs,
                                              decisions[model]['spectral_direction'],div-1)
            else:
                hooks = []
                by_layer = defaultdict(list)
                for job,(group,scale) in enumerate(jobs):
                    for layer,head in selected[group]:
                        by_layer[layer].append((job,head,scale))
                for layer, patches in by_layer.items():
                    mod = replay.modules[layer]
                    d = mod.head_dim
                    def hook(mod,args,d=d,patches=patches):
                        x = args[0].clone()
                        for job,h,scale in patches:
                            x[2*job:2*job+2,1:,h*d:(h+1)*d] *= scale
                        return (x,)
                    hooks.append(mod.o_proj.register_forward_pre_hook(hook))
            try:
                values, probs = replay.evaluate(ids[0].repeat(len(jobs),1),pos[0],
                                               torch.arange(2).repeat(len(jobs)),div,case['gold'])
            finally:
                for hook in hooks:
                    hook.remove()
            orig_prob = orig['conditions']['orig']
            results = []
            for j,(g,s) in enumerate(jobs):
                index = case['gold']
                score = values[2*j+index]-values[2*j+1-index]
                results.append(dict(group=g,scale=s,delta=score,relative_gold=1/(1+math.exp(-score)),
                                    candidate_logp=values[2*j:2*j+2],
                                    decision_probs=probs[2*j:2*j+2]))
            append(handle,dict(id=case['id'], family=case['family'], model=model, orig=orig_prob,
                               token=orig['decision_tokens'], results=results,
                               heads={g:selected[g] for g,_ in jobs if g in selected},
                               branch=branch, exploratory=exploratory))
            print(model,case['id'],len(results),flush=True)


def analyze():
    import csv
    stats, raw = [], []
    type_map = {}
    with (OUT/'premise_sensitivity.csv').open() as fp:
        for r in csv.DictReader(fp):
            type_map[r['id'],r['model']] = r['type']
    for m in BASE:
        data = load(OUT/f'rescue_{m}.jsonl')
        if not data:
            continue
        paired = defaultdict(list)
        for row in data:
            lookup = {(r['group'],r['scale']):r for r in row['results']}
            before = row['orig']['delta']
            status = type_map[row['id'],m]
            for scale in SCALES:
                ctrl = 'same_rank_random' if row['branch']=='2A' else 'same_layer_control'
                a,b = [lookup[group,scale] for group in ('crossfit_heads',ctrl)]
                for result in (a,b):
                    raw.append(dict(model=m,id=row['id'],family=row['family'],type=status,orig_delta=before,
                                    orig_relative_gold=row['orig']['relative_gold'],**result))
                if before < 0:
                    for scope in ('all',status):
                        paired[scale,scope].append((row['family'],a['delta']-before,b['delta']-before,
                                                    int(a['delta']>0),int(b['delta']>0)))
        for (scale,group),rows in paired.items():
            family,core,random,flips,control_flips = zip(*rows)
            for key,v in [('core_delta_gain',core),('random_delta_gain',random),
                          ('core_minus_random_delta_gain',np.array(core)-np.array(random)),
                          ('core_flip_rate',flips),('random_flip_rate',control_flips),
                          ('core_minus_random_flip_rate',np.array(flips)-np.array(control_flips))]:
                metric(stats,key,v,list(family),model=m,scale=scale,group=group,flips=sum(flips),
                       random_flips=sum(control_flips),exploratory=data[0]['exploratory'],
                       branch=data[0]['branch'])
    save_csv(OUT/'rescue_paired.csv',stats)
    save_csv(OUT/'rescue_raw.csv',raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model',choices=[*BASE,'analyze'])
    p.add_argument('--branch',choices=['2A','2B'],default='2B')
    p.add_argument('--exploratory',action='store_true')
    opts = p.parse_args()
    analyze() if opts.model=='analyze' else run(opts.model,opts.branch,opts.exploratory)

if __name__=='__main__':
    main()
