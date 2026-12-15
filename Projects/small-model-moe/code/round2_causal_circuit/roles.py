"""Check static spectral role differences at identical query-to-key token distances."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from proof_cases import BASE, OUT, content, save_csv
from frozen import Replay, append
from measure import load, metric
from spectra import Circuit, CUTS
from spectral_attention import FUNCTION_WORDS


def role_values(replay, circuit, case, state, layer, head):
    wk,wo,(qkr,_),(ovl,_) = circuit.bases(layer,head)
    mod = replay.modules[layer]
    d = mod.head_dim
    g = head//mod.num_key_value_groups
    _,_,enc,div,cap,inputs,rots = state
    x = inputs[layer][:1,:div]
    cos,sin = (y[:1,:div] for y in rots[layer])
    qraw = mod.q_proj(x).reshape(1,div,-1,d*(1+replay.gated))[:,:,head,:d]
    kraw = mod.k_proj(x).reshape(1,div,-1,d)[:,:,g]
    v = mod.v_proj(x).reshape(1,div,-1,d)[0,:,g].float() @ wo.T
    gain = mod.k_norm.weight.float()+int(replay.gated)
    eps = mod.k_norm.eps if replay.gated else mod.k_norm.variance_epsilon
    scale = torch.rsqrt(kraw.float().square().mean(-1,keepdim=True)+eps)
    q,k = replay.rotate(mod.q_norm(qraw)[:,None],mod.k_norm(kraw)[:,None],cos,sin)
    logits = (k[0,0].float()*q[0,0,-1].float()).sum(-1)*mod.scaling
    positions = list(range(1,div))
    p = logits[1:].softmax(0)
    function = set(t for t in positions if enc[0][0].tokens[t].strip('Ġ▁').casefold() in FUNCTION_WORDS)
    left,right = case['premise']['tokens'][replay.name]
    semantic = set(range(left,right))
    for cut in CUTS:
        r = int(np.ceil(qkr.shape[1]*cut/100))
        b = qkr[:,:r]
        keytop = ((x.float()@b)@b.T) @ wk.T * scale * gain
        _,k_top = replay.rotate(torch.zeros_like(keytop)[:,None],keytop[:,None],cos,sin)
        score = (k_top[0,0].float()*q[0,0,-1].float()).sum(-1)*mod.scaling
        score = score[1:]
        rest = logits[1:]-score
        # Ablate only the key being diagnosed, keeping the native denominator
        # at the remaining positions. Full native Q and all rotary phases retained.
        def post_ablated(v):
            weight = (-v).clamp(-50,50).exp()
            return p*weight/(1-p+p*weight).clamp_min(1e-12)
        qk_value = (p-post_ablated(score)).abs()-(p-post_ablated(rest)).abs()
        r = int(np.ceil(ovl.shape[1]*cut/100))
        b = ovl[:,:r]
        ov_value = (v@b).square().sum(-1) / v.square().sum(-1).clamp_min(1e-12)
        for t in sorted(semantic|function):
            if t <= 0 or t >= div:
                continue
            token_type = 'semantic' if t in semantic else 'function'
            yield (cut,div-1-t,token_type,float(qk_value[t-1]),float(ov_value[t]))


@torch.inference_mode()
def run(model):
    replay = Replay(model)
    circuit = Circuit(replay)
    assignments = {r['id']:r['crossfit_heads'] for r in content(OUT/'head_assignments.jsonl') if r['model']==model}
    path = OUT/f'roles_{model}.jsonl'
    done = {r['id'] for r in load(path)}
    with path.open('a') as handle:
        for case in content(OUT/'proofwriter_verified.jsonl'):
            if case['id'] not in assignments or case['id'] in done:
                continue
            stats,state = replay.baseline(case,True)
            buf = defaultdict(list)
            for l,h in assignments[case['id']]:
                for cut,dist,role,qk,ov in role_values(replay,circuit,case,state,l,h):
                    buf[cut,dist,role].append((qk,ov))
            append(handle,dict(id=case['id'],family=case['family'],depth=case['depth'],
                               roles=[dict(cut=c,dist=d,role=r,qk=float(np.mean(z,0)[0]),ov=float(np.mean(z,0)[1]))
                                      for (c,d,r),z in buf.items()]))
            print(model,case['id'],len(buf),flush=True)


def summarize():
    stats, raw = [], []
    for model in BASE:
        data = load(OUT/f'roles_{model}.jsonl')
        candidates = defaultdict(list)
        for ex in data:
            for r in ex['roles']:
                if r['role']=='function':
                    candidates[r['cut'],r['dist']].append((ex['id'],ex['family'],r))
        for ex in data:
            for r in ex['roles']:
                if r['role']!='semantic':
                    continue
                controls = [(identity,row) for identity,family,row in candidates[r['cut'],r['dist']]
                            if family!=ex['family']]
                if not controls:
                    continue
                raw.append(dict(model=model,id=ex['id'],family=ex['family'],cut=r['cut'],dist=r['dist'],
                                n_control=len(controls),
                                qk_sem=r['qk'],qk_func=float(np.mean([x['qk'] for _,x in controls])),
                                ov_sem=r['ov'],ov_func=float(np.mean([x['ov'] for _,x in controls]))))
        for cut in CUTS:
            valid = [r for r in raw if r['model']==model and r['cut']==cut]
            grouped = defaultdict(list)
            for r in valid:
                grouped[r['family'],r['id']].append(r)
            for op in ('qk','ov'):
                for scope in ('all','local48'):
                    sel = [(f,[r for r in z if r['dist']<=48 or scope=='all']) for (f,_),z in grouped.items()]
                    sel = [(f,z) for f,z in sel if z]
                    y = [float(np.mean([r[f'{op}_func']-r[f'{op}_sem'] for r in z])) for f,z in sel]
                    metric(stats,'top_preference_function_minus_premise',y,[f for f,_ in sel],
                           model=model,operator=op.upper(),cut=cut,scope=scope)
    save_csv(OUT/'spectral_role_matches.csv',raw)
    save_csv(OUT/'spectral_role_bootstrap.csv',stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model',choices=[*BASE,'summarize'])
    a = p.parse_args()
    summarize() if a.model=='summarize' else run(a.model)

if __name__=='__main__':
    main()
