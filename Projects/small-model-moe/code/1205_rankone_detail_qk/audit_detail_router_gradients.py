"""Measure frozen NTP, weighted SAE and balance gradients for the Q router."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_k_common import corpus_loss, load_checkpoint


def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    model, cfg, _, identity = load_checkpoint(args.config,args.checkpoint,args.out)
    model.requires_grad_(False)
    positions = tuple(model.detail_layers)
    parameters = []
    auxiliary = {}
    for index in positions:
        site = model.layers[index].self_attn
        parameter = site.q_side.encoder.weight
        parameter.requires_grad_(True)
        parameters.append(parameter)
        origin = site.forward

        def audit_forward(x, cos, sin, *, valid=None, layer=index, forward=origin):
            result = forward(x, cos, sin, valid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device))
            auxiliary[layer] = result[2][:2]
            return result

        site.forward = audit_forward
    tokens = np.load(cfg["evaluation"]["token_file"],mmap_mode="r")
    n=512
    batches=np.random.default_rng(19).choice(1024,size=(8,2),replace=False)
    records=[]
    for sequences in batches:
        auxiliary.clear()
        keys = sequences[:,None]*2048 + np.arange(n)
        x = torch.as_tensor(tokens[keys],device="cuda")
        y = torch.as_tensor(tokens[keys+1],device="cuda")
        with torch.autocast("cuda",torch.bfloat16):
            hidden=model.forward_features(x)[1]
            ntp=corpus_loss(model,hidden,y).mean()
            rec,bal=zip(*(auxiliary[i] for i in positions))
            rec=torch.stack(rec).mean()*cfg["detail_qk"]["reconstruction_weight"]/y.numel()
            bal=torch.stack(bal).mean()*cfg["detail_qk"]["balance_weight"]/y.numel()
        gradients = [torch.autograd.grad(metric,parameters,retain_graph=group<2)
                     for group,metric in enumerate((ntp,rec,bal))]
        for layer,g,gr,gb in zip(positions,*gradients):
            g,gr,gb = [v.float().flatten() for v in (g,gr,gb)]
            total=gr+gb
            mag=[float(v.norm()) for v in (g,gr,gb,total)]
            cos=float(torch.dot(g,total)/(g.norm()*total.norm()).clamp_min(1e-20))
            records.append(dict(layer=layer,seq_ids=sequences.tolist(),ntp_norm=mag[0],
                reconstruction_weighted_norm=mag[1],balance_weighted_norm=mag[2],
                auxiliary_sum_norm=mag[3],ratio_aux_to_ntp=mag[3]/max(1e-20,mag[0]),cosine_ntp_aux=cos))
    result={"status":"PASS","checkpoint_sha256":identity,"tokens":int(batches.size*n),
            "context":n,"detail_mix":{str(i):float(model.layers[i].self_attn.mix_logit.sigmoid()) for i in positions},
            "samples":records}
    (args.out/"gradient_probe.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({str(i):{"aux_over_ntp":float(np.median([r['ratio_aux_to_ntp'] for r in records if r['layer']==i])),
                             "cosine":float(np.median([r['cosine_ntp_aux'] for r in records if r['layer']==i]))}
                      for i in positions}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint","out"):
        p.add_argument("--"+name,required=True,type=Path)
    run(p.parse_args())
