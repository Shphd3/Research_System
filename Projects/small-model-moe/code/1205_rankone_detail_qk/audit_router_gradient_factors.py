"""Separate input and backward-error similarity in the existing gradient audit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_detail_ablation import Replay
from audit_k_common import load_checkpoint
from audit_router_coherence import RANDOMIZATIONS, consistency, gradient_factors, labels, observe
from audit_sae_features import CONTEXT, EXPERTS, LAYERS, evaluation_counts, rows_csv
from paired_readout import load_eval

MODES = (("native",LAYERS),("shared_query",(5,)))


@torch.no_grad()
def moments(x, error, membership):
    a,b=(v.transpose(1,2).reshape(-1,CONTEXT) for v in membership.unbind(dim=1))
    forward=F.normalize(x[0].float(),dim=-1)@F.normalize(x[1].float(),dim=-1).T
    backward=F.normalize(error[0].float(),dim=-1)@F.normalize(error[1].float(),dim=-1).T
    values=[(a*(b@v.T)).sum(1) for v in (forward,backward,forward*backward)]
    values.append(a.sum(1)*b.sum(1))
    return torch.stack(values,dim=-1).reshape(RANDOMIZATIONS+1,EXPERTS,4).double().cpu().numpy()


def contributions(observed):
    terms = observed[..., :3]/observed[...,3:4]
    xf,xb,joint=np.moveaxis(terms,-1,0)
    cov=joint-xf*xb
    return np.stack((xf,xb,joint,cov),axis=-1)


def summarize(all_data):
    result=[]
    p=len(next(iter(all_data.values())))
    draws=np.random.default_rng(71).multinomial(p,np.full(p,1/p),size=2000)
    for (mode,layer),stats in all_data.items():
        pooled=stats.sum(axis=-2)
        resampled=(draws@pooled.reshape(p,-1)).reshape(2000,*pooled.shape[1:])
        for j,scope in enumerate(("overall","SAE_D01")):
            point=contributions(pooled[:,j].sum(axis=0))
            boot=contributions(resampled[:,j])
            compare=boot[:,0]-boot[:,1:].mean(axis=1)
            checks=np.quantile(compare,[.025,.975],axis=0)
            for k,term in enumerate(("input","backward_error","combined_gradient","covariance")):
                raw=point[0,k]
                null=point[1:,k].mean()
                result.append(dict(basis=mode,layer=layer,scope=scope,term=term,
                    actual=raw,random=null,delta=raw-null,ci_low=checks[0,k],ci_high=checks[1,k]))
    return result


def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    model,cfg,_,sha=load_checkpoint(args.config,args.checkpoint,args.out)
    model.requires_grad_(False)
    raw,sparse,bins=load_eval(cfg)
    prior=np.load(args.previous)
    pairs=prior["sequence_pairs"]
    data={(mode,layer):np.zeros((len(pairs),2,RANDOMIZATIONS+1,EXPERTS,4)) for mode,layers in MODES for layer in layers}
    for i,seq in enumerate(pairs):
        idx=seq[:,None]*CONTEXT+np.arange(CONTEXT)
        tail_np=evaluation_counts(sparse,bins,idx)
        tail=torch.as_tensor(tail_np,device="cuda",dtype=torch.float32)
        x=torch.as_tensor(raw[idx],device="cuda")
        y=torch.as_tensor(raw[idx+1],device="cuda")
        with torch.no_grad(),torch.autocast("cuda",torch.bfloat16):
            replay=Replay(model,x)
        for mode,layer_indices in MODES:
            with torch.autocast("cuda",torch.bfloat16),observe(model,layer_indices,mode=="shared_query") as captured:
                if mode=="native":
                    hidden=model.forward_features(x)[1]
                    torch.testing.assert_close(hidden.detach(),replay.clean,atol=0,rtol=0)
                else:
                    stage=replay.prefix[5]
                    for block in model.layers[5:]:
                        stage=replay.block(block,stage)
                    hidden=model.norm(stage)
            _,errors=gradient_factors(hidden,model,y,tail,captured)
            for layer in layer_indices:
                vectors,_,routes=captured[layer]
                assignments=labels(routes.cpu().numpy(),tail_np,[319,i,layer])
                mask=F.one_hot(assignments,EXPERTS).float()
                for j,weights in enumerate((torch.ones_like(tail),tail)):
                    measured=moments(vectors,errors[j][layer],mask*weights[None,:,:,None])
                    if i==0:
                        one_probe=consistency(vectors,errors[j][layer],assignments,weights)
                        np.testing.assert_allclose(measured[...,2],one_probe[...,0],rtol=1e-6,atol=1e-7)
                    data[mode,layer][i,j]=measured
            del hidden,captured,errors
        if i==0 or (i+1)%16==0:
            print(f"Gradient factors {i+1}/{len(pairs)}",flush=True)
    earlier=prior["data"]
    replay_drift = {}
    for (mode,layer),value in data.items():
        reference=earlier[:,int(mode=="shared_query"),LAYERS.index(layer)]
        np.testing.assert_array_equal(value[...,3],reference[...,3])
        summed=value.sum(axis=(0,3))
        check=reference.sum(axis=(0,3))
        refreshed=summed[...,2]/summed[...,3]
        archive=check[...,0]/check[...,3]
        delta=(refreshed[:,0]-refreshed[:,1:].mean(1))-(archive[:,0]-archive[:,1:].mean(1))
        replay_drift[f"{mode}_L{layer}"] = delta.tolist()
    np.savez_compressed(args.out/"gradient_factor_moments.npz",
                        **{f"{basis}_L{layer}":v for (basis,layer),v in data.items()})
    rows=summarize(data)
    rows_csv(args.out/"gradient_factors.csv",rows)
    (args.out/"gradient_factors.json").write_text(json.dumps(dict(status="PASS",checkpoint_sha256=sha,
        pairs=len(pairs),same_run_gradient_product_reproduced=True,
        effect_replay_drift=replay_drift,rows=rows),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint","out","previous"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
