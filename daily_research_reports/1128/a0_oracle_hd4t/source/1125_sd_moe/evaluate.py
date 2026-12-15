"""Common frozen next-token EVAL plus mechanism diagnostics on fixed positions."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from dense_sae.checkpoint import _atomic_json_dump
from model import FIRST, SharedMoE, output_overlap

EXP = Path(__file__).resolve().parents[1]
EVAL = EXP / "20261109_atom_concentration_regularizer/data/EVAL_tokens.npy"
DEV = EVAL.with_name("DEV_tokens.npy")
EVAL_SHA = "bb17a867b6ec567da4dcae237bae2f576abff21d7a98eed06793644ca42d5097"
DEV_SHA = "46c480f6897c81c17ffaf8d5fd4c92bed299372f0934728c0953969e40a64a13"
BINS = EXP / "20261110_a5_gain_checks/data/EVAL_bin_weights.npy"
BINS_SHA = "3810f6bd413d841d3514d500dc4e9a23fb9ef7e1a96202915cd5574c923b4f99"
LENGTH = 2048
SEQUENCES = 1024


def batch(tokens, seq, device):
    starts = np.asarray(seq)[:, None] * LENGTH
    index = starts + np.arange(LENGTH)
    return (torch.as_tensor(tokens[index],device=device,dtype=torch.long),
            torch.as_tensor(tokens[index+1],device=device,dtype=torch.long))


def local_losses(model, x, y):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        _,h = model.forward_features(x)
        loss = torch.cat([F.cross_entropy(F.linear(a,model.output_weight).float(),b,reduction="none")
                          for a,b in zip(h.flatten(0,1).split(128),y.flatten().split(128))])
    return loss.reshape_as(x)


def entropy_rank(spectrum):
    p = spectrum.clamp_min(0)
    p = p[p>0]
    if not p.numel():
        return 0.0
    p = p/p.sum()
    return float((-(p*p.log()).sum()).exp())


def output_rank(x):
    if len(x)<2:
        return None
    x=x.float()
    x=x-x.mean(0)
    return entropy_rank(torch.linalg.eigvalsh((x.T @ x).double().cpu()).clamp_min(0))


def pair_stats(x,y,cx,cy):
    # The actual write covariance trace keeps amplitudes, signs and gate weights.
    cos=output_overlap(x,y)
    a,b=cx[:,None]*x,cy[:,None]*y
    uncentered=(a*b).sum(-1).mean()
    return dict(n=len(x),mean_cos=float(cos.mean()),mean_abs_cos=float(cos.abs().mean()),
                mean_cos_sq=float(cos.square().mean()),
                weighted_dot=float(uncentered),
                weighted_centered_cross_trace=float(uncentered-a.mean(0).dot(b.mean(0))),
                lhs_mean_norm_sq=float(a.square().sum(-1).mean()),
                rhs_mean_norm_sq=float(b.square().sum(-1).mean()))


@torch.no_grad()
def geometry(model,tokens,device,measure_rank=True):
    captures=[[] for _ in model.blocks[FIRST:]]
    handles=[]
    for i,block in enumerate(model.blocks[FIRST:]):
        def collect(m,args,_out,i=i):
            # Deterministically sample 1/4 of positions on 64 ordered sequences.
            flat=args[0].flatten(0,1)[::4]
            probability,chosen,weight=m.route(flat)
            if isinstance(m,SharedMoE):
                routed=m.dispatched(flat,chosen)
                shared=m.shared(flat).float()
                costs=(m.pair_costs(flat, probability+m.load_bias, chosen, shared, routed)[1]
                       if measure_rank else None)
            else:
                routed=flat.new_empty((len(flat),2,flat.shape[-1]))
                for j,expert in enumerate(m.experts):
                    rows,slots=torch.where(chosen==j)
                    routed[rows,slots]=expert(flat[rows]).to(routed.dtype)
                shared=costs=None
            captures[i].append(tuple(t.cpu() if t is not None else None for t in (
                chosen,weight,routed.float(),shared,costs)))
        handles.append(block.moe.register_forward_hook(collect))
    try:
        for s in range(0,64,2):
            x,_=batch(tokens,np.arange(0,1024,16)[s:s+2],device)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                model.forward_features(x)
    finally:
        for handle in handles: handle.remove()

    results={}
    for i,(block,capture) in enumerate(zip(model.blocks[FIRST:],captures),FIRST):
        chosen,gate,outputs=[torch.cat([part[j] for part in capture]) for j in range(3)]
        shared=torch.cat([part[3] for part in capture]) if capture[0][3] is not None else None
        a,b=outputs.unbind(1)
        res={"local_local":pair_stats(a,b,gate[:,0],gate[:,1])}
        if shared is not None:
            res["shared_local"] = pair_stats(shared.repeat_interleave(2,0),outputs.flatten(0,1),
                                              torch.ones(2*len(shared)),gate.flatten())
            if measure_rank:
                costs=torch.cat([part[4] for part in capture])
                hard=costs[:,0]
                excess=hard-costs.min(1).values
                res["hard_pair_overlap"] = dict(count=len(hard),mean_cost=float(hard.mean()),
                    mean_excess_vs_best_top3=float(excess.mean()),
                    fraction_best_or_tied=float((excess <= 1e-7).float().mean()))
        per_expert=[]
        both=outputs.flatten(0,1)
        actual=gate.flatten()[:,None]*both
        if measure_rank:
            mats=[]
            for j,expert in enumerate(block.moe.experts):
                matrix=expert.down.weight.detach().float()
                mats.append(matrix)
                live=actual[chosen.flatten()==j]
                per_expert.append(dict(id=j,n=len(live),output_cov_rank=output_rank(live.to(device)),
                    down_weight_rank=entropy_rank(torch.linalg.svdvals(matrix))))
            pooled=torch.cat(mats,dim=1)
            res.update(experts=per_expert,pooled_output_cov_rank=output_rank(actual.to(device)),
                       pooled_down_weight_rank=entropy_rank(torch.linalg.svdvals(pooled)),
                       combined_actual_write_cov_rank=output_rank(
                           (actual.view_as(outputs).sum(1) if shared is None
                            else shared+actual.view_as(outputs).sum(1)).to(device)))
            if shared is not None:
                res["shared_cov_rank"]=output_rank(shared.to(device))
                res["shared_down_rank"]=entropy_rank(torch.linalg.svdvals(block.moe.shared.down.weight.detach().float()))
        results[str(i)]=res
    return results


@torch.no_grad()
def evaluate_milestone(model,rank,device,run_dir,tokens,step,writer,diagnose=False,smoke=False):
    was=model.training
    model.eval()
    source=np.load(EVAL,mmap_mode="r")
    assert source.shape==(SEQUENCES*LENGTH+1,)
    world=dist.get_world_size()
    nseq=4 if smoke else SEQUENCES
    loss=torch.zeros((nseq,LENGTH),device=device)
    ids=np.arange(rank,nseq,world)
    for i in range(0,len(ids),2):
        seq=ids[i:i+2]
        x,y=batch(source,seq,device)
        loss[seq]=local_losses(model,x,y)
    dist.reduce(loss,dst=0)
    if rank==0:
        arr=loss.cpu().numpy()
        assert np.isfinite(arr).all()
        bins=np.load(BINS,mmap_mode="r")
        assert bins.shape==(SEQUENCES*LENGTH,10)
        arr_flat=arr.ravel()
        masks={"overall":np.ones(len(arr_flat)),
               "low":bins[:len(arr_flat),:3].sum(1),"high":bins[:len(arr_flat),7:].sum(1)}
        scores={key:dict(nll=float(np.average(arr_flat,weights=weight)),weight=int(weight.sum()))
                for key,weight in masks.items()}
        f=run_dir/f"positions_{step:06d}.npz"
        tmp=f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,loss=arr,nll=scores["overall"]["nll"],tokens=tokens,seq_ids=np.arange(nseq))
        tmp.replace(f)
        diag=geometry(model,source,device) if diagnose else None
        record=dict(step=step,tokens=tokens,positions=arr.size,partition="EVAL-smoke-prefix" if smoke else "EVAL",
                    eval_token_sha256=EVAL_SHA,bands=scores,geometry=diag)
        _atomic_json_dump(record,run_dir/f"eval_{step:06d}.json")
        for band,vals in scores.items():
            writer.add_scalar(f"tokens/full_eval_nll/{band}",vals["nll"],tokens)
        writer.flush()
        print("EVAL",json.dumps({k:v for k,v in record.items() if k!="geometry"}),flush=True)
    model.train(was)
    dist.barrier()


@torch.no_grad()
def scan_dev(model,rank,device,run_dir):
    was=model.training
    model.eval()
    source=np.load(DEV,mmap_mode="r")
    assert source.shape==(SEQUENCES*LENGTH+1,)
    score=torch.zeros(2,dtype=torch.float64,device=device)
    ids=np.arange(rank,128,dist.get_world_size())
    for i in range(0,len(ids),2):
        x,y=batch(source,ids[i:i+2],device)
        loss=local_losses(model,x,y)
        score[0]+=loss.double().sum()
        score[1]+=loss.numel()
    dist.reduce(score,dst=0)
    if rank==0:
        diag=geometry(model,source,device,measure_rank=False)
        mean_overlap=float(np.mean([
            parts["local_local"]["mean_cos_sq"] + .5 * 2 * parts["shared_local"]["mean_cos_sq"]
            for parts in diag.values()]))
        _atomic_json_dump(dict(partition="DEV",positions=int(score[1]),nll=float(score[0]/score[1]),
                               mean_output_penalty=mean_overlap,geometry=diag),run_dir/"scan-dev.json")
    model.train(was)
    dist.barrier()
