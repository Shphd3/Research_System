"""Measure removing query outputs while preserving every A0 KV group."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_a0_1b_heads import LAYERS, LEVELS, Replay, boot, cases, loads, nll, rotary_heads

DESIGNS = {14: (8, 16, 16), 12: (21, 20, 16), 8: (59, 16, 16)}


def choose_heads(discovery, sequences, counts, number):
    scores = discovery[:sequences, :, :16].sum(0) / counts[:sequences].sum(0)
    kept = {}
    for i, layer in enumerate(LAYERS):
        per_group = scores[i].mean(-1).reshape(8, 2)
        softer = per_group.argmin(-1)
        retired_groups = np.argsort(per_group.min(-1), kind="stable")[:16-number]
        removed = {int(2*g+softer[g]) for g in retired_groups}
        kept[layer] = [h for h in range(16) if h not in removed]
        assert {h//2 for h in kept[layer]} == set(range(8))
    return kept


def budget():
    rows={}
    for heads,(leaf,rq,rk) in DESIGNS.items():
        out=heads*128
        freed=(2048-out)*1024
        each=(1024+out)*leaf
        slots=(2048+1024)*rq+(1024+1024)*rk
        assert freed==8*each+slots
        rows[heads]=dict(q_output=2048,attention_query_width=out,expert_rank=leaf,
            q_slots=rq,k_slots=rk,freed=freed,q_experts=8*each,common_slots=slots,
            projection_W_O=1024*out,total_attention_without_sae=6291712,
            total_model_without_extra_sae=507988992,total_model_with_four_saes=575097856,
            whole_model_query_maps=4*16+4*2*heads)
    return rows


def joint_mask(replay, keep, fraction, compact):
    x = replay.before[4]
    for layer in LAYERS:
        block = replay.model.blocks[layer]
        q,k,v = rotary_heads(block.attn,block.norm1(x),replay.pos)
        if compact:
            heads=keep[layer]
            kv=[h//2 for h in heads]
            y = F.scaled_dot_product_attention(q[:,heads],k[:,kv],v[:,kv],is_causal=True,dropout_p=0.)
            sliced_O=block.attn.o.weight.unflatten(1,(16,128))[:,heads].flatten(1)
            out=F.linear(y.transpose(1,2).flatten(2),sliced_O)
        else:
            y=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),
                is_causal=True,dropout_p=0.)
            retired=[h for h in range(16) if h not in keep[layer]]
            y[:,retired] *= 1.-fraction
            out=block.attn.o(y.transpose(1,2).flatten(2))
        x=replay.ffn(block,x,out)
    return x


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    model,tokens,sparse,low,_=loads(args)
    with np.load(args.out/'head_sums.npz') as r:
        sequences,positions,counts,native,differences = [r[n] for n in ('sequences','positions','counts','native','sums')]
    mid=len(sequences)//2
    choices={h:choose_heads(differences,mid,counts,h) for h in DESIGNS}
    arms=[(h,f,False) for h in DESIGNS for f in LEVELS if f>0]+[(h,1.,True) for h in DESIGNS]
    effects=np.zeros((len(arms),mid,2))
    with torch.autocast("cuda",torch.bfloat16):
        for i in range(mid,len(sequences),2):
            x,y,rare=cases(tokens,sparse,low,sequences[i:i+2],positions)
            r=Replay(model,x,stats=False)
            orig=nll(model,r.clean,positions,y,rare)
            np.testing.assert_allclose(orig,native[i:i+2],rtol=1e-7,atol=1e-6)
            for a,(heads,f,compact) in enumerate(arms):
                h=joint_mask(r,choices[heads],f,compact)
                effects[a,i-mid:i-mid+2]=nll(model,h,positions,y,rare)-orig
            if (i-mid+2)%16==0:
                print(f"Joint masks: {i-mid+2}/{mid}",flush=True)
    results=[]
    assert np.isfinite(effects).all()
    for i,(h,f,compact) in enumerate(arms):
        total,tail=boot(effects[i],counts[mid:])
        results.append(dict(heads=h,fade=f,compact=compact,overall=total,tail=tail))
    payload=dict(status="PASS_FROZEN_A0_1B",checkpoint_receipt=str(args.checkpoint_receipt),selection="equal PER nat target, discovery panel",
        design=budget(),kept_query_ids=choices,results=results,panel_counts=counts[mid:].sum(0).tolist())
    np.savez_compressed(args.out/'retained_kv_effects.npz',deltas=effects,counts=counts[mid:])
    (args.out/'retained_kv_heads.json').write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint-receipt","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
