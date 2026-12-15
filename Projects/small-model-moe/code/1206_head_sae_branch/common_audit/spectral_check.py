"""Compare each post-extraction common direction with head-local SAE scoring axes."""
import argparse
import json
from pathlib import Path

import torch


def inspect(checkpoint, frequency):
    state=torch.load(checkpoint/"state.pt",map_location="cpu",mmap=True,weights_only=False)
    policy=torch.load(frequency,map_location="cpu",weights_only=False)
    assert Path(policy["checkpoint"]).resolve()==checkpoint.resolve()
    m=state["model"]
    result=[]
    for i,layer in enumerate((4,5,6,7)):
        prefix=f"blocks.{layer}.attn"
        rank=int(m[f"{prefix}.q.active_rank"])
        if rank==0:
            continue
        extracted=m[f"{prefix}.q.left"][:,:rank].float().reshape(14,128,rank)
        basis,s,_=torch.linalg.svd(extracted,full_matrices=False)
        basis*= (s > s[:,:1].clamp_min(1e-20)*1e-6)[:,None,:]
        encoder=torch.nn.functional.normalize(m[f"{prefix}.sae.encoder"].float(),dim=-1)
        overlap=(encoder@basis).square().sum(-1)
        frequency=policy["frequency"][i]
        most=frequency.topk(32,dim=-1).indices
        allowed=(frequency>(2./(128*2047)))
        result.append(dict(layer=layer,q_rank=rank,
            top32_feature_overlap=overlap.gather(1,most).mean(-1).tolist(),
            observed_feature_overlap=((overlap*allowed).sum(-1)/allowed.sum(-1).clamp_min(1)).tolist(),
            random_direction_overlap=(basis.square().sum(dim=(1,2))/128).tolist(),
            per_head_peak_frequency=frequency.max(-1).values.tolist()))
    return dict(step=policy["step"],rows=result,
                kind="squared encoder projection; head-local span of active Q Common directions")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--frequency",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(inspect(a.checkpoint,a.frequency),indent=2,allow_nan=False)+"\n")
