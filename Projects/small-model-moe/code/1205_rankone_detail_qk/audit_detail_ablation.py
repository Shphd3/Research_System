"""Frozen single-site detail-branch and Q-leaf ablations with native downstream."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch

from audit_k_common import corpus_loss, load_checkpoint, sha
from model import _rope


def parse_arm(name):
    mutations = {}
    for piece in name.split("+"):
        mode, layer, *extra = piece.split(":")
        layer = int(layer)
        if mode not in {"branch", "query", "leaf"} or layer in mutations or len(extra) != (mode=="leaf"):
            raise ValueError(f"Invalid ablation: {name}")
        mutations[layer] = (mode, tuple(map(int, extra[0].split(","))) if extra else ())
    return mutations


@contextmanager
def intervene(site, mutation):
    mode, experts = mutation
    if mode == "branch":
        original = site.forward

        def shared_only(*args, **kwargs):
            return original(*args, **kwargs, duplicate_shared=True)

        site.forward = shared_only
        try:
            yield
        finally:
            site.forward = original
    else:
        original = site.q_side.forward

        def remove_delta(*args, **kwargs):
            delta, gate, selected, stats = original(*args, **kwargs)
            if mode == "query":
                delta = torch.zeros_like(delta)
            else:
                mask = selected.eq(experts[0])
                for expert in experts[1:]:
                    mask |= selected.eq(expert)
                delta = delta.masked_fill(mask.unsqueeze(-1), 0)
            return delta, gate, selected, stats

        site.q_side.forward = remove_delta
        try:
            yield
        finally:
            site.q_side.forward = original


class Replay:
    def __init__(self, model, inputs):
        self.model = model
        self.valid = torch.ones_like(inputs,dtype=torch.bool)
        self.positions = torch.arange(inputs.shape[1],device=inputs.device).expand_as(inputs)
        x = model.embed(inputs)
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        self.rotary = _rope(inputs.shape[1],model.options.head_dim,model.options.rope_theta,inputs.device,dtype)
        self.prefix = []
        for block in model.layers:
            self.prefix.append(x)
            x = self.block(block,x)
        self.clean = model.norm(x)

    def block(self, block, x):
        return self.model.block(block, x, self.valid, self.positions, self.rotary, False)[0]

    def run(self, mutations):
        start = min(mutations)
        hidden = self.prefix[start]
        for i in range(start,len(self.model.layers)):
            block = self.model.layers[i]
            if i in mutations:
                with intervene(block.self_attn, mutations[i]):
                    hidden = self.block(block,hidden)
            else:
                hidden = self.block(block,hidden)
        return self.model.norm(hidden)


def summarize(out, sums, counts):
    with np.load(out) as values:
        baseline = values["baseline"]
        arms = values["arms"].tolist()
    rng = np.random.default_rng(17)
    draws = rng.multinomial(1024,np.full(1024,1/1024),2000).astype(np.float64)
    report = {}
    for arm,array in zip(arms,sums):
        report[arm] = {}
        for column,index in [("overall",0),("SAE_D01",1)]:
            support = counts[:,index]
            delta = array[:,index]-baseline[:,index]
            report[arm][column] = dict(nll=float(array[:,index].sum()/support.sum()),
                baseline=float(baseline[:,index].sum()/support.sum()),
                delta=float(delta.sum()/support.sum()),
                ci95=np.quantile((draws@delta)/(draws@support),[.025,.975]).tolist())
    return report


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    model,cfg,ranks,checkpoint_sha=load_checkpoint(args.config,args.checkpoint,args.out)
    prior_file = np.load(args.baseline)
    prior = prior_file["sums"][0]
    raw = np.load(cfg["evaluation"]["token_file"],mmap_mode="r")
    weights = np.load(args.weights,mmap_mode="r").reshape(1024,2048,10)
    names = args.arms
    arms = [parse_arm(name) for name in names]
    assert len(set(names)) == len(names)
    assert all(set(arm) <= set(model.detail_layers) for arm in arms)
    counts = np.concatenate([np.full((1024,1),2048),weights.sum(1,dtype=np.int64)],axis=1)
    np.testing.assert_array_equal(counts,prior_file["counts"])
    sums=np.empty((len(names),1024,11),dtype=np.float64)
    input_idx=np.arange(4096).reshape(2,2048)
    preview=torch.as_tensor(raw[input_idx],device="cuda")
    with torch.autocast("cuda",torch.bfloat16):
        replay=Replay(model,preview)
        torch.testing.assert_close(replay.clean,model.forward_features(preview)[1],atol=0,rtol=0)
        for k in names[:2]:
            torch.testing.assert_close(replay.run(parse_arm(k)),replay.run(parse_arm(k)),atol=0,rtol=0)
        pilot=corpus_loss(model,replay.clean,torch.as_tensor(raw[input_idx+1],device="cuda")).cpu().double().numpy()
    np.testing.assert_allclose(pilot.sum(1),prior[:2,0],rtol=1e-7,atol=1e-5)
    del replay
    print("PASS: prefix replay bit-exact; baseline per-sequence CE matches the 5B audit.",flush=True)
    for start in range(0,1024,2):
        indices=np.arange(start*2048,(start+2)*2048).reshape(2,2048)
        tokens=torch.as_tensor(raw[indices],device="cuda")
        y=torch.as_tensor(raw[indices+1],device="cuda")
        with torch.autocast("cuda",torch.bfloat16):
            replay=Replay(model,tokens)
            for i,arm in enumerate(arms):
                hidden=replay.run(arm)
                values=corpus_loss(model,hidden,y).cpu().numpy().astype(np.float64)
                sums[i,start:start+2,0]=values.sum(1)
                sums[i,start:start+2,1:]=np.einsum("bt,btk->bk",values,weights[start:start+2])
        if (start+2)%128==0:
            print(f"{start+2}/1024 sequences × {len(arms)} ablations",flush=True)
    assert np.isfinite(sums).all()
    path=args.out/f"{args.tag}_sums.npz"
    np.savez_compressed(path,arms=names,sums=sums,baseline=prior,counts=counts)
    summary=summarize(path,sums,counts)
    receipt=dict(status="PASS",checkpoint=str(args.checkpoint),checkpoint_sha256=checkpoint_sha,
                 eval_sha256=sha(cfg["evaluation"]["token_file"]),weights_sha256=sha(args.weights),
                 baseline_artifact=str(args.baseline),sequences=1024,valid_targets=int(counts[:,0].sum()),
                 low_sae_occurrences=int(counts[:,1].sum()),ranks=ranks,summary=summary)
    (args.out/f"{args.tag}.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for k,v in summary.items():
        print(k,v,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","checkpoint","out","baseline","weights"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--tag",required=True)
    p.add_argument("--arms",required=True,nargs="+")
    run(p.parse_args())
