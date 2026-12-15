"""Replay handoff milestones with the same Oracle lifecycle observation panel."""
from pathlib import Path
import json

import numpy as np
import torch

from branch import PRIOR, chosen, expert_values, write_npz
from analyze import draws, membership_counts, specialization, weighted
from inputs import DATA, SEED, SEQ, e16_split

METRICS = ("C_f","L_f","N_eff","weighted_jaccard")


@torch.inference_mode()
def measure(model, out:Path, tokens:int, step:int, device):
    seq,off = chosen("EVAL")
    source = np.load(DATA/"EVAL_tokens.npy",mmap_mode="r")
    offset = torch.as_tensor(off,device=device)
    with np.load(PRIOR/"HD4-Oracle_500000000_EVAL.npz") as old:
        np.testing.assert_array_equal(old["seq_ids"],seq)
        teacher = {l:old[f"L{l}_ids"][...,-1] for l in (6,7)}
    root, energy = [], []
    leaves = {6:[],7:[]}

    def capture(moe,args):
        h,path = args[0].flatten(0,1)[offset],args[1][offset]
        root_val = moe.root(h).float().square().sum(-1)
        root.append(root_val.cpu().numpy())
        total = root_val.clone()
        for depth in range(4):
            total+=expert_values(moe,h,path[:,depth],depth).square().sum(-1)
        energy.append(total.cpu().numpy())

    was = model.training
    model.eval()
    hook = model.deep_blocks[-1].moe.register_forward_pre_hook(capture)
    try:
        for s in seq:
            token = torch.as_tensor(source[s*SEQ:(s+1)*SEQ].copy(),device=device,dtype=torch.long)[None]
            with torch.autocast("cuda",torch.bfloat16):
                model.forward_features(token)
            for l in leaves:
                path = model.blocks[l].moe.last_routes[:,-1].reshape(SEQ)
                leaves[l].append(path.cpu().numpy())
    finally:
        hook.remove()
        model.train(was)

    w = draws(len(seq))
    side = dict(seq_ids=seq,step=step,tokens=tokens,
                L7_root_write_energy_ratio=weighted(w,np.asarray(root),np.ones_like(root),np.asarray(energy)))
    e16,active = e16_split("EVAL",seq)
    panel = np.asarray(json.loads((PRIOR/"sae_monitor_feature_panel.json").read_text())["monitor_feature_ids"])
    remap = np.full(30_000,-1,dtype=np.int32)
    remap[panel] = np.arange(len(panel))
    f = remap[e16]
    active &= f>=0
    pairs = [(i,j) for i in range(16) for j in range(i+1,16)]
    rng = np.random.default_rng(SEED)
    # The random offset is independent of training and the same at every milestone.
    perm = np.stack([rng.permutation(SEQ) for _ in seq])
    for l,values in leaves.items():
        routed = np.asarray(values,dtype=np.int32)[:,:,None]
        side[f"L{l}_leaf_ids"] = routed[...,0]
        diff = routed[...,0]!=teacher[l]
        side[f"L{l}_path_shift"] = weighted(w,diff,np.ones_like(diff))
        load = np.stack([np.bincount(r[:,0],minlength=16) for r in routed]).astype(np.float32)
        native = membership_counts(f,active,routed,16,len(panel))
        matched = membership_counts(f,active,routed[np.arange(len(seq))[:,None],perm],16,len(panel))
        used = [(i,j) for i,j in pairs if load[:,i].sum() and load[:,j].sum()]
        if used:
            observed = specialization(native,load,w,used)
            null = specialization(matched,load,w,used)
            for n,name in enumerate(METRICS):
                side[f"L{l}_{name}"] = observed[:,n]
                side[f"L{l}_{name}_minus_matched_shuffle"] = (observed-null)[:,n]
    write_npz(out/f"monitor_{tokens}.npz",**side)
