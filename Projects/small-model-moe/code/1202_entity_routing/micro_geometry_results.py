"""Paired fixed-document geometry and semantic-target audits derived from E03 monitors."""
import argparse
import itertools
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import torch

from micro_model import ARMS, MicroDecoder
from micro_spectra import geometry, overlap
from micro_summary import BF, BS, OUT, SEEDS


def fixed_document_ci(frame, keys, metrics, target, family_key="family"):
    result = []
    for name, group in frame.groupby(keys, sort=False):
        name = name if isinstance(name, tuple) else (name,)
        for metric in metrics:
            unit = group.groupby(["seed", family_key])[metric].mean().unstack(family_key).reindex(SEEDS)
            if unit.shape != (3, 4) or unit.isna().any().any():
                continue
            values = unit.to_numpy()
            draws = values[BS[:, :, None], BF[:, None, :]].mean((1, 2))
            lo, hi = np.quantile(draws, [.025, .975])
            result.append(dict(zip(keys, name), metric=metric, mean=values.mean(), lo=lo, hi=hi, **target))
    return pd.DataFrame(result)


def seed_ci(frame, keys, metrics):
    result = []
    for name, group in frame.groupby(keys, sort=False):
        name = name if isinstance(name, tuple) else (name,)
        for metric in metrics:
            values = group.groupby("seed")[metric].mean().reindex(SEEDS).to_numpy()
            if not np.isfinite(values).all():
                continue
            draws = values[BS].mean(1)
            lo, hi = np.quantile(draws, [.025, .975])
            result.append(dict(zip(keys, name), metric=metric, mean=values.mean(), lo=lo, hi=hi,
                               bootstrap_units="three matched seeds"))
    return pd.DataFrame(result)


def collect(root):
    path = root / "analysis"
    arms = [a for a in ARMS if all((root / f"{a}_{s}" / "complete.json").is_file() for s in SEEDS)]
    if not arms:
        raise RuntimeError("No complete three-seed arm")
    cache, weights, cross, leaves, attention = [], [], [], [], []
    for arm, seed in itertools.product(arms, SEEDS):
        monitor = root / f"{arm}_{seed}" / "monitor"
        def read(name):
            return pd.read_csv(monitor / (name + ".csv")).assign(arm=arm, seed=seed)
        c = read("cache")
        cache.append(c[c.layer == 5])
        weights.append(read("weights"))
        cross.append(read("across_layers"))
        if (monitor / "leaves.csv").exists():
            leaves.append(read("leaves"))
        evidence = read("evidence")
        evidence["same_family_distractor_mean"] = evidence.other_family_value
        evidence["target_minus_other"] = evidence.hop2 - evidence.other_family_value
        attention.append(evidence)
    cache = pd.concat(cache, ignore_index=True)
    r = fixed_document_ci(cache, ["arm", "step", "op", "centered"],
                          ["top1", "erank_energy", "erank_sv", "angle_previous", "overlap8_previous", "overlap8_initial"],
                          {"scope": "L5, four fixed documents, one per family", "bootstrap_units": "seed and document/family"})
    r.to_csv(path / "boundary_cache_geometry_ci.csv", index=False)
    cids=["arm","seed","family","doc","op","centered"];fields=["top1","erank_energy","erank_sv"]
    cb=cache[cache.step==75][cids+fields].rename(columns={m:m+"_75" for m in fields})
    cd=cache.merge(cb,on=cids,validate="many_to_one")
    for metric in fields:
        cd[metric]=cd[metric]-cd[metric+"_75"]
    fixed_document_ci(cd,["arm","step","op","centered"],fields,
                      {"scope":"paired within the same fixed document, relative to step 75"}).to_csv(
        path/"boundary_cache_change_from_75_ci.csv",index=False)
    cmpids=["seed","family","doc","step","op","centered"]
    effects=[];areas=[]
    for treatment,baseline in [("G2","G1"),("G4","G1"),("G4","G2"),("G4","G3"),("G4","G4free"),
                               ("G5gate","G6gate"),("G5cluster","G6cluster")]:
        if treatment not in arms or baseline not in arms:
            continue
        left=cache[cache.arm==treatment].set_index(cmpids)[fields]
        right=cache[cache.arm==baseline].set_index(cmpids)[fields]
        diff=(left-right).reset_index()
        row=fixed_document_ci(diff,["step","op","centered"],fields,{"arm":treatment,"baseline":baseline,
                            "scope":"same checkpoint step, three paired seeds and four fixed family documents"})
        effects.append(row)
        early=diff[(diff.op=="K")&(~diff.centered)&(diff.step<=575)]
        values=[]
        for (s,f),group in early.groupby(["seed","family"]):
            group=group.sort_values("step")
            assert group.step.min()==0 and group.step.max()==575
            values.append(dict(seed=s,family=f,arm=treatment,baseline=baseline,
                average_k_top1_gap_to_575=np.trapz(group.top1,group.step)/575,
                average_k_erank_energy_gap_to_575=np.trapz(group.erank_energy,group.step)/575))
        areas.append(fixed_document_ci(pd.DataFrame(values),["arm","baseline"],
                    ["average_k_top1_gap_to_575","average_k_erank_energy_gap_to_575"],
                    {"scope":"paired area under the difference of 0–575 checkpoint curves divided by 575"}))
    if effects:
        pd.concat(effects,ignore_index=True).to_csv(path/"paired_cache_architectures.csv",index=False)
        pd.concat(areas,ignore_index=True).to_csv(path/"paired_cache_early_area.csv",index=False)
    weights = pd.concat(weights, ignore_index=True)
    weights["stage"] = np.select([weights.layer < 5, weights.layer == 5], ["L0-L4", "L5"], default="L6-L9")
    w = seed_ci(weights, ["arm", "step", "stage", "op", "side"], ["top1", "erank_energy", "erank_sv"])
    w.to_csv(path / "learned_operators_by_stage_ci.csv", index=False)
    wmetric=["top1","erank_energy","erank_sv"]
    wkey=["arm","seed","stage","op","side"]
    ws=weights.groupby(wkey+["step"],as_index=False)[wmetric].mean()
    bw=ws[ws.step==0][wkey+wmetric].rename(columns={m:m+"_start" for m in wmetric})
    wd=ws.merge(bw,on=wkey,validate="many_to_one")
    for metric in wmetric:
        wd[metric]=wd[metric]-wd[metric+"_start"]
    seed_ci(wd,["arm","step","stage","op","side"],wmetric).to_csv(
        path/"operator_change_from_initial_ci.csv",index=False)
    cross = pd.concat(cross, ignore_index=True)
    cross["layer_pair_group"] = np.where(cross.la == 5, "L5 to L6-L9", "within L6-L9")
    seed_ci(cross, ["arm", "step", "op", "layer_pair_group"], ["overlap8", "overlap16"]).to_csv(
        path / "cross_layer_qo_ci.csv", index=False)
    xkey=["arm","seed","op","layer_pair_group"];xmetric=["overlap8","overlap16"]
    xs=cross.groupby(xkey+["step"],as_index=False)[xmetric].mean()
    xbase=xs[xs.step==0][xkey+xmetric].rename(columns={m:m+"_start" for m in xmetric})
    xd=xs.merge(xbase,on=xkey,validate="many_to_one")
    for metric in xmetric:
        xd[metric]=xd[metric]-xd[metric+"_start"]
    seed_ci(xd,["arm","step","op","layer_pair_group"],xmetric).to_csv(
        path/"cross_layer_change_from_initial_ci.csv",index=False)
    if leaves:
        leaves = pd.concat(leaves, ignore_index=True)
        leaf_seed = leaves.groupby(["arm", "seed", "step", "op"]).overlap16.mean().reset_index()
        rows = [seed_ci(leaf_seed, ["arm", "step", "op"], ["overlap16"])]
        if "G4" in arms and "G4free" in arms:
            paired = leaf_seed.pivot(index=["seed", "step", "op"], columns="arm", values="overlap16")
            paired["overlap16"] = paired.G4 - paired.G4free
            delta = paired[["overlap16"]].reset_index().assign(arm="G4 minus G4free")
            rows.append(seed_ci(delta, ["arm", "step", "op"], ["overlap16"]))
        pd.concat(rows).assign(isotropic_reference=16/256).to_csv(path / "interleaf_qo_ci.csv", index=False)
    ev = pd.concat(attention, ignore_index=True)
    keys = ["arm", "step", "layer", "branch"]
    fields = ["hop1", "hop2", "same_family_distractor_mean", "target_minus_other", "pos0"]
    m = fixed_document_ci(ev, keys, fields, {"scope":"four prompts per family", "bootstrap_units":"seed and family"})
    m.to_csv(path / "evidence_target_vs_distractor_ci.csv", index=False)
    g = ev.groupby(["arm","seed","step","layer","branch","family"], as_index=False)[fields].mean()
    g.to_csv(path / "evidence_by_family.csv", index=False)
    # Functional layer/branch comparisons use the very same examples, IDs and seeds.
    ev = ev[(ev.step == ev.step.max()) & (ev.layer >= 6)]
    base = ev.pivot(index=["arm","seed","doc","family","layer"],columns="branch",values="target_minus_other")
    if {"leaf", "common"}.issubset(base.columns):
        pair = (base.leaf - base.common).dropna().rename("leaf_minus_common").reset_index()
        fixed_document_ci(pair, ["arm","layer"], ["leaf_minus_common"],
                          {"scope":"paired final-checkpoint branches", "bootstrap_units":"seed and family"}).to_csv(
            path / "evidence_leaf_minus_common.csv", index=False)
    phase_path = path / "phase_all_windows.csv"
    if phase_path.exists():
        phase = pd.read_csv(phase_path)
        event = []
        for (arm, seed), rows in phase.groupby(["arm","seed"]):
            for category, sel in [("whole run", rows),("reported 550-650", rows[rows.historical_window])]:
                event.append(dict(arm=arm,seed=seed,window=category,length=len(sel),
                                  behavioral_centers=" ".join(map(str,sel.loc[sel.behavior_candidate,"step"])),
                                  joint_centers=" ".join(map(str,sel.loc[sel.joint_candidate,"step"])),
                                  joint_count=int(sel.joint_candidate.sum())))
        pd.DataFrame(event).to_csv(path / "phase_candidates_by_seed.csv",index=False)


def endpoint_cache_coordinates(root):
    """These coordinate-side comparisons have no separate per-layer KV_up in this architecture."""
    out = root / "analysis"
    torch.set_num_threads(1)
    records = []
    for arm, seed in itertools.product(ARMS, SEEDS):
        run = root / f"{arm}_{seed}"
        if not (run / "complete.json").exists():
            continue
        model = MicroDecoder(arm, seed).eval()
        for when in ("initial","final"):
            if when == "final":
                model.load_state_dict(torch.load(run/"model.pt", map_location="cpu", weights_only=True))
            for op, side, coordinate in [("Q", "left", "pre-RoPE key dot-product coordinates"),
                                        ("O", "right", "concatenated value readout coordinates")]:
                wpos = 0 if op == "Q" else 1
                basis = {}
                for l in range(5,10):
                    w = model.layers[l].operators()[wpos].detach().float().numpy()
                    basis[l] = geometry(w,side=side)[1]
                for a,b in itertools.combinations(range(5,10),2):
                    records.append(dict(arm=arm,seed=seed,when=when,op=op,side=side,coordinate=coordinate,la=a,lb=b,
                                        overlap8=overlap(basis[a],basis[b],8),overlap16=overlap(basis[a],basis[b],16),
                                        shared_cache=arm!="G1"))
    df = pd.DataFrame(records)
    df.to_csv(out / "cache_coordinate_qo_endpoints.csv", index=False)
    if len(df):
        d = df[df.la>=6]
        seed_ci(d, ["arm","when","op","side","coordinate"],["overlap8","overlap16"]).to_csv(
            out / "consumer_cache_coordinate_qo_ci.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--endpoints", action="store_true")
    args = p.parse_args()
    collect(args.root)
    if args.endpoints:
        endpoint_cache_coordinates(args.root)
    from micro_report import render
    render(args.root)
