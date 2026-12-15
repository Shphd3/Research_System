"""Bidirectional single-write patching at four causal Consumer layers."""
import argparse
import itertools
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data_panel import load_panel
from micro_model import MicroDecoder, heads, merge, sdpa, HEAD_DIM
from micro_train import batch, balanced_indices, digest, OUT, write_json
from micro_summary import BF, BS, SEEDS
from micro_geometry_results import fixed_document_ci


def branches(block, query, ctx):
    h = block.n1(query)
    rope = ctx["rope"]
    pos = ctx["position"][:, None]
    queries = {"root": rope(heads(block.q(h[:, None])), pos)}
    if hasattr(block, "leaf_q"):
        leaf_q = block.leaf_q(h, ctx["route"])
        queries["leaf"] = rope(heads(leaf_q[:, None]), pos)
    writes, masses = {}, {}
    for name, q in queries.items():
        value = merge(sdpa(q, ctx["k"], ctx["v"], ctx["mask"]))[:, 0]
        writes[name] = (block.o(value) if name=="root" else
                        block.leaf_o(value, ctx["route"]) * ctx["amp"][:, None].to(value.dtype))
        with torch.autocast(q.device.type,enabled=False):
            score = (q.float() @ ctx["k"].float().transpose(-1, -2)) / HEAD_DIM**.5
            masses[name] = score.masked_fill(~ctx["mask"], -torch.inf).softmax(-1)[:, :, 0].mean(1)
    return writes, masses


def inspect(model, b, steps):
    _, feat, k, v, _ = model.prefix(b["ids"], b["lens"])
    route, amp, _, gate = model.classify_route(feat,b["family"],None,steps,steps,None)
    ctx = dict(k=k, v=v, mask=(torch.arange(k.size(2),device=k.device)[None]<b["lens"][:,None])[:,None,None],
               route=route, amp=amp, position=b["lens"]-1, rope=model.rope, gate=gate)
    state = feat
    snaps = []
    for layer in model.layers[6:]:
        w, attn = branches(layer, state, ctx)
        add = w["root"]+w["leaf"] if "leaf" in w else w["root"]
        post = state+add
        snaps.append(dict(pre=state,w=w,attn=attn))
        state = post+layer.mlp(layer.n2(post))
    return ctx, snaps, state


def finish(model, state, gate):
    gain = (1+.2*gate.tanh()).to(state.dtype)
    return model.out_proj((model.final_norm(state).reshape(len(state),4,-1)*gain[:,:,None]).flatten(1))


def scores(model, feat, batch_, old, new):
    logits = model.project(feat)
    choices = logits.gather(1,batch_["choices"])
    u = torch.arange(len(old),device=old.device)
    gold, alt = choices[u,old], choices[u,new]
    pos = choices[u,batch_["labels"]]
    matrix = torch.stack((gold-alt,(gold-choices.logsumexp(-1)).exp(),(pos-logits.logsumexp(-1)).exp(),
                          choices.argmax(-1).float()),-1)
    return matrix.double().cpu().numpy()


def random_equal_norm(delta, gen):
    v = torch.randn(delta.shape,device=delta.device,dtype=torch.float32,generator=gen)
    return (F.normalize(v,dim=-1)*delta.float().norm(dim=-1,keepdim=True)).to(delta.dtype)


def after_patch(model, ctx, snap, d, replace):
    base=snap[d]
    w=dict(base["w"])
    if "whole" in replace:
        add=replace["whole"]
    else:
        w.update(replace)
        add=w["root"]+w["leaf"] if "leaf" in w else w["root"]
    post=base["pre"]+add
    block=model.layers[6+d]
    query=post+block.mlp(block.n2(post))
    for nxt in model.layers[7+d:]:
        query=nxt(query,ctx["k"],ctx["v"],ctx["mask"],model.rope,ctx["position"],ctx["route"],ctx["amp"])
    return finish(model,query,ctx["gate"])


def combined(w,tag):
    if tag!="whole":
        return w[tag]
    return w["root"] + w["leaf"] if "leaf" in w else w["root"]


def mass_rows(b, snap, ids, version):
    rows=[]
    for d,step in enumerate(snap):
        for branch,values in step["attn"].items():
            a=values.float().cpu().numpy()
            for i,id_ in enumerate(ids):
                L=int(b["lens"][i]);e1,e2=b["evidence"][i].cpu().tolist()
                match=np.flatnonzero(np.isin(b["ids"][i,:L].cpu().numpy(),b["choices"][i].cpu().numpy()))
                other=match[match!=e2]
                nearest=other[np.argmin(abs(other-e2))] if len(other) else None
                rows.append(dict(row_id=int(id_),family=int(b["family"][i]),version=version,layer=6+d,branch=branch,
                    hop1=float(a[i,e1]),hop2=float(a[i,e2]),position0=float(a[i,0]),
                    distractor_mean=float(a[i,other].mean()) if len(other) else None,
                    nearest_distractor=float(a[i,nearest]) if nearest is not None else None,n_distractors=len(other),
                    nearest_gap=abs(nearest-e2) if nearest is not None else None,hop1_pos=e1,hop2_pos=e2,length=L))
    return rows


@torch.no_grad()
def block_rows(model, panels, ix, steps, seed, device, validation_only=False, fp32_trunk=False, exact_sign=False):
    records=[];attn=[];baselines={};checks=[]
    packed={tag:batch(p,ix,device) for tag,p in panels.items()}
    old=packed["orig"]["labels"];new=packed["key_edit"]["labels"]
    assert torch.all(old!=new)
    for label in ("matched_ctrl_orig","matched_ctrl_edit"):
        assert torch.all(packed[label]["labels"]==old)
    context={};snapshots={}
    with torch.autocast(device, dtype=torch.bfloat16, enabled=not fp32_trunk):
        for tag,b in packed.items():
            c,s,h=inspect(model,b,steps);z=finish(model,h,c["gate"])
            direct=model(b["ids"],b["lens"],b["family"],steps,steps)[0]
            error=(z.float()-direct.float()).abs().max().item()
            if error>1e-6:raise AssertionError(f"manual/native final feature error {error}")
            checks.append(error)
            context[tag]=c;snapshots[tag]=s;baselines[tag]=scores(model,z,b,old,new)
            attn.extend(mass_rows(b,s,ix,tag))
        for name,first,second in [("key","orig","key_edit"),("control","matched_ctrl_orig","matched_ctrl_edit")]:
            for d in range(4):
                tags=("whole","root","leaf") if model.arm=="G4" else ("whole",)
                for ti,tag in enumerate(tags):
                    w0=combined(snapshots[first][d]["w"],tag);w1=combined(snapshots[second][d]["w"],tag)
                    delta=w1-w0
                    # Share direction across control and key; independently match each local norm.
                    perturb=[];signs=[]
                    for i,id_ in enumerate(ix):
                        gen=torch.Generator(device=device).manual_seed(seed*1000003+int(id_)*101+d*13+ti)
                        perturb.append(random_equal_norm(delta[i:i+1],gen))
                        signs.append((2*torch.randint(2,(1,delta.shape[-1]),device=device,generator=gen)-1).float())
                    rand=torch.cat(perturb)
                    random_sign=torch.cat(signs)
                    for direct,dest,source,sign in [("noising",first,second,1),("denoising",second,first,-1)]:
                        wdest=combined(snapshots[dest][d]["w"],tag)
                        wd=combined(snapshots[source][d]["w"],tag)
                        integral=baselines[first][:,0]-baselines[second][:,0]
                        if exact_sign:
                            change=wd.float()-wdest.float()
                            random_write=(wdest.float()+random_sign*change).to(wdest.dtype)
                            # Keep a random reflection only if the new write is representable
                            # and the absolute displacement is exactly the same in that coordinate.
                            ok=(random_write.float()-wdest.float()).abs()==change.abs()
                            random_write=torch.where(ok,random_write,wd)
                            assert torch.equal((random_write.float()-wdest.float()).abs(),change.abs())
                            control_kind="random_sign_exact"
                        else:
                            random_write=wdest+sign*rand;control_kind="random_equal_norm"
                        for intervention,w in [("paired_activation",wd),(control_kind,random_write)]:
                            z=after_patch(model,context[dest],snapshots[dest],d,{tag:w})
                            p=scores(model,z,packed[dest],old,new)
                            effect=sign*(baselines[dest][:,0]-p[:,0])
                            applied=(w.float()-wdest.float()).norm(dim=-1).cpu().numpy()
                            paired=(wd.float()-wdest.float()).norm(dim=-1).cpu().numpy()
                            nz=(wd!=wdest);actual=(w.float()-wdest.float())*(wd.float()-wdest.float())
                            flipped=((actual<0)&nz).sum(1).cpu().numpy()/np.maximum(nz.sum(1).cpu().numpy(),1)
                            for i,id_ in enumerate(ix):
                                records.append(dict(row_id=int(id_),family=int(packed[dest]["family"][i]),test=name,direction=direct,
                                      layer=6+d,branch=tag,treatment=intervention,oriented_patch=effect[i],abs_patch=abs(effect[i]),
                                      total_flip=integral[i],old_margin_before=baselines[dest][i,0],old_margin_after=p[i,0],
                                      p_old_four_before=baselines[dest][i,1],p_old_four_after=p[i,1],gold_p_full_before=baselines[dest][i,2],
                                      gold_p_full_after=p[i,2],pred_before=int(baselines[dest][i,3]),pred_after=int(p[i,3]),
                                      orig_label=int(old[i]),key_label=int(new[i]),write_change_norm=paired[i],applied_norm=applied[i],
                                      fraction_changed_coordinate_signs=flipped[i]))
                        if validation_only:
                            z0=after_patch(model,context[dest],snapshots[dest],d,{tag:wdest})
                            e=np.max(np.abs(scores(model,z0,packed[dest],old,new)-baselines[dest]))
                            if e>1e-6:raise AssertionError(f"self-patch mismatch {e}")
    return records,attn,checks


def estimate(arm, seed, device, threads, size, output, initial=False, fp32_trunk=False, exact_sign=False):
    torch.set_num_threads(threads);torch.backends.cuda.matmul.allow_tf32=False
    path=OUT/f"{arm}_{seed}"
    if not initial and not (path/"complete.json").is_file():
        raise RuntimeError("final checkpoint not complete")
    steps=1000
    ck=path/"model.pt";model=MicroDecoder(arm,seed)
    if not initial:model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True))
    model.to(device).eval()
    panels={v:load_panel("test",v) for v in ("orig","key_edit","matched_ctrl_orig","matched_ctrl_edit")}
    ix=balanced_indices(panels["orig"],size)
    suffix="_fp32trunk" if fp32_trunk else "_exactsign" if exact_sign else ""
    out=output or path/("readout_patch_128"+suffix)
    out.mkdir(exist_ok=True,parents=True)
    if (out/"receipt.json").is_file() and not initial:return
    tic=time.monotonic();records=[];mass=[];checks=[]
    for start in range(0,len(ix),16):
        a,m,c=block_rows(model,panels,ix[start:start+16],steps,seed,device,initial,fp32_trunk,exact_sign)
        records.extend(a);mass.extend(m);checks.extend(c)
    df=pd.DataFrame(records);df["frequency"]=panels["orig"]["frequency"][df.row_id];df["shell"]=panels["orig"]["shell_id"][df.row_id]
    df.to_csv(out/"single_write_effects.csv.gz",index=False)
    m=pd.DataFrame(mass);m["frequency"]=panels["orig"]["frequency"][m.row_id];m["shell"]=panels["orig"]["shell_id"][m.row_id]
    m.to_csv(out/"native_attention.csv.gz",index=False)
    compare={}
    if not initial:
        for test,way,variant in [("key","noising","orig"),("key","denoising","key_edit"),
                                 ("control","noising","matched_ctrl_orig"),("control","denoising","matched_ctrl_edit")]:
            rows=df[(df.test==test)&(df.direction==way)].drop_duplicates("row_id").set_index("row_id").loc[ix]
            with np.load(path/"predictions"/(variant+"_0.npz")) as formal:
                four=formal["scores_four"][ix]
                r=np.arange(len(ix));margin=four[r,rows.orig_label]-four[r,rows.key_label]
                compare[variant]={"cpu_formal_four_choice_disagreements":int(np.count_nonzero(rows.pred_before!=formal["pred"][ix])),
                                  "max_abs_margin_drift_nat":float(np.max(abs(rows.old_margin_before-margin))),
                                  "mean_abs_margin_drift_nat":float(np.mean(abs(rows.old_margin_before-margin)))}
    null="random_sign_exact" if exact_sign else "random_equal_norm"
    subset=df[(df.treatment==null)&(df.write_change_norm>1e-6)]
    relative=(subset.applied_norm/subset.write_change_norm-1).abs()
    rec=dict(arm=arm,seed=seed,kind="initial software check" if initial else "frozen final checkpoint, independent read-only replay",
            batch=16,n=len(ix),rows=ix.tolist(),checkpoint_sha256=None if initial else digest(ck),
            device=device,precision=("FP32 trunk" if fp32_trunk else "BF16 trunk")+" and full FP32 vocabulary readout",seconds=time.monotonic()-tic,
            max_native_manual_feature_error=max(checks),independent_cpu_vs_official_gpu=compare,
            random_control=null,changed_sign_fraction_median=float(subset.fraction_changed_coordinate_signs.median()),
            relative_norm_rounding_error_median=float(relative.median()),relative_norm_rounding_error_p95=float(relative.quantile(.95)),
            evidence_rows=len(m),patch_rows=len(df),program_sha256=digest(Path(__file__)))
    write_json(out/"receipt.json",rec)
    print(arm,seed,len(ix),round(rec["seconds"],1),"seconds",flush=True)


def summarize(fp32_trunk=False,exact_sign=False):
    px=[];native=[];src=OUT/"analysis";src.mkdir(exist_ok=True)
    suffix="_fp32trunk" if fp32_trunk else "_exactsign" if exact_sign else ""
    name="readout_patch_128"+suffix;prefix="patch128"+suffix+"_"
    complete=[arm for arm in ("G2","G4")
              if all((OUT/f"{arm}_{s}"/name/"receipt.json").is_file() for s in SEEDS)]
    for arm,seed in itertools.product(complete,SEEDS):
        path=OUT/f"{arm}_{seed}"/name
        if not (path/"receipt.json").is_file():continue
        raw=pd.read_csv(path/"single_write_effects.csv.gz")
        raw=raw.groupby(["family","shell","row_id","layer","branch","treatment","test"],as_index=False)[["oriented_patch","abs_patch","total_flip"]].mean()
        wide=raw.pivot(index=["family","shell","row_id","layer","branch","treatment"],columns="test")
        dif=wide.index.to_frame(index=False)
        dif["key_signed"]=wide["oriented_patch","key"].to_numpy();dif["key_abs"]=wide["abs_patch","key"].to_numpy()
        dif["ctrl_signed"]=wide["oriented_patch","control"].to_numpy();dif["ctrl_abs"]=wide["abs_patch","control"].to_numpy()
        dif["key_minus_ctrl"]=dif.key_signed-dif.ctrl_signed;dif["abs_key_minus_ctrl"]=dif.key_abs-dif.ctrl_abs
        dif["overall_key_flip"]=wide["total_flip","key"].to_numpy()
        px.append(dif.assign(arm=arm,seed=seed))
        att=pd.read_csv(path/"native_attention.csv.gz")
        att["hop2_minus_other"]=att.hop2-att.distractor_mean
        native.append(att.assign(arm=arm,seed=seed))
    if not px:return
    px=pd.concat(px,ignore_index=True);native=pd.concat(native,ignore_index=True)
    keys=["arm","layer","branch","treatment"]
    fields=["key_signed","key_abs","ctrl_signed","ctrl_abs","key_minus_ctrl","abs_key_minus_ctrl","overall_key_flip"]
    fixed_document_ci(px,keys,fields,{"scope":"128 test documents; two patch directions averaged"}).to_csv(src/(prefix+"effects_paired.csv"),index=False)
    pa=px[px.treatment=="paired_activation"].set_index(["arm","seed","family","shell","row_id","layer","branch"])[fields]
    null="random_sign_exact" if exact_sign else "random_equal_norm"
    pr=px[px.treatment==null].set_index(pa.index.names)[fields]
    net=(pa-pr).reset_index()
    fixed_document_ci(net,["arm","layer","branch"],["key_signed","key_minus_ctrl","abs_key_minus_ctrl"],
                      {"scope":"paired activation minus equal-norm random"}).to_csv(src/(prefix+"minus_random.csv"),index=False)
    # Synchronous resampling preserves cross-arm, cross-layer and cross-branch dependence.
    # Give the 16 related key-minus-control contrasts one joint confidence band.
    if complete==["G2","G4"]:
        labels=[];draws=[];points=[]
        for key,group in net.groupby(["arm","layer","branch"]):
            matrix=group.groupby(["seed","family"]).key_minus_ctrl.mean().unstack().loc[list(SEEDS),[0,1,2,3]].to_numpy()
            labels.append(key);points.append(matrix.mean())
            draws.append(matrix[BS[:,:,None],BF[:,None,:]].mean((1,2)))
        boot=np.stack(draws,axis=1);point=np.asarray(points);error=boot.std(axis=0,ddof=1)
        centered=np.divide(boot-point,error,out=np.zeros_like(boot),where=error>0)
        critical=float(np.quantile(np.abs(centered).max(1),.95))
        simultaneous=pd.DataFrame(labels,columns=["arm","layer","branch"]).assign(mean=point,
            lo=point-critical*error,hi=point+critical*error,bootstrap_se=error,critical=critical,
            family_size=len(labels),draws=1000)
        simultaneous.to_csv(src/(prefix+"simultaneous16.csv"),index=False)
    val=native[native.version=="orig"]
    m=["hop1","hop2","distractor_mean","nearest_distractor","position0","hop2_minus_other"]
    fixed_document_ci(val,["arm","layer","branch"],m,{"scope":"128 fixed test documents, 8 per rule and shell"}).to_csv(
        src/(prefix+"attention_ci.csv"),index=False)
    val.groupby(["arm","seed","layer","branch","family"])[m].mean().to_csv(src/(prefix+"attention_by_family.csv"))
    fixed_document_ci(val,["arm","layer","branch","family"],m,
                      {"scope":"32 fixed documents per family; within-family seed and wording-shell bootstrap"},
                      family_key="shell").to_csv(src/(prefix+"attention_within_family_ci.csv"),index=False)
    fixed_document_ci(net,["arm","layer","branch","family"],["key_minus_ctrl","abs_key_minus_ctrl"],
                      {"scope":"paired activation minus equal-norm random; within-family seed and shell bootstrap"},
                      family_key="shell").to_csv(src/(prefix+"patch_within_family_ci.csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest="action",required=True)
    run=sp.add_parser("run");run.add_argument("--arm",choices=("G2","G4"),required=True)
    run.add_argument("--seed",type=int,choices=SEEDS,required=True);run.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    run.add_argument("--threads",type=int,default=4);run.add_argument("--n-per-shell-family",type=int,default=8)
    run.add_argument("--initial-check",action="store_true");run.add_argument("--out",type=Path)
    summary=sp.add_parser("summarize")
    for item in [run,summary]:
        precision=item.add_mutually_exclusive_group()
        precision.add_argument("--fp32-trunk",action="store_true");precision.add_argument("--exact-sign",action="store_true")
    a=p.parse_args()
    if a.action=="summarize":summarize(a.fp32_trunk,a.exact_sign)
    else:estimate(a.arm,a.seed,a.device,a.threads,a.n_per_shell_family,a.out,a.initial_check,a.fp32_trunk,a.exact_sign)
