"""E03 shared frozen Qwen transfer. The direct answer never sees the bridge or a family label."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
for path in (HERE.parent / "1202_twohop_sae_routing", HERE.parent / "1201_spectral_training",
             "/data/250010109/dependency_packages/hf_transformers_qwen3",
             "/data/250010109/dependency_packages/h768_tensorboard_analysis_220"):
    sys.path.append(str(path))
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
from tokenizers import Tokenizer
from torch.utils.tensorboard import SummaryWriter
from data_panel import load_panel, ROOT as DATA
from a_model import LookupModel, LAYERS
from split_model import MODEL
from train_split import digest, dump

OUT = DATA.parent / "results" / "qwen"
SEEDS = (17, 29, 43)
TOK = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
BRIDGE = TOK.encode("\nThe intermediate entity is",add_special_tokens=False).ids
HOP2 = TOK.encode(". Its requested property is",add_special_tokens=False).ids


def prepare():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen training requires the allocated GPU")


def tensor(a,device="cuda"):
    return torch.as_tensor(a,device=device,dtype=torch.long)


def take(panel,ix):
    return {k:v[ix] for k,v in panel.items() if v.ndim and len(v)==len(panel["labels"])}


def arrays(row, bridge=False, known_bridge=False):
    lengths=np.asarray(row["lengths"],dtype=np.int64)
    maxlen=int(lengths.max()); base=row["input_ids"][:,:maxlen]
    add=len(BRIDGE) if bridge else 0
    if known_bridge:add+=1+len(HOP2)
    ids=tensor(np.pad(base,((0,0),(0,add))))
    pos=tensor(lengths-1);positions=[pos]
    if bridge:
        idx=torch.arange(len(pos),device=ids.device)[:,None]
        extension=pos[:,None]+1+torch.arange(len(BRIDGE),device=ids.device)
        ids[idx,extension]=tensor(BRIDGE)
        positions.append(pos+len(BRIDGE))
        if known_bridge:
            ids[idx[:,0],positions[-1]+1]=tensor(row["u_ids"])
            after=positions[-1][:,None]+2+torch.arange(len(HOP2),device=ids.device)
            ids[idx,after]=tensor(HOP2)
            positions.append(positions[-1]+len(HOP2)+1)
    return ids,torch.stack(positions,1)


def ordered(seed,idx,needed):
    g=np.random.default_rng(seed)
    return np.concatenate([g.permutation(idx) for _ in range((needed+len(idx)-1)//len(idx))])[:needed]


def val_subset(p,n_per=32):
    return np.sort(np.concatenate([np.flatnonzero(p["combo_id"]==c)[:n_per] for c in range(16)]))


def candidate_ids(panel):
    byfamily=np.stack([panel["choices"][np.flatnonzero(panel["family_id"]==f)[0]] for f in range(4)]).astype(np.int64)
    if len(np.unique(byfamily))!=16:raise ValueError("Require 16 distinct answer IDs")
    if not np.array_equal(byfamily[panel["family_id"]],panel["choices"]):raise ValueError("Candidate order differs within family")
    return byfamily.flatten()


def dense_outputs(h,model,row,candidates):
    logits=F.linear(h.float(),model.fp32_head)
    c=tensor(candidates);sel=logits[:,c];gold=tensor(row["answer_ids"])
    options=tensor(row["choices"]);four=logits.gather(1,options)
    four_small=(h.float()[:,None,:]*model.fp32_head[options]).sum(-1)
    ix=torch.arange(len(gold),device=gold.device)
    q=four.argmax(-1);l=tensor(row["labels"])
    return dict(scores16=sel.detach().cpu().numpy(),pred4=options[ix,q].cpu().numpy().astype(np.int32),
                pred16=c[sel.argmax(-1)].cpu().numpy().astype(np.int32),pred_vocab=logits.argmax(-1).cpu().numpy().astype(np.int32),
                p4=four.softmax(-1)[ix,l].cpu().numpy(),p_vocab=(logits[ix,gold]-logits.logsumexp(-1)).exp().cpu().numpy(),
                fp32_check_diff=(four.argmax(-1)!=four_small.argmax(-1)).cpu().numpy(),
                fp32_max_abs=(four-four_small).abs().amax(-1).cpu().numpy())


def combine(storage,part):
    for k,v in part.items():storage.setdefault(k,[]).append(np.asarray(v))


def compressed(path,**data):
    tmp=path.with_name(path.stem+".partial.npz")
    np.savez_compressed(tmp,**data);os.replace(tmp,path)


def torchsave(path,payload):
    tmp=path.with_suffix(".partial");torch.save(payload,tmp);os.replace(tmp,path)


def event(f,writer,row):
    with f.open("a") as out:out.write(json.dumps(row,allow_nan=False)+"\n")
    step=row["step"];seen=row["targets"]
    for key,value in (("tokens/train_lm_loss",row["lm"]),("tokens/train_total_loss",row["loss"]),
                      ("tokens/orthogonal_loss",row.get("orth",0.)),("tokens/balance_loss",row.get("balance",0.)),
                      ("progress/optimizer_step",step)):
        writer.add_scalar(key,value,seen)
    for key,value in (("progress/tokens_seen",seen),("progress/effective_tokens_per_update",row["targets_this_step"]),
                      ("progress/prefix_tokens",row["input_tokens"]),("updates/learning_rate",row['lr']),
                      ("updates/grad_norm",row["grad"])):
        writer.add_scalar(key,value,step)


def reset_events(file,start):
    if file.exists():
        lines=[json.loads(x) for x in file.read_text().splitlines() if x.endswith("}")]
        file.write_text("".join(json.dumps(x)+"\n" for x in lines if x["step"]<=start))


def row_accuracy(scores,rows):
    family=rows["family_id"];target=rows["answer_ids"];freq=rows["frequency"]
    out={}
    for group,mask in [("all",np.ones(len(target),bool)),("high",freq==16),("rare",freq==1)]:
        for k in ("pred4","pred16","pred_vocab"):
            out[group+"_"+k]=float((scores[k][mask]==target[mask]).mean())
        if "pred_u" in scores:
            out[group+"_u4"]=float((scores["pred_u"][mask]==rows["u_ids"][mask]).mean())
    return out


@torch.inference_mode()
def evaluate_course(model,panel,idx,candidates,diagnose=False,batch=32):
    results={}
    for off in range(0,len(idx),batch):
        row=take(panel,idx[off:off+batch])
        ids,positions=arrays(row,True,diagnose)
        vec=model.forward_features(ids,positions)[0]
        s=dense_outputs(vec[:,0],model,row,candidates)
        uc=tensor(row["u_choices"]);us=F.linear(vec[:,1].float(),model.fp32_head)
        ui=us.gather(1,uc).argmax(1);ar=torch.arange(len(ui),device=ui.device)
        s["pred_u"]=uc[ar,ui].cpu().numpy().astype(np.int32)
        if diagnose:
            s["pred_y_given_u"]=dense_outputs(vec[:,2],model,row,candidates)["pred4"]
        combine(results,s)
    return {k:np.concatenate(v) for k,v in results.items()}


def base_config(seed,stage,batch,steps,order,path):
    return dict(seed=seed,stage=stage,batch=batch,steps=steps,layers=list(LAYERS),
                training_order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
                data_sha256=digest(DATA/"train.npz"),trainer_sha256=digest(__file__),
                model_source=str(MODEL),device=torch.cuda.get_device_name(),pid=os.getpid(),
                source=str(path),output_scoring="full native 151936-word projection in FP32, conditioned 4 candidates, all 16 and full top-1",
                row_objective="true answer tokens cross entropy across full vocabulary",allow_tf32=False)


def course(a):
    folder=OUT/("course_"+str(a.seed));folder.mkdir(exist_ok=True,parents=True)
    if (folder/"result.json").is_file():return
    train=load_panel("train");val=load_panel("val")
    opts=candidate_ids(train);dev=val_subset(val,32);train_probe=val_subset(train,16)
    model=LookupModel(a.seed,rank=16)
    params=list(model.updates.parameters());opt=torch.optim.AdamW(params,lr=.0005,weight_decay=0.)
    cap=600;repair=300;batch=a.batch
    idx=np.flatnonzero(np.isin(train["frequency"],[16,8]))
    order=ordered(a.seed,idx,(cap+repair)*batch)
    cfg=base_config(a.seed,"course",batch,cap+repair,order,HERE/"qwen_train.py")
    cfg.update(rank=16,n_trainable=sum(p.numel() for p in params),primary_cap=cap,repair_budget=repair,
               source_scope="frequent 16/8 only, retains transfer to rare wording",
               main="final answer on untouched ordinary question plus auxiliary independent bridge question later in sequence",
               repair="append gold bridge only after both scored ordinary answer/bridge outputs, supervise its property as additional target",
               gate="two successive 50-step fixed validation checks then full validation: high-frequency four-choice >=.70 and all-16-choice >=.60")
    dump(folder/"config.json",cfg)
    resume=folder/"resume.pt";start=0;seen=0;inputs=0;hist=[]
    if resume.exists():
        st=torch.load(resume,map_location="cuda",weights_only=False)
        for k in ("training_order_sha256","data_sha256","batch","trainer_sha256"):
            if k in ("trainer_sha256",):continue
            if cfg[k]!=st["config"][k]:raise ValueError("Course resume mismatch "+k)
        model.updates.load_state_dict(st["updates"]);opt.load_state_dict(st["optimizer"])
        start,seen,inputs,hist=st["step"],st["targets"],st["inputs"],st["history"]
    eventfile=folder/"train.jsonl";reset_events(eventfile,start)
    writer=SummaryWriter(str(folder/"tb"),filename_suffix=".from"+str(start));t0=time.monotonic()
    def snapshot(step):
        p=evaluate_course(model,val,dev,opts)
        valres=row_accuracy(p,take(val,dev));entry=dict(step=step,targets=seen,input_tokens=inputs,**valres);hist.append(entry)
        train_res=evaluate_course(model,train,train_probe,opts)
        entry['train_probe']=row_accuracy(train_res,take(train,train_probe))
        print(json.dumps(dict(stage="course",seed=a.seed,**entry)),flush=True)
        writer.add_scalar("valid/high4",entry["high_pred4"],seen);writer.add_scalar("valid/rare4",entry["rare_pred4"],seen)
        writer.add_scalar("train_probe/high4",entry["train_probe"]["high_pred4"],seen);writer.flush()
        dump(folder/"validation.json",hist)
        torchsave(resume,dict(config=cfg,step=step,targets=seen,inputs=inputs,history=hist,updates=model.updates.state_dict(),optimizer=opt.state_dict()))
    def passed(r):return r['high_pred4']>=.70 and r['all_pred16']>=.60
    if not hist:snapshot(0)
    step=start; verified=None
    try:
        while True:
            if len(hist)>=2 and hist[-1]["step"]==step and passed(hist[-1]) and passed(hist[-2]):
                ix=np.arange(len(val["labels"]));res=evaluate_course(model,val,ix,opts,True);verified=row_accuracy(res,val)
                if passed(verified):
                    compressed(folder/"validation_full.npz",**res);break
            if step==cap+repair:break
            step+=1;row=take(train,order[(step-1)*batch:step*batch]);fix=step>cap
            ids,pos=arrays(row,True,fix)
            targets=[tensor(row["answer_ids"]),tensor(row["u_ids"])]
            if fix:targets.append(targets[0])
            hidden=model.forward_features(ids,pos)[0];logits=F.linear(hidden.float(),model.fp32_head)
            loss=F.cross_entropy(logits.flatten(0,1),torch.stack(targets,1).flatten())
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite direct course")
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));opt.step()
            n=int(pos.numel());seen+=n;inputs+=int((pos[:,-1]+1).sum());event(eventfile,writer,dict(step=step,targets=seen,input_tokens=inputs,targets_this_step=n,loss=float(loss),lm=float(loss),grad=grad,lr=.0005))
            if step%50==0:snapshot(step)
            if step==cap:
                d=evaluate_course(model,val,dev,opts,True);compressed(folder/"repair_diagnostics.npz",row_index=dev,**d)
        allix=np.arange(len(val["labels"]))
        if verified is None or not passed(verified):
            r=evaluate_course(model,val,allix,opts,True);verified=row_accuracy(r,val);compressed(folder/"validation_full.npz",**r)
        model.save_adapter(folder/"adapter.pt",dict(steps=step,data_sha256=cfg["data_sha256"]))
        sustained=len(hist)>=2 and hist[-1]['step']==step and all(passed(row) for row in hist[-2:])
        dump(folder/"result.json",dict(seed=a.seed,step=step,targets=seen,input_tokens=inputs,gate=sustained and passed(verified),
                    two_successive_validation_checks=sustained,full_validation_pass=passed(verified),validation=verified,
                    bridge_correct_given_requested=verified["all_u4"],checkpoint_sha256=digest(folder/"adapter.pt"),elapsed=time.monotonic()-t0))
    finally:writer.close()


def main():
    p=argparse.ArgumentParser();p.add_argument("--seed",required=True,type=int,choices=SEEDS)
    p.add_argument("--stage",required=True,choices=("course","experts","evaluate","wiki"));p.add_argument("--batch",type=int,default=32)
    a=p.parse_args();prepare();torch.manual_seed(a.seed);np.random.seed(a.seed)
    if a.stage=="course":course(a)
    else:
        from qwen_experiments import execute
        execute(a)


if __name__=="__main__":main()
