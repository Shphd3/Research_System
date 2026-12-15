"""Train one A1 curriculum with no supplied endpoint on validation or test."""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from a_data import Dataset, OUT, DIGITS, inputs, tensor
from a_model import LookupModel, LAYERS, LEGACY
from train_split import digest, dump, append


def prepare_runtime():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, "/data/250010109/dependency_packages/h768_tensorboard_analysis_220")


def family_ci(values, combo, seed=1202):
    means = np.array([np.asarray(values)[combo == c].mean() for c in np.unique(combo)])
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(len(means), size=(1000, len(means)))].mean(axis=1)
    return [float(x) for x in np.quantile(draws, [.025,.975])]


@torch.inference_mode()
def predict(model, rows, mode, device, diagnose=False):
    first, pos = inputs(rows, mode)
    scores = model.scores(tensor(first,device),tensor(pos,device),DIGITS)[:,0]
    first_pred = scores.argmax(-1).cpu().numpy()
    if mode == "explicit":
        ids, pos = inputs(rows, mode, first_pred)
        z = model.scores(tensor(ids,device),tensor(pos[:,-1:],device),DIGITS)[:,0]
        u = first_pred
    else:
        z = scores
        u = np.full(len(first_pred),-1)
    result = dict(z_pred=z.argmax(-1).cpu().numpy(), u_pred=u, z_scores=z.cpu().numpy())
    if diagnose:
        if mode == "explicit":
            ids,pos = inputs(rows,mode,rows["middle"])
            conditional = model.scores(tensor(ids,device),tensor(pos[:,-1:],device),DIGITS)[:,0]
            result["conditional_z_pred"] = conditional.argmax(-1).cpu().numpy()
        else:
            # Diagnostics on the *same endpoint prompt*: replace the second permutation
            # by identity to isolate hop 1; give the true middle as start with identity
            # first table to isolate hop 2. These controlled variants are out of distribution.
            for hop in (0,1):
                diag={**rows,"input_ids":rows["input_ids"].copy()}
                n=len(first_pred); rr=np.arange(n)
                slot=rows["start"] if hop==1 else rows["middle"]
                loc=rows["evidence_pos"][:,1-hop]-slot
                diag["input_ids"][rr[:,None],loc[:,None]+np.arange(4)] = DIGITS
                if hop==1:
                    diag["input_ids"][:,-4] = DIGITS[rows["middle"]]
                ids,pos=inputs(diag,mode)
                out=model.scores(tensor(ids,device),tensor(pos,device),DIGITS)[:,0]
                result["identity_hop"+str(hop+1)] = out.argmax(-1).cpu().numpy()
    return result


def evaluate(model, panel, mode, device, batch=128, diagnostics=False, cap=0):
    output={}
    n=min(len(panel),cap) if cap else len(panel)
    for i in range(0,n,batch):
        r=panel.take(np.arange(i,min(i+batch,n)))
        for k,v in predict(model,r,mode,device,diagnose=diagnostics).items():
            output.setdefault(k,[]).append(v)
    result={k:np.concatenate(v) for k,v in output.items()}
    d=panel.take(np.arange(n)); correct=result["z_pred"]==d["end"]
    summary=dict(n=n,z_accuracy=float(correct.mean()),z_ci=family_ci(correct,d["combo"]),
                 family_unit="16 ordered table combinations")
    for name,target in (("u_pred","middle"),("conditional_z_pred","end"),
                        ("identity_hop1","middle"),("identity_hop2","end")):
        if name in result and np.all(result[name]>=0):
            c=result[name]==d[target]; summary[name+"_accuracy"]=float(c.mean())
            summary[name+"_ci"]=family_ci(c,d["combo"])
    result.update({k:d[k] for k in ("base_id","middle","end","combo","freq","evidence_pos")})
    return summary,result


@torch.inference_mode()
def attention_cases(model, panel, mode, test, path, device):
    d=panel.d; ok=test["z_pred"]==test["end"]
    indexes=np.concatenate([np.flatnonzero(~ok)[:6],np.flatnonzero(ok)[:6]])
    texts={}; import itertools
    from a_data import ROOT, TOK
    for i,line in enumerate((ROOT/"test.jsonl").open()):
        if i in indexes: texts[i]=json.loads(line)
    rows=panel.take(indexes)
    explicit_pred=test["u_pred"][indexes] if mode=="explicit" else None
    ids, pos=inputs(rows,mode,explicit_pred)
    hidden,t=model.forward_features(tensor(ids,device),tensor(pos[:,-1:],device),capture=LAYERS)
    query_pos=tensor(pos[:,-1],device)
    ar=torch.arange(len(rows["end"]),device=device)
    payload=[]
    for i,idx in enumerate(indexes):
        row=texts[idx]; rec=dict(id=row["id"],prompt=row["prompt"],model_prompt=TOK.decode(ids[i].tolist()),
                                 gold_middle=int(test["middle"][idx]),gold_end=int(test["end"][idx]),
                                 predicted_end=int(test["z_pred"][idx]),predicted_middle=int(test["u_pred"][idx]),
                                 evidence_positions=row["gold"]["evidence_pos"],layers=[])
        for key in ("identity_hop1","identity_hop2","conditional_z_pred"):
            if key in test:rec[key]=int(test[key][idx])
        for layer in LAYERS:
            q=t[layer]["q"][i,:,query_pos[i]];k=t[layer]["k"][i].repeat_interleave(2,0)
            scores=torch.einsum("hd,htd->ht",q.float(),k.float())/q.shape[-1]**.5
            avg=scores[:,:int(query_pos[i])+1].softmax(-1).mean(0)
            top=int(avg.argmax());ev=row["gold"]["evidence_pos"]
            rec["layers"].append(dict(layer=layer,pos0_mass=float(avg[0]),hop1_mass=float(avg[ev[0]]),
                             hop2_mass=float(avg[ev[1]]),top_position=top,top_text=TOK.decode([int(ids[i,top])])))
        payload.append(rec)
    dump(path,payload)


def main(args,model_class=LookupModel):
    prepare_runtime()
    from torch.utils.tensorboard import SummaryWriter
    out=args.out or OUT / f"{args.mode}_{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"result.json").exists():return
    device=args.device;torch.manual_seed(args.seed);np.random.seed(args.seed)
    train,val=Dataset("train"),Dataset("val")
    model=model_class(args.seed,rank=args.rank,device=device)
    params=list(model.updates.parameters())
    optim=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.)
    steps=args.steps;batch=args.batch
    rng=np.random.default_rng(args.seed)
    order=np.concatenate([rng.permutation(len(train)) for _ in range((steps*batch+len(train)-1)//len(train))])
    cfg=dict(mode=args.mode,seed=args.seed,batch=batch,steps=steps,rank=args.rank,lr=args.lr,
             layers=LAYERS,adapter_parameters=sum(p.numel() for p in params),
             structure=model_class.__name__,device=torch.cuda.get_device_name() if torch.cuda.is_available() and device.startswith("cuda") else device,
             output_projection="FP32 full vocabulary tied embedding, final BF16 hidden cast to FP32",
             bootstrap="1,000 paired draws by ordered table combination; same samples across arms",
             train_sha256=digest(Path(train_path())),trainer_sha256=digest(__file__),
             input_order_sha256=__import__("hashlib").sha256(order.tobytes()).hexdigest(),
             supervised_tokens_per_example=2 if args.mode=="explicit" else 1)
    dump(out/"config.json",cfg)
    cp=out/"resume.pt";t0=time.monotonic(); start=0; cumulative=0;hist=[]
    if cp.exists():
        d=torch.load(cp,map_location=device,weights_only=False)
        if any(d["config"][key]!=cfg[key] for key in ("mode","seed","rank","batch","steps","lr","input_order_sha256")):
            raise ValueError("Resume configuration mismatch")
        model.updates.load_state_dict(d["state"]);optim.load_state_dict(d["optim"])
        start=d["step"];hist=d["hist"];cumulative=d["input_tokens"]
    # A restarted TensorBoard segment marks its valid update and target-token range explicitly.
    tb=SummaryWriter(str(out/"tensorboard"),filename_suffix=f".start_{start}")
    log=out/"train.jsonl"
    if log.exists():
        keep=[line for line in log.read_text().splitlines() if line.endswith("}") and json.loads(line)["step"]<=start]
        log.write_text("".join(line+"\n" for line in keep))
    def snapshot(step):
        if hist and hist[-1]["step"]==step:return
        summ,_=evaluate(model,val,args.mode,device,args.eval_batch,cap=args.eval_cap)
        summ.update(step=step,input_tokens=cumulative,valid_targets=step*batch*cfg["supervised_tokens_per_example"])
        hist.append(summ);dump(out/"validation.json",hist)
        tb.add_scalar("validation/endpoint_accuracy",summ["z_accuracy"],summ["valid_targets"]);tb.flush()
        temp=out/"resume.partial";torch.save(dict(state=model.updates.state_dict(),optim=optim.state_dict(),
                  step=step,config=cfg,hist=hist,input_tokens=cumulative),temp);os.replace(temp,cp)
        print(json.dumps(summ),flush=True)
    snapshot(start)
    step=start
    def passed():
        return (not args.eval_cap and len(hist)>=2 and hist[-2]["z_accuracy"]>=.8 and hist[-1]["z_accuracy"]>=.8)
    try:
        for step in range(start+1,steps+1):
            if passed():step-=1;break
            rr=train.take(order[(step-1)*batch:step*batch]);mode=args.mode
            ids,pos=inputs(rr,mode,rr["middle"] if mode=="explicit" else None)
            y=np.stack([rr["middle"],rr["end"]],1) if mode=="explicit" else rr["end"][:,None]
            logits=model.scores(tensor(ids,device),tensor(pos,device))
            loss=F.cross_entropy(logits.flatten(0,1),tensor(DIGITS[y].reshape(-1),device))
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite training loss")
            optim.zero_grad(set_to_none=True);loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            lr=args.lr*min(1.,step/25)
            for g in optim.param_groups:g["lr"]=lr
            optim.step();valid=step*y.size;cumulative+=ids.size;value=float(loss.detach())
            append(log,dict(step=step,valid_targets=valid,input_tokens=cumulative,loss=value,grad_norm=grad,lr=lr))
            for tag,v,s in (("tokens/train_lm_loss",value,valid),("updates/train_lm_loss",value,step),
                       ("tokens/train_total_loss",value,valid),("updates/learning_rate",lr,step),
                       ("progress/tokens_seen",valid,step),("progress/optimizer_step",step,valid),
                       ("progress/effective_tokens_per_update",y.size,step)):
                tb.add_scalar(tag,v,s)
            if step%args.interval==0 or step==steps:snapshot(step)
    finally:tb.close()
    model.save_adapter(out/"adapter.pt",dict(mode=args.mode,step=step))
    test=Dataset("test")
    summ,records=evaluate(model,test,args.mode,device,args.eval_batch,diagnostics=True,cap=args.eval_cap)
    np.savez_compressed(out/"test_predictions.npz",**records)
    attention_cases(model,test,args.mode,records,out/"cases.json",device)
    dump(out/"result.json",dict(validation_gate=passed(),step=step,seed=args.seed,mode=args.mode,
                    training_input_tokens=cumulative,supervised_tokens=hist[-1]["valid_targets"],
                    wall_seconds=time.monotonic()-t0,test=summ,checkpoint=str(out/"adapter.pt")))


def train_path():
    from a_data import ROOT
    return ROOT/"train.npz"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("explicit","implicit"),required=True)
    p.add_argument("--seed",type=int,default=17);p.add_argument("--out",type=Path)
    p.add_argument("--rank",type=int,default=16);p.add_argument("--steps",type=int,default=1500)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--interval",type=int,default=100);p.add_argument("--eval-batch",type=int,default=128)
    p.add_argument("--device",default="cuda");p.add_argument("--eval-cap",type=int,default=0)
    main(p.parse_args())
