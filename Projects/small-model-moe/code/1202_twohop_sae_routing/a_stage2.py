"""A2 with four identical-text retrieval/readout controls, conditional on three A1 passes."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from a_model import LookupModel, H, KV, HEAD, rms
from a_data import OUT, ROOT, Dataset, ANSWERS, DIGITS, inputs, TOK, tensor
from a_curriculum import prepare_runtime, family_ci
from split_model import rotate
from experts_train import Bank, stable_random_groups
from train_split import dump, append, digest
from general_readout import SHA as WIKI_SHA, SOURCE as WIKI


ARMS=("native","spectral","spectral_gamma","random_split","random_split_gamma","oracle","readout","random","vocab_readout")
SEEDS=(17,29,43)


def gate_status():
    existing=OUT/"gate.json"
    if existing.exists():
        return json.loads(existing.read_text())
    pilot={}
    for mode in ("implicit","explicit"):
        path=OUT/f"{mode}_17"/"result.json"
        if not path.exists():return None
        r=json.loads(path.read_text());h=json.loads((path.parent/"validation.json").read_text())
        pilot[mode]=(r["validation_gate"], r["step"], h[-1]["z_accuracy"])
    if pilot["implicit"][0] and pilot["explicit"][0]:
        mode="implicit"  # Simpler deployment. No scratchpad or second forward.
    elif any(v[0] for v in pilot.values()):
        mode=next(k for k,v in pilot.items() if v[0])
    else:
        mode=max(pilot,key=lambda k:(pilot[k][2], k=="implicit"))
    ck={};passed=True
    for seed in SEEDS:
        path=OUT/f"{mode}_{seed}"/"result.json"
        if not path.exists():return dict(mode=mode,complete=False,pilot=pilot)
        r=json.loads(path.read_text());passed=passed and r["validation_gate"]
        ck[str(seed)]=r["checkpoint"]
    result=dict(passed=bool(passed),mode=mode,checkpoints=ck,complete=True,pilot=pilot)
    dump(OUT/"gate.json",result);return result


@torch.no_grad()
def stage2_ids(model,rows,mode,device,hint):
    if mode=="explicit":
        first,pos=inputs(rows,mode)  # The A1 predictor never sees the answer or its family.
        values=model.scores(tensor(first,device),tensor(pos,device),DIGITS)[:,0].argmax(-1).cpu().numpy()
    else:
        values=None
    ids,pos=inputs(rows,mode,values,family_hint=hint)
    return tensor(ids,device),tensor(pos[:,-1:],device)


@torch.no_grad()
def answer_prompt(model, rows, mode, device, generated_middle=None):
    if generated_middle is None:
        prefix, z_at=stage2_ids(model,rows,mode,device,False)
    else:
        ids,pos=inputs(rows,mode,generated_middle)
        prefix,z_at=tensor(ids,device),tensor(pos[:,-1:],device)
    variants=[TOK.encode(" family "+color+" answer =",add_special_tokens=False).ids
              for color in ("red","blue","green","black")]
    if len(set(map(len,variants)))!=1:raise ValueError(variants)
    suffix=tensor(np.asarray(variants)[rows["family"]],device)
    ids=torch.cat([prefix,suffix],-1)
    return ids,z_at+suffix.shape[1],z_at


class AnswerIntervention(nn.Module):
    def __init__(self, model, arm, seed):
        super().__init__()
        self.arm=arm
        expert_group=arm if arm in ("readout","random","oracle") else "wide_shared"
        self.bank=Bank("readout" if arm=="vocab_readout" else expert_group,seed).to(model.device)
        self.random_routes=stable_random_groups(seed)
        self.split=arm in ("spectral","spectral_gamma","random_split","random_split_gamma")
        if self.split:
            raw=(model.layers[13].attn.qkv.weight.float()+model.updates["13"].weight()).detach()
            raw=raw.reshape(-1,HEAD,1024).cpu()
            front=[];back=[];gen=torch.Generator().manual_seed(seed+73001)
            for w in raw:
                u,s,v=torch.linalg.svd(w,full_matrices=False)
                rank=s>s[0]*torch.finfo(torch.float32).eps*max(w.shape)
                s=torch.where(rank,s[rank].square().mean().sqrt(),0)
                order=torch.randperm(len(s),generator=gen) if arm.startswith("random_split") else torch.arange(len(s))
                h,t=order[:8],order[8:]
                front.append((u[:,h]*s[h])@v[h]);back.append((u[:,t]*s[t])@v[t])
            dtype=model.embed.weight.dtype;dev=model.device
            self.register_buffer("front",torch.cat(front).to(device=dev,dtype=dtype))
            self.register_buffer("back",torch.cat(back).to(device=dev,dtype=dtype))
        if arm.endswith("_gamma"):
            self.gamma=nn.Parameter(torch.zeros((),device=model.device))

    def routes(self,rows,device):
        if self.arm in ("oracle","readout","vocab_readout"):return tensor(rows["family"],device)
        if self.arm=="random":return tensor(self.random_routes[rows["combo"]],device)
        return torch.zeros(len(rows["combo"]),device=device,dtype=torch.long)

    def callback(self,model,routes,apply_expert=True):
        def transform(i,block,x,rope,q,k,v,write):
            if i!=13:return write
            attention=block.attn
            if self.split:
                front=attention.qkv_heads(F.linear(x,self.front),rope)
                tail=attention.qkv_heads(F.linear(x,self.back),rope)
                combined=attention.o_proj(attention.attend(*front)+attention.attend(*tail))
                if hasattr(self,"gamma"):
                    combined=write+(self.gamma.float()*(combined.float()-write.float())).to(write.dtype)
                q,k,v=tail
                q_raw=F.linear(x[:,-1],self.back[:H*HEAD])
            else:
                combined=write
                q_raw=(attention.qkv(x[:,-1:])+model.updates["13"](x[:,-1:]))[:,0,:H*HEAD]
            if not apply_expert:return combined
            if self.bank.readout:
                delta=combined.new_zeros(len(x),1024)
                for j,adapter in enumerate(self.bank.entries):
                    rows=torch.where(routes==j)[0]
                    if len(rows):delta=delta.index_copy(0,rows,adapter(combined[rows,-1]))
            else:
                q_delta=x.new_zeros(len(x),H*HEAD);v_delta=x.new_zeros(len(x),x.shape[1],KV*HEAD)
                for j,adapter in enumerate(self.bank.entries):
                    rows=torch.where(routes==j)[0]
                    if len(rows):
                        at=torch.full((len(rows),),x.shape[1]-1,device=x.device,dtype=torch.long)
                        qe,ve=adapter(x[rows],at)
                        q_delta=q_delta.index_copy(0,rows,qe);v_delta=v_delta.index_copy(0,rows,ve)
                q_new=rotate(rms((q_raw+q_delta).reshape(-1,H,HEAD),attention.q_norm),
                             rope[0][0,0,-1],rope[1][0,0,-1])
                keys=k.repeat_interleave(2,1)
                def read(qq,vv):
                    weights=(torch.einsum("bhd,bhtd->bht",qq.float(),keys.float())/HEAD**.5).softmax(-1).to(x.dtype)
                    return torch.einsum("bht,bhtd->bhd",weights,vv.repeat_interleave(2,1)).flatten(1)
                vnew=v+v_delta.reshape(len(x),x.shape[1],KV,HEAD).transpose(1,2)
                delta=attention.o_proj(read(q_new,vnew)-read(q[:,:,-1],v))
            output=combined.clone();output[:,-1]=output[:,-1]+delta
            return output
        return transform


@torch.inference_mode()
def wiki_initial(model,intervention,device):
    if digest(WIKI)!=WIKI_SHA:raise ValueError("Wikipedia hash mismatch")
    data=torch.load(WIKI,map_location="cpu",weights_only=False)["splits"]["confirmation"]
    _,fam=np.unique(np.column_stack([np.asarray(data["coarse"]),np.asarray(data["fine"])]),axis=0,return_inverse=True)
    rng=np.random.default_rng(1201)
    ids=np.concatenate([rng.choice(np.flatnonzero(fam==d),8,replace=False) for d in np.unique(fam)])
    losses=[]
    for start in range(0,len(ids),4):
        index=ids[start:start+4]; toks=data["input_ids"][index].long().to(device)
        x,_=model.forward_features(toks,hook=intervention.callback(model,None,False))
        window=[]
        for p in range(63,255,16):
            logits=F.linear(x[:,p:p+16].float(),model.fp32_head)
            window.append(F.cross_entropy(logits.transpose(1,2),toks[:,p+1:p+17],reduction="none"))
        losses.extend(torch.cat(window,1).mean(1).cpu().tolist())
    return dict(index=ids,domain=fam[ids],mean_nll=np.asarray(losses))


def answer_hidden(model,intervention,ids,pos,rows,device):
    routes=intervention.routes(rows,device)
    if intervention.arm!="vocab_readout":
        hidden,_=model.forward_features(ids,pos,hook=intervention.callback(model,routes))
        return hidden
    # Fully frozen attention. The trainable rank-10 per-family residual acts only on
    # the final normalized hidden that enters the tied FP32 vocabulary projection.
    hidden,_=model.forward_features(ids,pos)
    out=torch.zeros_like(hidden)
    for j,adapter in enumerate(intervention.bank.entries):
        groups=torch.where(routes==j)[0]
        if len(groups):out=out.index_copy(0,groups,adapter(hidden[groups]))
    return hidden+out


def answer_scores(model,intervention,ids,pos,rows,device,choices=None):
    hidden=answer_hidden(model,intervention,ids,pos,rows,device)
    weight=model.fp32_head if choices is None else model.fp32_head[choices]
    return F.linear(hidden.float(),weight)


def eval_arm(model,intervention,panel,mode,device,bs,cap=0):
    n=min(cap,len(panel)) if cap else len(panel)
    chunks=[]
    cached=None
    if mode=="explicit" and panel.split=="test":
        key=f"d{panel.distance}_{panel.variant or 'orig'}.npz"
        path=OUT/"fixed_rule"/str(model.seed)/key
        if path.exists():
            with np.load(path) as stored:
                if not np.array_equal(stored["base_id"],panel.d["base_id"]):raise ValueError("Invalid u cache")
                cached=stored["u_pred"]
    with torch.inference_mode():
        for i in range(0,n,bs):
            r=panel.take(np.arange(i,min(n,i+bs)))
            middle=None if cached is None else cached[i:i+len(r["end"])]
            ids,at,_=answer_prompt(model,r,mode,device,generated_middle=middle)
            if middle is not None and i in (0,bs):
                actual,actual_at=stage2_ids(model,r,mode,device,False)
                if not torch.equal(ids[:,:actual.shape[1]],actual):
                    raise ValueError("Cached and live A1 scratchpads disagree")
            logits=answer_scores(model,intervention,ids,at,r,device,ANSWERS)
            chunks.append(logits[:,0].cpu().numpy())
    scores=np.concatenate(chunks); gold=panel.d["labels"][:n];pred=ANSWERS[scores.argmax(1)]
    success=gold==pred
    result=dict(n=n,overall=float(success.mean()),ci=family_ci(success,panel.d["combo"][:n]))
    rare=panel.d["freq"][:n]==1
    if rare.any(): result["rare"]=float(success[rare].mean())
    return result,dict(logits=scores,pred=pred,labels=gold,combo=panel.d["combo"][:n],
                         freq=panel.d["freq"][:n],base_id=panel.d["base_id"][:n])


@torch.inference_mode()
def retrieval_after_split(model,inter,mode,device,out):
    rows=Dataset("val");scores=[]
    for i in range(0,len(rows),128):
        r=rows.take(np.arange(i,min(i+128,len(rows))))
        ids,_,z_at=answer_prompt(model,r,mode,device)
        # Experts at the later y query cannot alter earlier z-position activations.
        logits=model.scores(ids,z_at,DIGITS,hook=inter.callback(model,None,False))
        scores.append(logits[:,0].cpu().numpy())
    scored=np.concatenate(scores);ok=scored.argmax(1)==rows.d["end"]
    np.savez_compressed(out/"split_z_validation.npz",logits=scored,gold=rows.d["end"],base_id=rows.d["base_id"])
    dump(out/"split_z_validation.json",dict(n=len(ok),accuracy=float(ok.mean()),ci=family_ci(ok,rows.d["combo"]),
        gamma=float(inter.gamma) if hasattr(inter,"gamma") else 1.,layer=13,explicit_u_generated_by="A1",
        prefix="A2 suffix-read FP32 scores at the original z marker"))


def main(a):
    prepare_runtime()
    from torch.utils.tensorboard import SummaryWriter
    gate=gate_status()
    if not gate or not gate.get("passed"):raise ValueError("A1 three-seed validation gate not passed")
    mode=gate["mode"]
    out=OUT/"A2_suffix"/f"{a.arm}_{a.seed}";out.mkdir(parents=True,exist_ok=True)
    if (out/"result.json").exists():return
    cp=Path(gate["checkpoints"][str(a.seed)])
    model=LookupModel.from_checkpoint(cp,a.device)
    inter=AnswerIntervention(model,a.arm,a.seed)
    params=list(inter.parameters());optim=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    counts=sum(p.numel() for p in inter.bank.parameters());assert counts==81920
    info=dict(arm=a.arm,seed=a.seed,batch=a.batch,steps=a.steps,lr=a.lr,mode=mode,
              selected_A1_sha=digest(cp),trainable_parameters=sum(p.numel() for p in params),
              bank_parameters=counts,stage2_family_text="family COLOR answer = after intact z decision marker; no z digit",endpoint_exposed=False,
              expert_update_position=("after final RMSNorm, before tied vocabulary" if a.arm=="vocab_readout" else "final query only; expert V rereads all causal positions"))
    dump(out/"config.json",info)
    if not (out/"wiki_init.npz").exists():np.savez_compressed(out/"wiki_init.npz",**wiki_initial(model,inter,a.device))
    train=Dataset("train");val=Dataset("val");rng=np.random.default_rng(a.seed)
    order=np.concatenate([rng.permutation(len(train)) for _ in range((a.batch*a.steps+len(train)-1)//len(train))])
    resume=out/"resume.pt";start=0;tok=0;hist=[]
    if resume.exists():
        state=torch.load(resume,map_location=a.device,weights_only=False)
        if info!=state["config"]:raise ValueError("A2 resume configuration mismatch")
        inter.load_state_dict(state["weights"]);optim.load_state_dict(state["optim"])
        start,tok,hist=state["step"],state["tokens"],state["hist"]
    tb=SummaryWriter(str(out/"tensorboard"),filename_suffix=f".start_{start}")
    def save(step):
        metric,_=eval_arm(model,inter,val,mode,a.device,128)
        metric.update(step=step,tokens=tok,valid_targets=step*a.batch)
        hist.append(metric);dump(out/"validation.json",hist);print(json.dumps(metric),flush=True)
        temp=out/"resume.partial"
        torch.save(dict(weights=inter.state_dict(),optim=optim.state_dict(),step=step,tokens=tok,hist=hist,config=info),temp)
        os.replace(temp,resume);tb.flush()
    if not hist:save(0)
    for step in range(start+1,a.steps+1):
        r=train.take(order[(step-1)*a.batch:step*a.batch]);ids,at,_=answer_prompt(model,r,mode,a.device)
        scores=answer_scores(model,inter,ids,at,r,a.device)[:,0]
        y=tensor(r["labels"],a.device);loss=F.cross_entropy(scores,y)
        optim.zero_grad(set_to_none=True);loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True))
        lr=a.lr*min(1.,step/25)
        for g in optim.param_groups:g["lr"]=lr
        optim.step();val_loss=float(loss);tok+=ids.numel();count=step*a.batch
        append(out/"train.jsonl",dict(step=step,input_tokens=tok,valid_targets=count,loss=val_loss,grad_norm=grad,lr=lr))
        for tag,v,s in (("tokens/train_lm_loss",val_loss,count),("updates/train_lm_loss",val_loss,step),
                       ("tokens/train_total_loss",val_loss,count),("updates/learning_rate",lr,step),
                       ("progress/tokens_seen",count,step),("progress/optimizer_step",step,count),
                       ("progress/effective_tokens_per_update",a.batch,step)):
            tb.add_scalar(tag,v,s)
        if step%100==0 or step==a.steps:save(step)
    tb.close();tests={}
    if inter.split:retrieval_after_split(model,inter,mode,a.device,out)
    for distance in (0,128,256):
        for variant in ("","flip","ctrl"):
            key=f"d{distance}_{variant or 'orig'}";target=out/(key+".npz")
            if target.exists():
                with np.load(target) as s:
                    ok=s["pred"]==s["labels"];tests[key]=dict(n=len(ok),overall=float(ok.mean()),ci=family_ci(ok,s["combo"]))
                continue
            panel=Dataset("test",variant,distance)
            bs=128 if distance==0 else 32
            summary,values=eval_arm(model,inter,panel,mode,a.device,bs)
            temp=out/(key+".tmp.npz");np.savez_compressed(temp,**values);os.replace(temp,target)
            tests[key]=summary
    dump(out/"result.json",dict(tests=tests,config=info,step=a.steps,input_tokens=tok))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--steps",type=int,default=500);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--protocol", choices=("suffix",), required=True)
    main(p.parse_args())
