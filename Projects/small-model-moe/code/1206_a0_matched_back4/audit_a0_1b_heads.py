"""Frozen A0 1B head audit and smooth cutover comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

LAYERS = (4, 5, 6, 7)
CONTEXT = 2048
HEADS = 16
GROUPS = 8
KEEP_O_RANK = 592
LEVELS = (0., .25, .5, .75, 1.)


def loads(args):
    from moe_baseline.model import DenseAlignedMoE
    verified = json.loads(args.checkpoint_receipt.read_text())
    assert verified["status"] == "PASS" and verified["tokens_seen"] == 10**9
    config = json.loads(args.config.read_text())
    model = DenseAlignedMoE(config["a0_reference"]["native_contract"]["model"])
    filename = Path(verified["path"])/"state.pt"
    try:
        checkpoint = torch.load(filename, mmap=True, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError) as exc:
        if "mmap" not in str(exc).lower():
            raise
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    metadata = {k: checkpoint[k] for k in ("optimizer_step", "tokens_seen", "global_step", "data_position")
                if isinstance(checkpoint.get(k), (int, str, bool))}
    metadata["state_fields"] = list(checkpoint)
    optimizer = checkpoint.get("optimizer", {})
    if isinstance(optimizer, dict):
        groups = optimizer.get("param_groups", [])
        metadata["optimizer_group_lrs"] = [dict(lr=g.get("lr"), weight_decay=g.get("weight_decay")) for g in groups]
    del checkpoint
    asset_dir = Path(config["evaluation"]["frozen_code_root"])
    tokens = np.load(asset_dir/"EVAL_tokens.npy", mmap_mode="r")
    sparse = torch.load(asset_dir/"EVAL_codes.pt", map_location="cpu", weights_only=False)
    p = torch.load(asset_dir/"frozen.pt", map_location="cpu", weights_only=False)["p"].double()
    cut = torch.quantile(p[p>0].log(), .1)
    low = ((p>0)&(p.clamp_min(1e-30).log()<cut)).numpy()
    return model.cuda().eval(), tokens, sparse, low, metadata


def rotary_heads(a,x,positions):
    from moe_baseline.model import rotary
    q = a.qnorm(a.q(x).unflatten(-1,(HEADS,128))).transpose(1,2)
    k = a.knorm(a.k(x).unflatten(-1,(GROUPS,128))).transpose(1,2)
    v = a.v(x).unflatten(-1,(GROUPS,128)).transpose(1,2)
    return rotary(q,positions,a.c.rope_theta),rotary(k,positions,a.c.rope_theta),v


def head_values(q,k,v):
    return F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),
        is_causal=True,dropout_p=0.)


def attention_stats(q,k):
    where = torch.linspace(128,CONTEXT-1,16,device=q.device,dtype=torch.long)
    distance = where[:,None] - torch.arange(CONTEXT,device=q.device)
    with torch.autocast("cuda",enabled=False):
        score = (q[:,:,where].float() @ k.repeat_interleave(2,1).float().transpose(-1,-2))/128**.5
        p = score.masked_fill(distance<0,-torch.inf).softmax(-1)
        return torch.stack((p[...,0].mean(-1),(p*(distance<32)).sum(-1).mean(-1),
                            (p*(distance>=128)).sum(-1).mean(-1)),dim=-1).cpu().numpy()


def from_heads(a,z, ids=None, fraction=1.):
    if ids is not None:
        z=z.clone()
        z[:,ids] *= 1.-fraction
    return a.o(z.transpose(1,2).flatten(2))


class Replay:
    def __init__(self,model,x,stats=True):
        self.model=model
        self.pos=torch.arange(x.shape[1],device=x.device).expand_as(x)
        self.valid=torch.ones_like(x,dtype=torch.bool)
        self.before={}
        self.z={}
        self.attention={}
        h=model.embed(x)
        for i,block in enumerate(model.blocks):
            if i not in LAYERS:
                h=block(h,self.pos,None,self.valid)
                continue
            self.before[i]=h
            q,k,v=rotary_heads(block.attn,block.norm1(h),self.pos)
            z=head_values(q,k,v)
            self.z[i]=z
            if stats:
                self.attention[i]=attention_stats(q,k)
            h=self.ffn(block,h,from_heads(block.attn,z))
        self.clean=h

    def ffn(self, block, x, y):
        h=x+y
        return h+block.moe(block.norm2(h),self.valid)

    def masked(self,layer,ids):
        block=self.model.blocks[layer]
        x=self.ffn(block,self.before[layer],from_heads(block.attn,self.z[layer],ids))
        for down in self.model.blocks[layer+1:]:
            x=down(x,self.pos,None,self.valid)
        return x

    def joint(self,mode,chosen,bases,level,compact=False):
        x=self.before[4]
        for layer in LAYERS:
            block=self.model.blocks[layer]
            q,k,v=rotary_heads(block.attn,block.norm1(x),self.pos)
            if mode=="group":
                group=chosen[layer]
                if compact:
                    keep=[j for j in range(GROUPS) if j!=group]
                    q_indices=[j for g in keep for j in (2*g,2*g+1)]
                    z=head_values(q[:,q_indices],k[:,keep],v[:,keep])
                    o=block.attn.o.weight.reshape(1024,HEADS,128)[:,q_indices].reshape(1024,-1)
                    y=F.linear(z.transpose(1,2).flatten(2),o)
                else:
                    z=head_values(q,k,v)
                    y=from_heads(block.attn,z,[2*group,2*group+1],level)
            else:
                z=head_values(q,k,v).transpose(1,2).flatten(2)
                u, w=bases[layer]
                if compact:
                    y = F.linear(F.linear(z, w), u)
                else:
                    current = block.attn.o(z)
                    projected = F.linear(F.linear(current,u.T),u)
                    y = torch.lerp(current,projected,level)
            x=self.ffn(block,x,y)
        return x


def nll(model,h,positions,target,low):
    x = model.norm(h[:,positions]).flatten(0,1).float()
    with torch.autocast("cuda",enabled=False):
        loss=torch.cat([F.cross_entropy(F.linear(s,model.output_weight.float()), t, reduction="none")
                        for s,t in zip(x.split(128),target.flatten().split(128))]).reshape_as(target)
    loss=loss.double().cpu().numpy()
    return np.stack((loss.sum(1),(loss*low).sum(1)),axis=1)


def boot(values, count, seed=73):
    n=len(values)
    draws=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=2000)
    low,high=np.quantile((draws@values)/(draws@count),[.025,.975],axis=0)
    return [{"value":float(m),"ci95":[float(l),float(h)]} for m,l,h in zip(values.sum(0)/count.sum(0),low,high)]


def selection(data,count):
    # Both bins are in nat per target/support occurrence and get equal weight.
    scores=data[:,:,HEADS:,:].sum(0)/count.sum(0)
    return {layer:int(scores[i].mean(1).argmin()) for i,layer in enumerate(LAYERS)}


def cases(tokens,sparse,low,seq,where):
    loc=seq[:,None]*CONTEXT+np.arange(CONTEXT)
    ix=loc[:,where]
    reserve=sparse["indices"][ix].long().numpy()
    multiplicity=(low[reserve] & (sparse["values"][ix].float().numpy()>0)).sum(-1)
    x=torch.as_tensor(tokens[loc],device="cuda",dtype=torch.long)
    y=torch.as_tensor(tokens[ix+1],device="cuda",dtype=torch.long)
    return x,y,multiplicity


def write_csv(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    model,tokens,sparse,low,state=loads(args)
    sequences=np.random.default_rng(1206).choice(1024,size=args.sequences,replace=False)
    pos=np.sort(np.random.default_rng(71).choice(CONTEXT,size=256,replace=False))
    shifted=[]  # GQA query indices and independently assigned KV index are both zero-based.
    for layer in LAYERS:
        shifted.extend([(layer,"Q",h,[h]) for h in range(HEADS)])
        shifted.extend([(layer,"GQA",g,[2*g,2*g+1]) for g in range(GROUPS)])
    sums=np.zeros((len(sequences),4,HEADS+GROUPS,2))
    counts=np.zeros((len(sequences),2),int)
    native=np.zeros_like(counts,dtype=float)
    stats=np.zeros((len(sequences),4,HEADS,3))
    with torch.autocast("cuda",torch.bfloat16):
        for i in range(0,len(sequences),2):
            x,y,rare=cases(tokens,sparse,low,sequences[i:i+2],pos)
            r=Replay(model,x)
            if i==0:
                torch.testing.assert_close(model.norm(r.clean),model.forward_features(x)[1],atol=0,rtol=0)
            original=nll(model,r.clean,pos,y,rare)
            native[i:i+2]=original
            counts[i:i+2,0]=len(pos)
            counts[i:i+2,1]=rare.sum(1)
            for layer,kind,k,heads in shifted:
                l=LAYERS.index(layer)
                if kind=="Q":
                    stats[i:i+2,l]=r.attention[layer]
                slot=k if kind=="Q" else HEADS+k
                sums[i:i+2,l,slot]=nll(model,r.masked(layer,heads),pos,y,rare)-original
            if i==0 or (i+2)%16==0:
                print(f"Individual head and group audit: {i+2}/{len(sequences)} sequences",flush=True)
    assert np.isfinite(sums).all()
    mid=len(sequences)//2
    selected=selection(sums[:mid],counts[:mid])
    rows=[]
    for layer,kind,k,heads in shifted:
        l=LAYERS.index(layer)
        slot=k if kind=="Q" else HEADS+k
        test=boot(sums[mid:,l,slot],counts[mid:])
        fit=boot(sums[:mid,l,slot],counts[:mid])
        view=stats[mid:,l,heads].mean(axis=(0,1))
        rows.append(dict(layer=layer,kind=kind,index=k,heads=heads,
            discovery_overall=fit[0]["value"],discovery_tail=fit[1]["value"],
            overall=test[0]["value"],overall_lo=test[0]["ci95"][0],overall_hi=test[0]["ci95"][1],
            tail=test[1]["value"],tail_lo=test[1]["ci95"][0],tail_hi=test[1]["ci95"][1],
            position0=float(view[0]),local32=float(view[1]),remote128=float(view[2])))
    write_csv(args.out/"all_heads.csv",rows)
    np.savez_compressed(args.out/"head_sums.npz",native=native,sums=sums,counts=counts,sequences=sequences,positions=pos,stats=stats)
    print("Frozen discovery GQA candidates",selected,flush=True)

    bases={}
    for layer in LAYERS:
        w=model.blocks[layer].attn.o.weight.float()
        _,u=torch.linalg.eigh(w@w.T)
        u=u[:,-KEEP_O_RANK:].contiguous()
        bases[layer]=(u,(u.T@w).contiguous())
    arms=[]
    for mode in ("selected_GQA","fixed_G7","keep16_O592"):
        for f in LEVELS:
            arms.append((mode,f,False))
        arms.append((mode,1.,True))
    joint=np.zeros((len(arms),mid,2))
    rounding={}
    with torch.autocast("cuda",torch.bfloat16):
        for i in range(mid,len(sequences),2):
            x,y,rare=cases(tokens,sparse,low,sequences[i:i+2],pos)
            r=Replay(model,x,stats=False)
            original=nll(model,r.clean,pos,y,rare)
            np.testing.assert_allclose(original,native[i:i+2],rtol=1e-7,atol=1e-6)
            for a,(mode,f,compact) in enumerate(arms):
                if f==0.:
                    continue
                choice= {l:7 for l in LAYERS} if mode=="fixed_G7" else selected
                hidden = r.joint("o" if mode=="keep16_O592" else "group",choice,bases,f,compact)
                score=nll(model,hidden,pos,y,rare)
                joint[a,i-mid:i-mid+2]=score-original
        # The physical cut is an algebraic equality. Compare real BF16 readouts separately.
    results=[]
    for a,(mode,f,compact) in enumerate(arms):
        if compact:
            before=joint[a-1]
            effect=(joint[a]-before).sum(0)/counts[mid:].sum(0)
            rounding[mode]=effect.tolist()
        overall,tail=boot(joint[a],counts[mid:])
        results.append(dict(mode=mode,fade=f,physical=compact,overall=overall,tail=tail))
    np.savez_compressed(args.out/"joint_sums.npz",sums=joint,counts=counts[mid:])
    result=dict(status="PASS_FROZEN_A0_1B",source=state,training_step=3816,training_tokens=10**9,
        discovery_sequences=mid,holdout_sequences=mid,score_positions_per_sequence=len(pos),
        panel_baseline=(native[mid:].sum(0)/counts[mid:].sum(0)).tolist(),
        panel_counts=counts[mid:].sum(0).tolist(),selected_groups=selected,head_rows=rows,
        transitions=results,bf16_compact_nll_drift=rounding)
    (args.out/"a0_1b_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("head_rows","transitions")},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("config","checkpoint-receipt","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--sequences",type=int,default=128)
    args=p.parse_args()
    if not 8 <= args.sequences <= 1024 or args.sequences%4:
        p.error("--sequences must be divisible by 4 and between 8 and 1024")
    run(args)
